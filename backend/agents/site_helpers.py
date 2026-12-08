"""Deterministic, site-specific helpers for the *live* voice tasks.

Real consumer sites need a little scripted setup that a general agent loop is
bad at (Blinkit's delivery-location modal, NTES's station autocomplete) and a
few structured extractors (Amazon/Flipkart order cards). They live here, apart
from the agent loop, and only run when a task opts in with
``site_preflight = True``.

The benchmark never uses these: benchmark tasks set ``site_preflight = False``
so that every step is taken by the model and the comparison stays fair.

None of these helpers opens a checkout page, places an order, or types
credentials. Commerce logins are completed by the user in the visible browser
window while :func:`wait_for_manual_login` simply waits.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote_plus, urlparse

from backend.agents.dom_extractor import DomSnapshot

log = logging.getLogger(__name__)

_BLINKIT_PINCODE = "560001"
_BLINKIT_LOCATION_MARKERS = (
    "please provide your delivery location",
    "search delivery location",
    "select location",
    "detect my location",
)
_BLINKIT_LOCATION_FIELD_SELECTORS = (
    'input[placeholder*="delivery location" i]',
    'input[placeholder*="location" i]',
    '[role="textbox"][aria-label*="location" i]',
    'text="Search delivery location"',
    'text="Select Location"',
)
_BLINKIT_LOCATION_TRIGGER_SELECTORS = (
    'button:has-text("Select Location")',
    'button:has-text("Change Location")',
    'div:has-text("Please provide your delivery location")',
    'div:has-text("Select Location")',
    '[data-testid*="location"]',
)

_NTES_TRAIN_FIELD_SELECTORS = (
    'input[placeholder*="train" i]',
    'input[aria-label*="train" i]',
    'input[name*="train" i]',
    'input[id*="train" i]',
    'input[type="search"]',
    'input[type="text"]',
    'input',
)
_BLINKIT_LOCATION_SUGGESTION_SELECTORS = (
    '[role="option"]',
    '[data-testid*="suggestion"]',
    'div:has-text("560001")',
    'div:has-text("Bengaluru")',
    'div:has-text("Bangalore")',
)
_BLINKIT_SEARCH_SELECTORS = (
    '[role="searchbox"]',
    'input[placeholder^="Search" i]',
    '[role="textbox"][placeholder*="Search" i]',
)



def _is_blinkit_location_prompt(snap: DomSnapshot | None) -> bool:
    if not snap or "blinkit.com" not in snap.url.lower():
        return False
    visible_text = " ".join(
        [
            snap.body_text,
            " ".join(el.text for el in snap.elements),
            " ".join(el.placeholder for el in snap.elements),
        ]
    ).lower()
    return any(marker in visible_text for marker in _BLINKIT_LOCATION_MARKERS)


async def _select_blinkit_location_suggestion(page, pincode: str = _BLINKIT_PINCODE) -> None:
    await asyncio.sleep(1.2)
    try:
        clicked = await page.evaluate(
            """pincode => {
                const candidates = Array.from(document.querySelectorAll('div, button, [role="option"]'));
                for (const el of candidates) {
                    const text = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
                    const rect = el.getBoundingClientRect();
                    if (
                        text.includes(pincode) &&
                        rect.width > 40 &&
                        rect.width < Math.min(window.innerWidth, 900) &&
                        rect.height > 12 &&
                        rect.height < 160 &&
                        rect.bottom > 0 &&
                        rect.right > 0 &&
                        rect.top < window.innerHeight &&
                        rect.left < window.innerWidth
                    ) {
                        el.click();
                        return true;
                    }
                }
                return false;
            }""",
            pincode,
        )
        if clicked:
            await asyncio.sleep(1.5)
            return
    except Exception:
        pass
    try:
        await page.keyboard.press("ArrowDown")
        await page.keyboard.press("Enter")
        await asyncio.sleep(1.5)
    except Exception:
        pass
    for selector in (*_BLINKIT_LOCATION_SUGGESTION_SELECTORS, 'button:has-text("Confirm")'):
        try:
            loc = page.locator(selector).first
            if await loc.count() and await loc.is_visible(timeout=1_000):
                await loc.click(timeout=2_000)
                await asyncio.sleep(1.5)
                return
        except Exception:
            continue


async def _click_first_visible(page, selectors: tuple[str, ...], timeout: int = 1_000) -> bool:
    for selector in selectors:
        try:
            loc = page.locator(selector).first
            if await loc.count() and await loc.is_visible(timeout=timeout):
                await loc.click(timeout=2_000)
                return True
        except Exception:
            continue
    return False


async def _fill_first_visible(
    page,
    selectors: tuple[str, ...],
    text: str,
    timeout: int = 1_000,
    reject_placeholder_words: tuple[str, ...] = (),
) -> bool:
    for selector in selectors:
        try:
            loc = page.locator(selector).first
            if await loc.count() and await loc.is_visible(timeout=timeout):
                if reject_placeholder_words:
                    placeholder = ""
                    try:
                        placeholder = (await loc.get_attribute("placeholder", timeout=500) or "").lower()
                    except Exception:
                        pass
                    if any(word in placeholder for word in reject_placeholder_words):
                        continue
                await loc.click(timeout=2_000)
                try:
                    await loc.fill(text, timeout=2_000)
                except Exception:
                    await page.keyboard.press("Control+A")
                    await page.keyboard.type(text, delay=25)
                return True
        except Exception:
            continue
    return False


async def _blinkit_visible_text(page) -> str:
    try:
        return (await page.inner_text("body", timeout=2_000)).lower()
    except Exception:
        return ""


async def _prepare_blinkit_for_product_search(page, task: Any) -> bool:
    """Best-effort deterministic Blinkit setup before handing control to the model."""
    if getattr(task, "name", "") not in {"blinkit", "blinkit_planner"} or "blinkit.com" not in page.url.lower():
        return False

    pincode = str(getattr(task, "location", _BLINKIT_PINCODE) or _BLINKIT_PINCODE)
    product = str(getattr(task, "product", "") or "").strip()
    changed = False

    try:
        await page.wait_for_load_state("domcontentloaded", timeout=8_000)
    except Exception:
        pass

    body_text = await _blinkit_visible_text(page)
    needs_location = any(marker in body_text for marker in _BLINKIT_LOCATION_MARKERS)
    if needs_location:
        log.info(f"[opt] Blinkit setup: setting delivery pincode {pincode}")
        await _click_first_visible(page, _BLINKIT_LOCATION_TRIGGER_SELECTORS)
        await asyncio.sleep(0.5)
        filled = await _fill_first_visible(page, _BLINKIT_LOCATION_FIELD_SELECTORS, pincode, timeout=2_000)
        if not filled:
            await page.keyboard.type(pincode, delay=25)
        await _select_blinkit_location_suggestion(page, pincode)
        changed = True

    body_text = await _blinkit_visible_text(page)
    if any(marker in body_text for marker in _BLINKIT_LOCATION_MARKERS):
        log.info("[opt] Blinkit setup: location prompt still visible; deferring product search")
        return changed

    if product:
        log.info(f"[opt] Blinkit setup: searching product {product!r}")
        clicked = await _click_first_visible(page, _BLINKIT_SEARCH_SELECTORS, timeout=2_000)
        await asyncio.sleep(0.4)
        filled = await _fill_first_visible(
            page,
            _BLINKIT_SEARCH_SELECTORS,
            product,
            timeout=1_000,
            reject_placeholder_words=("location", "delivery"),
        )
        if not filled:
            if not clicked:
                await page.goto(
                    f"https://blinkit.com/s/?q={product}",
                    wait_until="domcontentloaded",
                    timeout=30_000,
                )
                return True
            await page.keyboard.type(product, delay=25)
        await page.keyboard.press("Enter")
        try:
            await page.wait_for_load_state("domcontentloaded", timeout=8_000)
        except Exception:
            pass
        await asyncio.sleep(2)
        changed = True

    return changed


_FRESH_PRODUCE = {
    "onion", "onions", "tomato", "tomatoes", "potato", "potatoes", "carrot", "carrots",
    "coriander", "mint", "spinach", "capsicum", "cucumber", "ginger", "garlic",
}
_PRODUCE_MISMATCH_TERMS = {
    "pakoda", "namkeen", "chips", "powder", "flakes", "seasoning", "masala", "pickle",
    "sauce", "soup", "instant", "snack", "chakli",
}


def _blinkit_product_score(card_text: str, requested_name: str, query: str) -> int:
    text = card_text.lower()
    requested = requested_name.lower().strip()
    terms = {
        term for term in re.findall(r"[a-z0-9]+", f"{requested} {query.lower()}")
        if len(term) > 2
    }
    score = sum(4 for term in terms if re.search(rf"\b{re.escape(term)}\b", text))
    if requested and requested in text:
        score += 10
    requested_terms = set(re.findall(r"[a-z]+", requested))
    if requested_terms & _FRESH_PRODUCE:
        score += 4 if any(word in text for word in ("fresh", "vegetable", "local")) else 0
        if any(term in text for term in _PRODUCE_MISMATCH_TERMS):
            score -= 100
    return score


async def _build_blinkit_grocery_cart(page, task: Any) -> dict | None:
    """Search and add a bounded grocery plan. Never opens checkout."""
    if getattr(task, "name", "") != "blinkit_planner":
        return None
    entries: list[dict[str, Any]] = []
    for planned in list(getattr(task, "items", []))[:12]:
        requested_name = str(getattr(planned, "name", "") or "").strip()
        query = str(getattr(planned, "search_query", "") or requested_name).strip()
        requested_quantity = max(1, min(int(getattr(planned, "quantity", 1) or 1), 6))
        result = {
            "requested_item": requested_name,
            "requested_amount": str(getattr(planned, "required_amount", "") or ""),
            "requested_quantity": requested_quantity,
            "product_name": "",
            "pack_size": "",
            "price": "",
            "added_quantity": 0,
            "status": "failed",
        }
        try:
            await page.goto(
                f"https://blinkit.com/s/?q={quote_plus(query)}",
                wait_until="domcontentloaded",
                timeout=30_000,
            )
            await asyncio.sleep(2)
            body = (await page.inner_text("body")).lower()
            if "access denied" in body or "you have been blocked" in body:
                result["status"] = "failed"
                entries.append(result)
                break

            cards = page.locator("div.tw-relative.tw-flex.tw-h-full.tw-flex-col")
            card_count = await cards.count()
            selected = None
            selected_score = -10_000
            for index in range(min(card_count, 20)):
                card = cards.nth(index)
                text = " ".join((await card.inner_text()).split())
                if "ADD" in text or re.search(r"\s\d+\s*$", text):
                    score = _blinkit_product_score(text, requested_name, query)
                    if score > selected_score:
                        selected = card
                        selected_score = score
            if selected is None:
                result["status"] = "unavailable"
                entries.append(result)
                continue

            card_text = "\n".join(line.strip() for line in (await selected.inner_text()).splitlines() if line.strip())
            lines = card_text.splitlines()
            price_match = re.search(r"(?:₹|Rs\.?|INR)\s*[\d,]+(?:\.\d{1,2})?", card_text, re.I)
            pack_match = re.search(r"\b\d+(?:\.\d+)?\s*(?:kg|g|l|ml|pcs?|pieces?|pack)\b", card_text, re.I)
            title_lines = [
                line for line in lines
                if line != "ADD" and not re.fullmatch(r"\d+% OFF", line, re.I)
                and not re.fullmatch(r"\d+\s*MINS?", line, re.I)
                and not re.fullmatch(r"(?:₹|Rs\.?|INR)\s*[\d,]+(?:\.\d{1,2})?", line, re.I)
                and not re.fullmatch(r"\d+", line)
                and not (pack_match and line == pack_match.group(0))
            ]
            result["product_name"] = title_lines[0] if title_lines else query
            result["pack_size"] = pack_match.group(0) if pack_match else ""
            result["price"] = price_match.group(0).replace(" ", "") if price_match else ""

            add = selected.get_by_text("ADD", exact=True)
            if await add.count():
                await add.click(timeout=5_000)
                await asyncio.sleep(0.7)
            quantity_box = selected.locator("div.tw-bg-base-green").first
            if not await quantity_box.count():
                result["status"] = "failed"
                entries.append(result)
                continue
            quantity_text = " ".join((await quantity_box.inner_text()).split())
            quantity_match = re.search(r"\d+", quantity_text)
            current_quantity = int(quantity_match.group(0)) if quantity_match else 1
            for _ in range(max(0, requested_quantity - current_quantity)):
                plus = quantity_box.locator("button").last
                await plus.click(timeout=3_000)
                await asyncio.sleep(0.35)
            quantity_text = " ".join((await quantity_box.inner_text()).split())
            quantity_match = re.search(r"\d+", quantity_text)
            result["added_quantity"] = int(quantity_match.group(0)) if quantity_match else requested_quantity
            result["status"] = "added"
        except Exception as exc:
            log.info(f"[blinkit-planner] failed item={query!r}: {exc}")
        entries.append(result)
    return {"entries": entries}


async def _page_has_input_value(page, value: str) -> bool:
    try:
        return bool(
            await page.evaluate(
                """wanted => Array.from(document.querySelectorAll('input, textarea'))
                    .some(el => String(el.value || '').trim().includes(wanted))""",
                value,
            )
        )
    except Exception:
        return False


async def _prepare_ntes_train_status(page, task: Any) -> bool:
    """Best-effort deterministic NTES setup: enter train number and submit."""
    if getattr(task, "name", "") != "ntes" or "indianrail.gov.in" not in page.url.lower():
        return False

    train_number = re.sub(r"\D", "", str(getattr(task, "train_number", "") or ""))
    if not (4 <= len(train_number) <= 5):
        return False

    try:
        await page.wait_for_load_state("domcontentloaded", timeout=8_000)
    except Exception:
        pass

    if await _page_has_input_value(page, train_number):
        await page.keyboard.press("Enter")
        await asyncio.sleep(2)
        return True

    for selector in _NTES_TRAIN_FIELD_SELECTORS:
        try:
            loc = page.locator(selector).first
            if await loc.count() and await loc.is_visible(timeout=1_500):
                await loc.click(timeout=2_000)
                await loc.fill(train_number, timeout=2_000)
                await page.keyboard.press("Enter")
                await asyncio.sleep(2)
                return True
        except Exception:
            continue

    try:
        await page.keyboard.type(train_number, delay=25)
        await page.keyboard.press("Enter")
        await asyncio.sleep(2)
        return True
    except Exception:
        return False


async def _prepare_ntes_journey(page, task: Any) -> str:
    """Open NTES trains-between-stations and submit both stations."""
    if getattr(task, "name", "") != "railway_journey":
        return ""

    async def select_station(selector: str, station: str) -> None:
        field = page.locator(selector)
        await field.fill(station)
        await asyncio.sleep(1.5)
        await field.press("ArrowDown")
        await field.press("Enter")

    try:
        await page.get_by_text("Trains B/w Stations", exact=True).first.click(timeout=5_000)
        await page.locator("#jFromStationInput").wait_for(state="visible", timeout=5_000)
        await select_station("#jFromStationInput", str(task.origin))
        await select_station("#jToStationInput", str(task.destination))
        await page.locator('input[name="find"]').click(timeout=5_000)
        await asyncio.sleep(3)
        return await page.inner_text("body")
    except Exception as exc:
        log.info(f"[opt] deterministic NTES journey setup failed: {exc}")
        return ""


async def wait_for_manual_login(page, task: Any) -> bool:
    """Pause a visible commerce run while the user completes login or OTP."""
    if getattr(task, "name", "") != "shopping_orders":
        return False
    login_markers = ("/signin", "/account/login", "ap/signin")
    if not any(marker in page.url.lower() for marker in login_markers):
        return False
    wait_seconds = int(getattr(task, "manual_auth_wait_seconds", 180))
    log.info(
        f"[commerce] login required; waiting up to {wait_seconds}s for manual completion")
    for _ in range(max(1, wait_seconds // 2)):
        await asyncio.sleep(2)
        if not any(marker in page.url.lower() for marker in login_markers):
            await asyncio.sleep(2)
            return True
    return False


async def _extract_shopping_dom(page, task: Any) -> str:
    """Extract visible commerce cards without navigation, ads, or recommendations."""
    if getattr(task, "name", "") != "shopping_orders":
        return ""
    action = str(getattr(task, "action", "orders"))
    host = (urlparse(page.url).hostname or "").lower()
    platform = "amazon" if "amazon." in host else "flipkart" if "flipkart." in host else ""
    if not platform:
        return ""
    if platform == "flipkart":
        try:
            items = await page.evaluate(
                r"""action => {
                    const clean = value => String(value || '').replace(/\s+/g, ' ').trim();
                    const priceMatches = text => Array.from(text.matchAll(/₹\s*[\d,]+(?:\.\d{2})?/g), m => m[0]);
                    if (action === 'cart') {
                        const actionNodes = Array.from(document.querySelectorAll('*')).filter(
                            node => clean(node.textContent) === 'Save for later'
                        );
                        const candidates = [];
                        for (const actionNode of actionNodes) {
                            let node = actionNode.parentElement;
                            for (let i = 0; i < 12 && node; i++, node = node.parentElement) {
                                const text = clean(node.innerText);
                                if (/Qty:\s*\d+/i.test(text) && /₹\s*[\d,]+/.test(text) && /Remove/i.test(text)) {
                                    if (!candidates.includes(node)) candidates.push(node);
                                    break;
                                }
                            }
                        }
                        const seen = new Set();
                        return candidates.slice(0, 20).map(node => {
                            const text = clean(node.innerText);
                            const lines = String(node.innerText || '').split(/\n+/).map(clean).filter(Boolean);
                            const qtyIndex = lines.findIndex(line => /^Qty:/i.test(line));
                            const title = qtyIndex >= 0 ? (lines[qtyIndex + 1] || '') : (lines[0] || '');
                            const prices = priceMatches(text);
                            const price = prices.length >= 2 ? prices[1] : prices[0] || '';
                            const quantity = qtyIndex >= 0 ? (lines[qtyIndex].match(/\d+/)?.[0] || '') : '';
                            const status = /out of stock/i.test(text) ? 'Out of stock' : '';
                            const delivery = text.match(/Delivery by\s+[^₹]+?(?=Save for later|Remove|$)/i)?.[0] || '';
                            return {title, price, quantity, status, detail: clean(`${delivery} ${text}`).slice(0, 700)};
                        }).filter(item => item.title && !seen.has(item.title) && seen.add(item.title));
                    }
                    if (action === 'wishlist' || action === 'saved_items') {
                        return Array.from(document.querySelectorAll('.KBj2DG')).slice(0, 20).map(node => {
                            const text = clean(node.innerText);
                            const title = clean(node.querySelector('.zJFk58')?.textContent);
                            const price = clean(node.querySelector('.hZ3P6w')?.textContent);
                            const status = /currently unavailable/i.test(text) ? 'Currently unavailable' : 'Available';
                            return {title, price, quantity: '', status, detail: text.slice(0, 700)};
                        }).filter(item => item.title);
                    }
                    if (action === 'orders' || action === 'invoices' || action === 'buy_again') {
                        return Array.from(document.querySelectorAll('.lxQ2Ra')).slice(0, 20).map(titleNode => {
                            let node = titleNode;
                            for (let i = 0; i < 6 && node; i++, node = node.parentElement) {
                                const text = clean(node.innerText);
                                if (/(Delivered|Cancelled|Refund|On the way|Returned|Shipped)/i.test(text)) {
                                    const price = priceMatches(text)[0] || '';
                                    const status = text.match(/(Delivered on [^₹]+?|Cancelled on [^₹]+?|Refund Completed|On the way|Returned|Shipped)(?=Your|Rate|$)/i)?.[0] || '';
                                    return {title: clean(titleNode.textContent), price, quantity: '', status: clean(status), detail: text.slice(0, 700)};
                                }
                            }
                            return null;
                        }).filter(Boolean);
                    }
                    return [];
                }""",
                action,
            )
        except Exception:
            return ""
        if not items:
            return ""
        return "SHOPPING_DATA " + json.dumps(
            {"platform": platform, "action": action, "items": items},
            ensure_ascii=False,
        )
    selectors = {
        "amazon": {
            "cart": ["div.sc-list-item[data-asin]"],
            "saved_items": ["#sc-saved-cart div.sc-list-item[data-asin]"],
            "wishlist": ["li.g-item-sortable", "div[data-itemid]"],
            "buy_again": ["div[data-asin]"],
            "browsing_history": ["div[data-asin]"],
            "orders": [".order-card", ".js-order-card"],
            "invoices": [".order-card", ".js-order-card"],
        },
        "flipkart": {},
    }[platform].get(action, [])
    try:
        items = await page.evaluate(
            r"""({selectors, platform, action}) => {
                const clean = value => String(value || '').replace(/\s+/g, ' ').trim();
                const nodes = [];
                for (const selector of selectors) {
                    for (const node of document.querySelectorAll(selector)) {
                        if (!nodes.includes(node)) nodes.push(node);
                    }
                    if (nodes.length) break;
                }
                return nodes.filter(node => {
                    if (platform !== 'amazon') return true;
                    const isSaved = Boolean(node.closest('#sc-saved-cart')) || /move to cart/i.test(node.innerText || '');
                    return action === 'saved_items' ? isSaved : action === 'cart' ? !isSaved : true;
                }).slice(0, 20).map(node => {
                    const titleSelectors = platform === 'amazon'
                        ? ['.a-truncate-full', 'a.sc-product-link', '.sc-product-title', 'h2 a', 'h2', 'h3', 'a[title]']
                        : ['a[title]', 'a[href*="/p/"]', 'div[title]'];
                    const priceSelectors = platform === 'amazon'
                        ? ['.sc-product-price', '.a-price .a-offscreen']
                        : ['div[class]'];
                    let title = '';
                    for (const selector of titleSelectors) {
                        const el = node.querySelector(selector);
                        title = clean(el?.getAttribute('title') || el?.textContent);
                        if (title) break;
                    }
                    title = title.replace(/\s*Opens in a new tab\s*$/i, '').trim();
                    let price = '';
                    for (const selector of priceSelectors) {
                        const el = node.querySelector(selector);
                        const candidate = clean(el?.textContent);
                        const match = candidate.match(/(?:₹|Rs\.)\s*[\d,]+(?:\.\d{2})?/i);
                        if (match) { price = match[0]; break; }
                    }
                    const text = clean(node.innerText).slice(0, 700);
                    const quantity = clean(node.querySelector('.a-dropdown-prompt')?.textContent);
                    const statusMatch = text.match(/delivered|arriving[^.]{0,80}|shipped|out for delivery|cancelled|in stock|out of stock/i);
                    return {title, price, quantity, status: statusMatch?.[0] || '', detail: text};
                }).filter(item => item.title || item.price || item.status);
            }""",
            {"selectors": selectors, "platform": platform, "action": action},
        )
    except Exception:
        return ""
    if not items:
        return ""
    return "SHOPPING_DATA " + json.dumps(
        {"platform": platform, "action": action, "items": items},
        ensure_ascii=False,
    )

# ── public entry points used by the DOM-grounded agent ───────────────────────


@dataclass
class Preflight:
    """What the scripted setup did before the model took over."""

    page_text: list[str] = field(default_factory=list)
    route_log: list[dict] = field(default_factory=list)


def enabled(task: Any) -> bool:
    return bool(getattr(task, "site_preflight", False))


async def run_preflight(page, task: Any) -> Preflight:
    """Run whichever deterministic setup applies to ``task`` (no-op otherwise)."""
    result = Preflight()
    if not enabled(task):
        return result

    def note(model: str, action: str, ok: bool = True) -> None:
        result.route_log.append(
            {"step": 0, "tier": -1, "model": model, "action": action, "action_success": ok}
        )

    await wait_for_manual_login(page, task)
    if getattr(task, "name", "") == "shopping_orders" and "flipkart.com" in page.url.lower():
        await asyncio.sleep(3)

    journey_text = await _prepare_ntes_journey(page, task)
    if journey_text:
        result.page_text.append(f"PAGE {page.url}\n{journey_text}")
        note("scripted_ntes_journey_setup", "train_search")

    if await _prepare_blinkit_for_product_search(page, task):
        note("scripted_blinkit_setup", "set_location_then_search")

    planner = await _build_blinkit_grocery_cart(page, task)
    if planner is not None:
        result.page_text.append("GROCERY_PLANNER_DATA " + json.dumps(planner, ensure_ascii=False))
        note(
            "scripted_blinkit_cart_builder",
            "build_grocery_cart",
            any(entry.get("status") == "added" for entry in planner.get("entries", [])),
        )

    if await _prepare_ntes_train_status(page, task):
        note("scripted_ntes_setup", "type_train_number_then_enter")
    return result


async def extra_page_text(page, task: Any) -> str:
    """Structured data appended to the page text (commerce order/cart cards)."""
    if not enabled(task):
        return ""
    return await _extract_shopping_dom(page, task)


async def adjust_action(page, task: Any, action: dict, snap: DomSnapshot | None) -> dict:
    """Correct known model slips on live sites before an action is executed."""
    if not enabled(task) or action.get("action") != "type":
        return action
    if _is_blinkit_location_prompt(snap):
        pincode = str(getattr(task, "location", "") or _BLINKIT_PINCODE)
        if action.get("text") != pincode:
            log.info("blinkit: location field must receive the pincode, not %r", action.get("text"))
            action = {**action, "text": pincode}
    if getattr(task, "name", "") == "ntes":
        wanted = re.sub(r"\D", "", str(getattr(task, "train_number", "") or ""))
        typed = re.sub(r"\D", "", str(action.get("text", "") or ""))
        if wanted and typed != wanted:
            log.info("ntes: correcting typed train number %r -> %r", typed, wanted)
            action = {**action, "text": wanted}
        if wanted and await _page_has_input_value(page, wanted):
            action = {
                "action": "press",
                "key": "Enter",
                "thought": "train number already entered; submit query",
                "confidence": 0.95,
            }
    return action


async def after_action(page, task: Any, action: dict, snap: DomSnapshot | None) -> None:
    """Follow-up a live-site action needs (pick Blinkit's location suggestion)."""
    if not enabled(task) or action.get("action") != "type":
        return
    if _is_blinkit_location_prompt(snap):
        await _select_blinkit_location_suggestion(page, str(action.get("text", "")))
