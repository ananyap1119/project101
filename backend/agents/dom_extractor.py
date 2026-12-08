"""DOM grounding: turn the live page into a short, numbered text snapshot.

Instead of a screenshot, the DOM-grounded agent reads a list of the visible
interactive elements (numbered, so an action can say "click 7") plus the
page's visible text. Each listed element is tagged in the page with a
``data-agent-id`` attribute so the action executor can address exactly the
element the model was shown, without guessing a selector.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

MAX_ELEMENTS = 50
MAX_BODY_CHARS = 2500
AGENT_ID_ATTR = "data-agent-id"

_JS_EXTRACT = """
([maxElements, maxBody, attr]) => {
    const selector = [
        'button', 'a[href]', 'input:not([type="hidden"])', 'select', 'textarea',
        '[role="button"]', '[role="link"]', '[role="checkbox"]', '[role="radio"]',
        '[role="menuitem"]', '[role="tab"]', '[role="option"]', '[onclick]',
    ].join(', ');
    document.querySelectorAll('[' + attr + ']').forEach(el => el.removeAttribute(attr));
    const clean = value => String(value || '').replace(/\\s+/g, ' ').trim();
    const items = [];
    for (const el of document.querySelectorAll(selector)) {
        if (items.length >= maxElements) break;
        const rect = el.getBoundingClientRect();
        const style = window.getComputedStyle(el);
        if (rect.width < 4 || rect.height < 4) continue;
        if (style.visibility === 'hidden' || style.display === 'none') continue;
        if (rect.bottom < 0 || rect.top > window.innerHeight + 400) continue;
        if (el.disabled) continue;
        const n = items.length + 1;
        el.setAttribute(attr, String(n));
        const tag = el.tagName.toLowerCase();
        const isField = tag === 'input' || tag === 'textarea' || tag === 'select';
        items.push({
            n,
            tag,
            input_type: el.getAttribute('type') || '',
            role: el.getAttribute('role') || '',
            text: clean(
                (isField ? '' : el.innerText) ||
                el.getAttribute('aria-label') ||
                el.getAttribute('title') ||
                el.getAttribute('alt') ||
                (tag === 'input' && ['submit', 'button'].includes(el.type) ? el.value : '')
            ).slice(0, 80),
            placeholder: clean(el.getAttribute('placeholder')).slice(0, 60),
            value: isField ? clean(el.value).slice(0, 60) : '',
            href: (el.getAttribute('href') || '').slice(0, 120),
            x: Math.round(rect.left + rect.width / 2),
            y: Math.round(rect.top + rect.height / 2),
        });
    }
    return { items, body: clean(document.body ? document.body.innerText : '').slice(0, maxBody) };
}
"""


@dataclass
class DomElement:
    n: int  # 1-based index shown to the model and stored in data-agent-id
    tag: str
    input_type: str = ""
    role: str = ""
    text: str = ""
    placeholder: str = ""
    value: str = ""
    href: str = ""
    x: int = 0  # viewport centre, used only as a click fallback
    y: int = 0

    @property
    def label(self) -> str:
        return self.text or self.placeholder or self.value or self.href

    @property
    def selector(self) -> str:
        return f'[{AGENT_ID_ATTR}="{self.n}"]'


@dataclass
class DomSnapshot:
    url: str
    elements: list[DomElement] = field(default_factory=list)
    body_text: str = ""

    def element(self, n: object) -> DomElement | None:
        try:
            index = int(n)  # type: ignore[call-overload]
        except (TypeError, ValueError):
            return None
        return self.elements[index - 1] if 1 <= index <= len(self.elements) else None


async def extract_dom(page: Page) -> DomSnapshot:
    """Snapshot the page; returns an empty snapshot if it is mid-navigation."""
    try:
        raw = await page.evaluate(_JS_EXTRACT, [MAX_ELEMENTS, MAX_BODY_CHARS, AGENT_ID_ATTR])
    except PlaywrightError:
        return DomSnapshot(url=page.url)
    return DomSnapshot(
        url=page.url,
        elements=[DomElement(**item) for item in raw["items"]],
        body_text=raw["body"],
    )


def dom_to_prompt(snap: DomSnapshot) -> str:
    """Render a snapshot as the plain-text observation sent to the model."""
    lines = [f"URL: {snap.url}", ""]
    if snap.elements:
        lines.append("INTERACTIVE ELEMENTS (refer to one by its number):")
        for el in snap.elements:
            kind = el.tag + (f"[{el.input_type}]" if el.input_type else "")
            parts = [f"{el.n:2d}. {kind}"]
            if el.text:
                parts.append(f'"{el.text}"')
            if el.placeholder:
                parts.append(f'placeholder="{el.placeholder}"')
            if el.value:
                parts.append(f'value="{el.value}"')
            if not el.text and not el.placeholder and el.href:
                parts.append(f"href={el.href}")
            lines.append("  " + " ".join(parts))
    else:
        lines.append("(no interactive elements found on the page)")
    if snap.body_text:
        lines.extend(["", "VISIBLE PAGE TEXT:", snap.body_text])
    return "\n".join(lines)
