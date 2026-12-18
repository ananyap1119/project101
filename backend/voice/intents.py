"""Turn a parsed voice intent into a runnable task (or a clarifying question)."""
from __future__ import annotations

import re
from typing import Any

from backend.tasks.blinkit import BlinkitTask
from backend.tasks.cricket import CricketTask
from backend.tasks.grocery import BlinkitPlannerTask, GroceryItem
from backend.tasks.ntes import NTESTask
from backend.tasks.orders import ShoppingOrdersTask
from backend.tasks.railway import RailwayJourneyTask, normalize_travel_date
from backend.tasks.weather import WeatherTask

MIN_INTENT_CONFIDENCE = 0.5


def build_task_from_intent(intent: dict) -> Any | None:
    """Construct the right task object from a parsed intent dict."""
    task_type = intent.get("task", "unknown")
    if task_type == "train_status":
        raw = intent.get("train_number") or ""
        num = re.sub(r"\D", "", raw)
        if not (4 <= len(num) <= 5):
            return None
        return NTESTask(train_number=num)
    if task_type == "train_search":
        origin = (intent.get("origin") or "").strip()
        destination = (intent.get("destination") or "").strip()
        travel_date = normalize_travel_date(intent.get("travel_date"))
        if not origin or not destination or not travel_date:
            return None
        return RailwayJourneyTask(
            origin=origin,
            destination=destination,
            travel_date=travel_date,
            preferences=(intent.get("travel_preferences") or "").strip(),
        )
    if task_type == "shopping_orders":
        platform = (intent.get("platform") or "all").lower()
        if platform not in {"amazon", "flipkart", "all"}:
            platform = "all"
        query = (intent.get("shopping_query") or intent.get("order_query") or "").strip()
        action = (intent.get("shopping_action") or "").lower()
        if action not in {
            "orders", "cart", "wishlist", "saved_items", "buy_again", "browsing_history", "invoices"
        }:
            lowered = query.lower()
            if "cart" in lowered:
                action = "cart"
            elif "wish" in lowered or "list" in lowered:
                action = "wishlist"
            elif "saved" in lowered or "later" in lowered:
                action = "saved_items"
            elif "buy again" in lowered or "repurchase" in lowered:
                action = "buy_again"
            elif "history" in lowered or "viewed" in lowered or "brows" in lowered:
                action = "browsing_history"
            elif "invoice" in lowered or "bill" in lowered:
                action = "invoices"
            else:
                action = "orders"
        return ShoppingOrdersTask(
            platform=platform,
            action=action,  # type: ignore[arg-type]
            query=query or "show my shopping activity",
        )
    if task_type == "cricket":
        q = intent.get("cricket_query") or intent.get("team") or ""
        return CricketTask(query=q)
    if task_type == "weather":
        return WeatherTask(
            city=intent.get("city") or "Bangalore",
            question=intent.get("weather_question") or "",
        )
    if task_type == "blinkit":
        product = intent.get("product") or "milk"
        return BlinkitTask(product=product)
    if task_type == "blinkit_planner":
        mode = intent.get("grocery_mode") or "meal_plan"
        if mode not in {"meal_plan", "missing_ingredients", "household_restock"}:
            mode = "meal_plan"
        raw_items = intent.get("grocery_items") or []
        items: list[GroceryItem] = []
        for raw_item in raw_items[:12]:
            if not isinstance(raw_item, dict):
                continue
            normalized_item = dict(raw_item)
            try:
                quantity = int(normalized_item.get("quantity", 1))
            except (TypeError, ValueError):
                quantity = 1
            normalized_item["quantity"] = quantity if 1 <= quantity <= 6 else 1
            try:
                item = GroceryItem.model_validate(normalized_item)
            except Exception:
                continue
            if item.name and item.search_query:
                items.append(item)
        if not items:
            return None
        return BlinkitPlannerTask(
            request=(intent.get("grocery_request") or "prepare my grocery cart").strip(),
            mode=mode,
            items=items,
            pantry_items=[str(item) for item in (intent.get("pantry_items") or [])],
        )
    return None


def clarification_for(task_type: str, intent: dict) -> str:
    if task_type == "train_status":
        raw = intent.get("train_number") or ""
        if not raw:
            return "Train number not detected. Please say a 4-5 digit train number."
        return f"'{raw}' doesn't look like a valid train number. Please say a 4-5 digit number."
    if task_type == "blinkit":
        return "Which product are you looking for on Blinkit? Please say the product name."
    if task_type == "blinkit_planner":
        return "Please tell me the meal, recipe, or household restock you want to prepare."
    if task_type == "train_search":
        return "Please include the origin, destination, and travel date."
    if task_type == "unknown":
        return (
            "I can help with train journeys, order tracking, train status, cricket, weather, or Blinkit. "
            "Please say what you need."
        )
    return "Could not understand the query with sufficient confidence. Please try again."
