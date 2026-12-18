"""Live agent runs: start one, poll it, or follow it over Server-Sent Events."""
from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.agents.base import BrowserAgent
from backend.agents.baseline import BaselineAgent
from backend.agents.optimized import Flags, OptimizedAgent
from backend.api.state import SSE_HEADERS, RunRegistry
from backend.config import Settings, get_settings
from backend.instrumentation.meter import MeterEvent, RunMeter
from backend.models.router import ModelRouter
from backend.models.sarvam_router import SarvamActionRouter
from backend.tasks.blinkit import BlinkitTask
from backend.tasks.grocery import BlinkitPlannerTask, GroceryItem
from backend.tasks.ntes import NTESTask
from backend.tasks.orders import ShoppingOrdersTask
from backend.tasks.railway import RailwayJourneyTask, normalize_travel_date
from backend.tasks.weather import WeatherTask

log = logging.getLogger(__name__)
router = APIRouter(tags=["runs"])

_GROCERY_MODES = {"meal_plan", "missing_ingredients", "household_restock"}
_SHOPPING_ACTIONS = {
    "orders", "cart", "wishlist", "saved_items", "buy_again", "browsing_history", "invoices"
}


class RunRequest(BaseModel):
    task: str = "ntes"
    headed: bool = False
    train_number: str = "22691"
    product: str = "milk"
    location: str = "560001"
    city: str = "Bangalore"
    question: str = ""
    origin: str = "Bangalore"
    destination: str = "Chennai"
    travel_date: str = ""
    platform: str = "all"
    shopping_action: str = "orders"
    grocery_mode: str = "meal_plan"
    grocery_items: list[dict[str, Any]] = Field(default_factory=list)
    # DOM-grounded agent layers: 2 = trajectory summarisation, 3 = model cascade.
    layers: list[int] = Field(default=[2, 3])


def _task_from_request(request: RunRequest) -> Any:
    if request.task == "ntes":
        return NTESTask(headed=request.headed, train_number=request.train_number)
    if request.task == "blinkit":
        return BlinkitTask(headed=request.headed, product=request.product, location=request.location)
    if request.task == "blinkit_planner":
        return BlinkitPlannerTask(
            request=request.question,
            mode=request.grocery_mode if request.grocery_mode in _GROCERY_MODES else "meal_plan",  # type: ignore[arg-type]
            items=[GroceryItem.model_validate(item) for item in request.grocery_items],
            location=request.location,
        )
    if request.task == "weather":
        return WeatherTask(headed=request.headed, city=request.city, question=request.question)
    if request.task == "railway_journey":
        return RailwayJourneyTask(
            origin=request.origin,
            destination=request.destination,
            travel_date=normalize_travel_date(request.travel_date),
        )
    if request.task == "shopping_orders":
        return ShoppingOrdersTask(
            platform=request.platform if request.platform in {"amazon", "flipkart", "all"} else "all",  # type: ignore[arg-type]
            action=request.shopping_action if request.shopping_action in _SHOPPING_ACTIONS else "orders",  # type: ignore[arg-type]
            query=request.question or "show my shopping activity",
        )
    raise HTTPException(status_code=404, detail=f"Unknown task: {request.task}")


def build_optimized_agent(meter: RunMeter, settings: Settings, flags: Flags) -> OptimizedAgent:
    """The DOM-grounded agent on whichever model endpoint is configured."""
    if settings.llm_configured:
        return OptimizedAgent(meter, flags=flags, router=ModelRouter(settings=settings), settings=settings)
    if settings.sarvam_api_key:
        # Sarvam's chat model is a single text tier: no cascade to escalate through.
        flags = Flags(summarization=flags.summarization, cascade=False)
        return OptimizedAgent(meter, flags=flags, router=SarvamActionRouter(), settings=settings)
    raise HTTPException(
        status_code=503,
        detail="No model configured: set OPENROUTER_API_KEY, LLM_BASE_URL, or SARVAM_API_KEY.",
    )


async def execute_run(
    registry: RunRegistry, run_id: str, meter: RunMeter, task: Any, agents: list[BrowserAgent]
) -> None:
    """Run agents to completion and record the outcome; never raises."""
    run = registry.get(run_id) or {}
    try:
        results = await asyncio.gather(*(agent.run(task) for agent in agents))
        run["status"] = "completed"
        run["results"] = [result.model_dump(exclude={"trajectory"}) for result in results]
    except Exception as exc:  # agent.run() already contains its own failures
        log.exception("run %s crashed", run_id)
        run["status"] = "failed"
        run["error"] = str(exc)
        await meter.publish(
            MeterEvent(run_id=run_id, agent="system", event="error",
                       elapsed_seconds=meter.elapsed(), current_step="failed", detail=str(exc))
        )
    finally:
        run["trace"] = [event.model_dump() for event in meter.trace]
        await meter.close()


@router.post("/run")
async def start_run(request: RunRequest, http: Request) -> dict[str, str]:
    """Start a live task. ``ntes`` runs both agents side by side; other tasks run the DOM agent."""
    settings = get_settings()
    registry: RunRegistry = http.app.state.runs
    task = _task_from_request(request)
    run_id = str(uuid.uuid4())
    meter = RunMeter(run_id, budget_cap_inr=settings.budget_cap_inr)

    agents: list[BrowserAgent] = [build_optimized_agent(meter, settings, Flags.from_layers(request.layers))]
    if request.task == "ntes" and settings.llm_configured:
        # The baseline gets the same task object, so no scripted setup for a fair race.
        task = task.model_copy(update={"site_preflight": False})
        agents.insert(0, BaselineAgent(meter, settings=settings))

    registry.add(run_id, {"run_id": run_id, "task": request.task, "status": "running", "trace": []}, meter)
    registry.spawn(execute_run(registry, run_id, meter, task, agents))
    return {"run_id": run_id, "status": "running"}


@router.get("/status/{run_id}")
async def run_status(run_id: str, http: Request) -> dict[str, Any]:
    run = http.app.state.runs.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@router.get("/trace/{run_id}")
async def run_trace(run_id: str, http: Request) -> dict[str, Any]:
    meter = http.app.state.runs.meter(run_id)
    if meter is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"run_id": run_id, "events": [event.model_dump() for event in meter.trace]}


@router.get("/stream/{run_id}")
async def run_stream(run_id: str, http: Request) -> StreamingResponse:
    """SSE: replay the run's events so far, then follow it until ``done``."""
    meter = http.app.state.runs.meter(run_id)
    if meter is None:
        raise HTTPException(status_code=404, detail="Run not found")

    async def event_source():
        queue = meter.subscribe()
        # No await between subscribing and the snapshot: an event is in exactly one of them.
        snapshot = list(meter.trace)
        try:
            for event in snapshot:
                yield event.to_sse()
                if event.event == "done":
                    return
            while True:
                event = await queue.get()
                yield event.to_sse()
                if event.event == "done":
                    return
        finally:
            meter.unsubscribe(queue)

    return StreamingResponse(event_source(), media_type="text/event-stream", headers=SSE_HEADERS)
