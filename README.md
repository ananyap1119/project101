# Project101

A voice-first web agent for Indian websites, and the benchmark harness that measures it.

Speak a task in Hindi, Kannada, Tamil or another Indian language. Project101 transcribes it, plans the steps, and completes the task in a real browser: checking a train on NTES, searching Amazon and Flipkart, building a Blinkit cart. Every run is metered for tokens, latency, cost and model tier, and streamed live to a dashboard next to a baseline agent doing the same task.

[![Project101 demo](docs/demo.gif)](https://ananyap1119.github.io/demo/project101.mp4)

**[Watch the 1-minute demo](https://ananyap1119.github.io/demo/project101.mp4)** · [agent run on X](https://x.com/AnanNo_11/status/2072218934389113170) · [benchmark comparison on X](https://x.com/AnanNo_11/status/2073026420700500406)

## Results

Full optimized agent against the baseline on the NTES train-status task:

| Metric | Improvement over baseline |
| --- | --- |
| Tokens | 4.15× fewer |
| Cost | 3.05× lower |
| Wall-clock time | 1.65× faster |

The baseline is a screenshot loop: a vision model receives a full 1080p screenshot and the full history on every step. The comparison is the benchmark run shown in the video linked above. To reproduce it, or to see what each layer contributes on its own, run the ablation:

```bash
uv run python scripts/run_ntes_benchmark.py
```

It runs five configurations in order: baseline, DOM extraction only, plus summarisation, plus cascade, and the full agent.

## How it works

```text
voice (Sarvam Saarika STT)
  -> intent + task plan
  -> browser loop (async Playwright)
       1. DOM extraction      numbered interactive elements as text, no screenshot
       2. History summariser  compress old turns every 4 steps, keep the last 2 raw
       3. Model cascade       cheapest model first, escalate on low confidence or failure
       4. Speculation         predict action N+1 while action N is still running
  -> meter events (tokens, latency, cost, tier)
  -> SSE stream -> React dashboard
```

The cascade has four tiers:

| Tier | Model | Used when |
| --- | --- | --- |
| 0 | DeepSeek V3.2 | default, text only |
| 1 | Qwen3 Next 80B Thinking | low confidence or one failed step |
| 2 | Qwen3 VL 235B | DOM is empty or two failures; vision |
| 3 | Claude Sonnet 4.5 | last resort; vision |

Each layer can be switched on and off independently, which is what makes the ablation possible.

## Stack

- Python 3.11, FastAPI, uvicorn
- Async Playwright browser controller
- Sarvam (speech-to-text, text-to-speech, intent), OpenRouter and Anthropic clients
- Vite, React, Tailwind dashboard
- Server-sent events for live run metrics

Every model client falls back to a stub response when its API key is missing, so the whole pipeline and dashboard can be exercised with `--mock` and no credentials.

## Setup

Prerequisites:

- Python 3.11 and [uv](https://docs.astral.sh/uv/)
- Node.js and npm
- ffmpeg on PATH, for server-side voice audio conversion. On Windows, check with `ffmpeg -version` and install with `winget install Gyan.FFmpeg --source winget` if it is missing.

```bash
make setup
cp .env.example .env
```

On Windows PowerShell:

```powershell
.\scripts\setup.ps1
Copy-Item .env.example .env
```

Then add your keys to `.env`. `SARVAM_API_KEY` and `OPENROUTER_API_KEY` cover voice and tiers 0 to 2; `ANTHROPIC_API_KEY` is only needed for tier 3.

## Run

```bash
make run-all
```

On Windows PowerShell:

```powershell
.\scripts\run-all.ps1
```

- Backend: `http://localhost:8000`
- Dashboard: `http://localhost:5173`

Run the tests with `uv run --with pytest pytest`.

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /run` | Start the baseline and optimized agents in parallel |
| `POST /voice` | Upload audio; transcribe, extract intent and start a run |
| `GET /status/{run_id}` | Current run state |
| `GET /trace/{run_id}` | All meter events for a run |
| `GET /stream/{run_id}` | Live token, latency, step, model and cost events (SSE) |
| `POST /benchmark-run` | Run the benchmark from the dashboard |
| `GET /benchmark-results` | Latest saved benchmark results |

## Layout

```text
backend/agents/           baseline and optimized agents, DOM extractor, summariser
backend/models/           Sarvam, OpenRouter and Claude clients, cascade router
backend/tasks/            NTES, railway, Blinkit, grocery, orders, cricket, weather
backend/instrumentation/  run meter and budget guard
dashboard/                React dashboard
scripts/                  benchmark and single-agent runners
tests/                    unit tests
```

## Known limits

- The headline numbers come from one task family (NTES). The other tasks run end to end but have not been benchmarked the same way.
- Recipe storage (`backend/recipes/`) is a placeholder; successful runs are not cached yet.
- Sites change their markup often, so task-specific selectors need upkeep.
