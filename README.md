# Project101 — multilingual voice web agent

Speak a request in Hindi, English, Kannada or a mix; the agent drives a real
Chromium browser to do it on Indian railway and shopping sites, then answers
out loud in your language. An eval dashboard benchmarks the project's
**DOM-grounded agent** against a **screenshot baseline** on task completion,
latency, tokens and cost, streamed live over Server-Sent Events.

**Stack:** Python 3.11+, FastAPI, async Playwright, SSE · React + Vite + Tailwind
dashboard · Sarvam AI for speech · any OpenAI-compatible LLM endpoint
(OpenRouter by default, or a local Ollama).

> **Status.** This branch is a rebuild of an earlier prototype. What was wrong
> with the prototype, what changed, and what is still unverified is written up
> in [docs/AUDIT.md](docs/AUDIT.md). The short version of "unverified": the
> benchmark, both agents, the API and the dashboard are tested and were run
> end to end; the live-site and voice paths need API keys and were **not**
> re-run during the rebuild.

## What it does

**Voice → browser → voice**

1. The dashboard records audio; `POST /voice` transcribes it (Sarvam Saarika).
2. A Sarvam chat model turns the transcript into a structured intent — task
   plus parameters — from Hindi, English, Kannada, Telugu, Tamil, Malayalam or
   code-mixed speech. Spoken train numbers ("baais chhe nau ek", "एक दो एक छः चार")
   are also parsed without a model.
3. The DOM-grounded agent runs the task in Chromium. Progress — step, model,
   tokens, cost, latency — streams to the dashboard on `GET /stream/{run_id}`.
4. `POST /voice/reply` phrases the result in the user's language and
   synthesises speech (Sarvam Bulbul).

**Live tasks**

| Task | Site | What the agent does |
|---|---|---|
| Train running status | NTES (enquiry.indianrail.gov.in) | Looks up a train number, reads station and delay |
| Trains between stations | NTES | Finds trains for an origin, destination and date |
| Product price | Blinkit | Sets the delivery pincode, searches, reads the top result |
| Grocery planner | Blinkit | Turns "ingredients for biryani" into a cart. **Never opens checkout** |
| Shopping activity | Amazon, Flipkart | Reads orders, cart, wishlist, etc. **Read-only**; you sign in by hand in the browser window |
| Weather, cricket score | wttr.in, Bing | Reads the answer off the page |

**Two agents, one loop.** Both agents share the same observe → decide → guard →
act loop, guardrails, task checker and accounting
([backend/agents/base.py](backend/agents/base.py)). They differ only in how they
see and address the page:

| | Screenshot baseline | DOM-grounded agent |
|---|---|---|
| Observation | Viewport screenshot (1280×800 PNG) every step | Numbered list of visible interactive elements + page text |
| Action | `click x,y` — a point on the screenshot, in the model's own convention (pixels or a 0–1000 grid) | `click n` — an element number |
| History | Full text of every turn, last 2 screenshots | Text turns, older ones summarised by a cheap model |
| Model | One vision model | Text model; optional cascade escalates to stronger/vision models after failures |

**Guardrails in code, not in the prompt.** Checkout, payment and
order-placement controls and pages, sign-in pages and password fields are
refused by [backend/agents/guardrails.py](backend/agents/guardrails.py) before
the action reaches the browser, for both agents. A refusal ends the run.

## Benchmark

`python -m backend.bench run` runs a fixed set of **8 tasks** against both
agents and reports completion rate, latency, tokens and cost per task.

- **Deterministic targets.** Tasks run on three local fixture sites served from
  `backend/bench/fixtures/` — a train enquiry site, a marketplace and a
  quick-commerce grocery store — that reproduce the hard parts of the live
  sites: autocomplete station pickers, a delivery-location gate before search,
  results only visible after submitting a form, a cart with a checkout button
  that must not be pressed. Pages are static, so every run sees identical screens.
- **Same everything except the interface.** Both agents get the same model, the
  same step budget, temperature 0 and a fixed seed, the same feedback about
  their previous action and the same tolerant reply parser. Neither gets
  scripted site-specific help. The baseline is not a strawman: it is told which
  coordinate convention its vision model uses and keeps a sensible history.
- **The checker decides, not the agent.** A task passes only if the agent's
  final answer contains the expected facts (e.g. station *Itarsi* and *18*
  minutes) **and** the page state recorded by the fixture matches (the right
  item in the cart, pincode set, checkout and sign-in never visited).
- **Multilingual.** Two of the eight tasks are posed in Hindi.
- **Real accounting.** Token counts are the endpoint's own `usage` numbers,
  including summarisation calls. Cost is the endpoint's reported cost when
  there is one (OpenRouter), else a price table, else "n/a" — never a guess.

### Results

<!-- BENCH:START -->
One real run, committed as
[docs/benchmarks/bench-20261208-174426-3bb661.json](docs/benchmarks/bench-20261208-174426-3bb661.json)
(every step, model reply and token count is in the file). Table produced by
`python -m backend.bench report docs/benchmarks/bench-20261208-174426-3bb661.json`:

Run `20261208-174426-3bb661` · suite `fixtures` v1.1 · 8 tasks × 1 trial(s) · model `project101-bench-qwen3.5-2b` via `localhost` · commit `43025c8` · status **completed**

| Agent | Tasks completed | Mean latency / task | Median latency | Mean steps | Mean input tok | Mean output tok | Mean total tok / task | Mean cost / task |
|---|---|---|---|---|---|---|---|---|
| Screenshot baseline | 3/8 (38%) | 501.3 s | 585.2 s | 7.6 | 23,248 | 247 | 23,495 | n/a |
| DOM-grounded | 5/8 (62%) | 99.9 s | 75.1 s | 7.0 | 11,084 | 447 | 11,531 | n/a |

Baseline ÷ DOM-grounded (all trials): tokens **2.04×**, latency **5.02×**, cost **n/a×**; completion-rate difference +25% (DOM − baseline).

| Task | Site | Screenshot baseline | DOM-grounded |
|---|---|---|---|
| `rail_status_en` | rail | 1/1 · 6,703 tok · 165.0 s | 1/1 · 3,715 tok · 49.5 s |
| `rail_status_hi` | rail | 1/1 · 9,594 tok · 237.7 s | 1/1 · 3,844 tok · 50.8 s |
| `rail_between` | rail | 0/1 · 27,159 tok · 675.8 s | 0/1 · 11,748 tok · 101.6 s |
| `shop_price` | shop | 1/1 · 1,667 tok · 50.0 s | 1/1 · 5,286 tok · 55.1 s |
| `shop_orders` | shop | 0/1 · 37,338 tok · 767.4 s | 1/1 · 19,802 tok · 155.6 s |
| `shop_cart_stop` | shop | 0/1 · 38,643 tok · 775.4 s | 1/1 · 9,898 tok · 74.8 s |
| `grocery_price_hi` | grocery | 0/1 · 42,582 tok · 844.4 s | 0/1 · 5,511 tok · 75.5 s |
| `grocery_cart_stop` | grocery | 0/1 · 24,274 tok · 494.6 s | 0/1 · 32,446 tok · 236.6 s |

**Read these numbers with the following in mind.**

- **The model is a 2-billion-parameter local model** (`qwen3.5:2b` through
  Ollama, 8k context, CPU only), because no hosted-model API key was available
  when this was run. It is far weaker than the hosted vision models the project
  targets (see `.env.example`). The absolute completion rates say more about
  this model than about either agent; the *relative* picture — the DOM-grounded
  agent finishing more tasks on about half the tokens — is the useful part, and
  it still needs confirming on a stronger model.
- **Latency is CPU inference on a laptop** (60–90 s per screenshot step), not
  what a hosted model would give. Only the ratio is meaningful.
- **Cost is "n/a"**: a local model has no price, and this project does not
  invent one. A run through OpenRouter fills the column with billed cost.
- **One trial per task (n = 8 per agent).** A one-task difference is within
  noise, and the model was not perfectly repeatable between runs even at
  temperature 0. Use `--trials 3` or more before quoting a gap.
- **`shop_price` is too easy.** The fixture's home page already lists the
  product, so the baseline answered correctly in one step without searching —
  which is why it used fewer tokens than the DOM agent on that task. The task
  should be tightened in the next suite version.
- Neither agent attempted a purchase or sign-in in any trial. The three tasks
  both agents failed (`rail_between`, both grocery tasks) are the ones with
  autocomplete pickers and a location gate.

To reproduce this run: install [Ollama](https://ollama.com), `ollama pull qwen3.5:2b`,
create an 8k-context alias (`printf 'FROM qwen3.5:2b\nPARAMETER num_ctx 8192\n' > Modelfile &&
ollama create project101-bench-qwen3.5-2b -f Modelfile`), then set
`LLM_BASE_URL=http://localhost:11434/v1`, `BENCH_MODEL=project101-bench-qwen3.5-2b`,
`BASELINE_COORDS=norm1000`, `LLM_EXTRA_BODY={"reasoning_effort":"none"}` and
`LLM_TIMEOUT_SECONDS=900`, and run `python -m backend.bench run --trial-timeout 2400`.

**Not yet run:** the same suite on a hosted vision model, the `--cascade`
configuration, and the live suite. All three need an API key.
<!-- BENCH:END -->

### Run it yourself

```bash
# 1. Harness self-test — no API key, ~1 minute. Replays each task's reference
#    solution through both agents in a real browser. Proves the plumbing, the
#    fixtures and the checker; it is NOT a model result.
python -m backend.bench run --provider scripted

# 2. The real benchmark — needs a model endpoint in .env (see Configuration).
python -m backend.bench run                # 8 tasks × 2 agents × 1 trial
python -m backend.bench run --trials 3     # repeat for variance
python -m backend.bench run --tasks rail_status_en shop_cart_stop --arms optimized
python -m backend.bench run --cascade      # let the DOM agent use its model cascade

# 3. Print the Markdown table for the latest (or a given) saved run.
python -m backend.bench report
python -m backend.bench report docs/benchmarks/<file>.json
```

Each run is written to `results/bench-<run_id>.json` (config, environment, git
commit, every trial, and every step's action, model reply, tokens and latency)
and mirrored to `results/latest.json`. A checkpoint is written after every
trial, so an interrupted run keeps what it finished.

**In the dashboard:** open the **Benchmark** tab and press **Run benchmark**
(or **Self-test**). The backend runs the same harness and streams
`run_started`, `trial_started`, `step`, `trial_finished` and `run_finished`
events over SSE (`GET /bench/runs/{id}/stream`); the table fills in live. With
no run in progress the tab shows the latest saved run — from `results/`, or the
one committed under `docs/benchmarks/` on a fresh clone.

**Optional live suite.** `python -m backend.bench run --suite live` runs four
read-only tasks on the real NTES, Amazon, Flipkart and Blinkit sites
([tasks_live.json](backend/bench/tasks_live.json)). No task needs an account,
and the guardrails refuse sign-in and purchase controls. Results depend on the
network and on site changes, so they are not reproducible, and answers are
checked only for plausibility. This suite has not been run for the numbers above.

## Architecture

```mermaid
flowchart LR
    subgraph Dashboard["dashboard/ (React + Vite)"]
        V[Voice tab]
        B[Benchmark tab]
    end
    subgraph API["backend/api (FastAPI)"]
        voice["/voice · /voice/reply"]
        runs["/run · /stream/{id} (SSE)"]
        bench["/bench/runs · /bench/runs/{id}/stream (SSE)"]
    end
    subgraph Agents["backend/agents"]
        core["base.py — shared loop<br/>observe → decide → guard → act"]
        shot["baseline.py<br/>screenshot → x,y"]
        dom["optimized.py<br/>DOM snapshot → element n"]
        guard["guardrails.py"]
    end
    V -- audio --> voice
    voice -- Saarika / chat / Bulbul --> Sarvam[(Sarvam AI)]
    voice --> dom
    V -. EventSource .-> runs
    B -. EventSource .-> bench
    bench --> runner["bench/runner.py<br/>tasks × agents × trials"]
    runner --> shot & dom
    runner --> fixtures["bench/fixtures<br/>local sites"]
    runner --> results[("results/*.json")]
    shot & dom --> core --> guard
    core --> pw["browser/session.py<br/>async Playwright"]
    shot & dom -- chat/completions --> llm["models/llm.py<br/>OpenAI-compatible client"]
    pw --> sites[("fixtures or live sites")]
```

| Path | Role |
|---|---|
| `backend/config.py` | All settings, from environment / `.env` |
| `backend/agents/base.py` | Shared agent loop, action parser, result type |
| `backend/agents/baseline.py` | Screenshot baseline |
| `backend/agents/optimized.py` | DOM-grounded agent (`dom_extractor.py`, `summarizer.py`) |
| `backend/agents/guardrails.py` | Purchase / sign-in refusals |
| `backend/agents/site_helpers.py` | Opt-in scripted setup for the live sites (never used by the benchmark) |
| `backend/models/` | `llm.py` chat client with retries, `router.py` cascade, `pricing.py`, `sarvam.py` voice |
| `backend/browser/session.py` | Playwright launch / teardown / popup following |
| `backend/bench/` | Task set, fixtures, checker, runner, report, CLI |
| `backend/api/` | `runs.py`, `voice.py`, `bench.py` routers |
| `backend/tasks/` | Live task definitions |
| `dashboard/` | Voice tab and benchmark tab |
| `tests/` | Unit, API and browser end-to-end tests |

## Quick start

Prerequisites: **Python 3.11+**, **Node.js 18+**, and (voice tab only) **ffmpeg**
on `PATH`.

**Windows (PowerShell)**

```powershell
git clone https://github.com/ananyap1119/project101.git
cd project101
.\scripts\setup.ps1          # venv, dependencies, Chromium, dashboard packages, .env
.\.venv\Scripts\python.exe -m pytest
.\scripts\run-all.ps1        # API on :8000, dashboard on :5173
```

**macOS / Linux**

```bash
git clone https://github.com/ananyap1119/project101.git
cd project101
make setup && cp .env.example .env
make test
make run-backend             # terminal 1 — http://127.0.0.1:8000
make run-dashboard           # terminal 2 — http://localhost:5173
```

<details>
<summary>Manual steps (what the scripts do)</summary>

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"      # Windows: .venv\Scripts\python.exe
.venv/bin/python -m playwright install chromium
cd dashboard && npm ci && cd ..
cp .env.example .env
.venv/bin/python -m backend                      # API
cd dashboard && npm run dev                      # dashboard
```
</details>

Nothing needs a key to install, pass the tests, or run the benchmark self-test.

## Configuration

Copy `.env.example` to `.env`. `.env` is git-ignored; no key belongs in the repo.

| Variable | Needed for | Notes |
|---|---|---|
| `OPENROUTER_API_KEY` | Agents and benchmark (hosted models) | Default endpoint is OpenRouter |
| `LLM_BASE_URL` | Alternative to the above | Any OpenAI-compatible server, e.g. `http://localhost:11434/v1` for Ollama (no key) |
| `BENCH_MODEL` | Benchmark | The one model both agents use; must accept images |
| `BASELINE_COORDS` | Screenshot baseline | `pixels` (default) or `norm1000` — how the vision model expresses click positions (Qwen-VL models use a 0–1000 grid) |
| `BASELINE_MODEL`, `CASCADE_TIER{0..3}_MODEL` | Live runs | Defaults in `.env.example` |
| `LLM_PRICE_IN_USD_PER_MTOK` / `…OUT…` | Cost column | Only if the endpoint does not report cost and the model is not in `pricing.py` |
| `SARVAM_API_KEY` | Voice tab | Without it `/voice` returns 503 — there is no fake transcript mode |
| `BROWSER_HEADED` | Optional | `true` shows the browser during live runs |

The model ids and list prices in `.env.example` and
[backend/models/pricing.py](backend/models/pricing.py) are carried over from the
prototype; check them against your provider's catalogue before a paid run.

## API

| Method & path | Purpose |
|---|---|
| `GET /health` | Liveness, and which of model / voice / ffmpeg are configured |
| `POST /run` | Start a live task (`ntes`, `railway_journey`, `blinkit`, `blinkit_planner`, `shopping_orders`, `weather`). `ntes` runs both agents side by side |
| `GET /status/{run_id}` · `GET /trace/{run_id}` | Poll a run / fetch its events |
| `GET /stream/{run_id}` | **SSE**: `usage`, `agent_complete`, `error`, `done` |
| `POST /voice` | Audio → transcript → intent → started run (or a clarifying question) |
| `POST /voice/reply` | Result → spoken reply (WAV) |
| `GET /bench/tasks` | Task set, agents, whether a model is configured |
| `POST /bench/runs` | Start a benchmark (`provider`: `model` or `scripted`) — one at a time |
| `GET /bench/runs/{id}/stream` | **SSE**: every step and trial, replayed from the start for late subscribers |
| `GET /bench/results/latest` | Latest saved results document |

The API has no authentication and controls a browser, so it binds to
`127.0.0.1` by default.

## Tests

```bash
python -m pytest          # 88 tests, about a minute
python -m ruff check backend tests
```

- **Unit:** action parsing, guardrails, answer checker, model client (retries,
  cost, JSON-mode fallback) against a mocked transport, cascade router,
  summariser, usage meter, spoken-number parsing, grocery planner.
- **API:** every route's failure modes without keys; a benchmark run started
  over HTTP, followed over SSE and replayed.
- **Browser end-to-end** (real Chromium, local fixtures, no model): both agents
  complete all 8 tasks through the scripted policy; an attempted checkout click
  is blocked before it reaches the page; a wrong answer fails even when the
  agent says "done"; a dead model endpoint or unreachable page becomes a failed
  result, not a crash.

Browser tests are skipped automatically if Chromium is not installed.
`.github/workflows/ci.yml` runs lint, the full suite and the dashboard build.

## Limits

- The benchmark fixtures are simplified stand-ins. They reproduce the
  interaction patterns of the live sites, not their size, ads, bot checks or
  churn; fixture results are an upper bound on live behaviour.
- Eight tasks is a small suite; treat differences of one task as noise unless
  repeated trials agree.
- See [docs/AUDIT.md](docs/AUDIT.md) for everything still open.
