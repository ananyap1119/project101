# Audit: what was wrong, what was fixed, what is still open

Audit of the repository as it stood at commit `64fbc77` ("preserve local work
before system reset"), and the changes made on branch `fix/audit-and-benchmark`.

## 1. What was wrong

### It did not run from a clean clone
- `import urllib3` in three modules, but `urllib3` was never declared. A fresh
  install could not import the backend at all: the server, every script and
  both test files failed at import time.
- `scripts/run_baseline.py` imported a name (`MODEL`) that no longer existed.
- Setup needed `uv`, which the README never mentioned; `make setup` called
  `npm.cmd`, so the documented macOS/Linux path could not work.
- `backend/main.py` and `scripts/run-backend.ps1` hard-coded one machine's
  ffmpeg install path, pinned to a version (8.1.1) that was no longer the one
  installed. `.claude/settings.json` (personal tool permissions and absolute
  `C:\Users\…` paths) was committed.
- The "full_optimized" configuration always opened a visible browser window
  with 300 ms slow-motion, regardless of the `headed` flag, so it could not run
  on a server or in CI.

### Security
- TLS verification was disabled (`verify=False`) on every API client — the
  OpenRouter, Sarvam and Anthropic keys were sent over connections that
  accepted any certificate — and the resulting warnings were suppressed.
  `npm install --strict-ssl=false` did the same for dependencies.
- `POST /benchmark-results` and `DELETE /benchmark-results` were
  unauthenticated: anyone who could reach the port could inject fabricated
  benchmark rows into the dashboard or wipe the real ones.
- The server bound to `0.0.0.0` by default with credentialed CORS, exposing an
  unauthenticated API that drives a browser to the whole network.
- `NTESTask.reset()` ran `shutil.rmtree("./downloads")` relative to whatever
  the working directory happened to be.
- No secrets were found in the repository or its history.

### The benchmark did not measure what it claimed
- **The "optimized" agent was mostly a script.** Before the model was called,
  a hard-coded Playwright routine typed the train number into NTES and pressed
  Enter. The task was usually complete with zero model calls; a
  `benchmark_force_model_step` flag then forced one call so the token count was
  not zero. The reported "4.15× fewer tokens" compared a multi-step screenshot
  loop against roughly one forced call.
- The "competent" baseline called the same script, so neither arm was a clean
  measurement of an agent.
- **The success check passed on almost anything**: any capitalised word plus
  any of "running / late / departed / arrived …" anywhere on the page.
- One task, one train number, one run, on a live site — not reproducible, and
  n = 1.
- The headline numbers in the README (4.15×, 3.05×, 1.65×) had no saved result
  file, log or command behind them. Results lived only in process memory.
- Summarisation and speculation calls were real, billed model calls that were
  left out of the token and cost totals.
- The five ablation configs were labelled "SoM" (Set-of-Marks), but
  `som.py` was never imported; "SoM only" was the DOM text extractor.
- "Layer 4 — speculative execution" could never run: every task set
  `speculation_enabled = False`.
- Latency included a fixed 5-second sleep before closing a visible browser.
- Input tokens were reported as "vision tokens" and output tokens as "context
  tokens" in the API and the dashboard.
- The dashboard's benchmark tab polled `GET /benchmark-results` every 1.5 s;
  it was not streamed over SSE (only voice runs were).

### README claims the code did not back
- "Stubbed Sarvam, Claude, and router clients" / "Supabase recipe storage
  stub" sat next to a description of a finished product. `RecipeStore` was a
  no-op, `ClaudeClient` was never instantiated, and `supabase`, `anthropic` and
  `pillow` were dependencies of dead code.
- With no Sarvam key the voice endpoint silently returned a canned transcript
  ("Train 22691 abhi kahan hai") and canned replies, so the demo appeared to
  work when nothing was configured.
- "`POST /run` starts baseline and optimized agents in parallel" was true for
  one of six tasks.

### Code quality
- `backend/agents/optimized.py` was 1,846 lines: the agent loop, Blinkit,
  NTES, Amazon and Flipkart scraping, and benchmark special-cases in one file.
- The action parser, the `.env` loader and a dozen helpers were copy-pasted
  between files; `SarvamClient.extract_intent` was defined twice.
- Browser launch, teardown and navigation had no error handling of their own;
  a missing Chromium surfaced as a raw stack trace.
- Run state accumulated in module-level dicts forever.
- 7 unit tests, none touching the agents, the API or the meter; no CI.

## 2. What was fixed

| Area | Change |
|---|---|
| Install | `pip install -e ".[dev]"` on any OS; dependencies match imports (7 runtime packages, down from 9); setup scripts for PowerShell and `make`; `python -m backend` entry point. |
| Config | One `backend/config.py`; everything from env / `.env`; `.env.example` documents every variable. No machine paths. `.claude/` untracked. |
| Security | TLS verification always on (use `SSL_CERT_FILE` behind a proxy). Result-injection endpoints removed. Binds to `127.0.0.1`. CORS limited to localhost, no credentials. Upload size cap on `/voice`. |
| Guardrails | New `backend/agents/guardrails.py`: purchase/checkout controls and pages, sign-in pages and password fields are refused in code for both agents; a refusal ends the run. Tested against the fixture checkout page. |
| Structure | Shared agent loop (`agents/base.py`); the two agents differ only in observe/act. Site scripting isolated in `agents/site_helpers.py` and opt-in per task. API split into `api/runs.py`, `api/voice.py`, `api/bench.py`. `optimized.py` went from 1,846 lines to 265. |
| Error handling | `browser/session.py` owns launch/teardown (clear "run `playwright install`" error, bounded close). Model client retries transient failures with backoff and raises a typed error. An agent run always returns a result: `browser_unavailable`, `browser_error`, `model_error`, `budget_exceeded`, `guardrail_blocked`, `stuck_repeating_action`, `max_steps_reached`. |
| Honesty | No canned transcripts or replies: voice endpoints return 503 without `SARVAM_API_KEY`. Unknown model prices give cost "n/a" instead of a guessed fallback. Summarisation calls are counted. Token fields renamed to input/output. |
| Benchmark | New `backend/bench/`: 8 deterministic tasks on 3 local fixture sites, same model / step budget / checker for both agents, no scripted help, answer **and** page-state verification, results saved to JSON, streamed over SSE to a rebuilt dashboard tab. Optional `--suite live`. The baseline is given the vision model's coordinate convention so it is a fair opponent. |
| Tests | 88 tests (unit, API, and browser end-to-end through both agents). GitHub Actions workflow runs lint, tests and the dashboard build. |
| Removed | Dead code: `som.py`, `claude.py`, `recipes/`, `browser/controller.py`, speculation, first-step cache, legacy stub methods, broken runner scripts, `uv.lock`. |

## 3. Still open

- **Benchmark numbers come from a small local model.** See the README: the
  only model reachable without an API key on the audit machine was a 2B-parameter
  local model. The harness is model-agnostic; rerun with a hosted
  vision model for numbers that reflect a production setup.
- **`shop_price` can be answered from the home page** without searching; tighten it
  (and bump the suite version) before the next published run.
- **Only one trial was run**, and the local model was not perfectly repeatable
  between runs; the published gap (5/8 vs 3/8) needs repeated trials.
- **Live-site flows were not re-run.** The NTES, Blinkit, Amazon and Flipkart
  helpers were moved, not rewritten, and the live sites were deliberately not
  exercised during this work (no keys, and no logging in or adding to real
  carts). They need one manual pass with keys in place. Site selectors in
  `site_helpers.py` (especially Flipkart's hashed class names) will have
  drifted since they were written.
- **The voice pipeline is untested end to end** for the same reason (needs
  `SARVAM_API_KEY`). The pure parts (intent → task, spoken train numbers,
  script detection) are unit-tested.
- **Model ids and prices** in `.env.example` / `pricing.py` are carried over
  from the original code and were not checked against OpenRouter's current
  catalogue.
- The live suite's checks are plausibility checks (an answer of the right
  shape), not ground truth.
- The old demo links and headline multipliers were removed from the README;
  the linked videos show the previous implementation.
- No authentication on the API — acceptable on loopback, not for deployment.
