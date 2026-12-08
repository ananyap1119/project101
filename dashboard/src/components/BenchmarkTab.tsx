import { CheckCircle2, CircleDashed, FlaskConical, Loader2, Play, XCircle } from "lucide-react";
import { useEffect, useReducer, useRef } from "react";
import {
  AgentId, AgentStats, BenchEvent, BenchInfo, BenchTaskInfo, ResultsDocument, RunConfig, Summary,
  TrialRow, connectBenchStream, fetchActiveRun, fetchBenchInfo, fetchLatestResults, startBenchRun,
} from "../lib/bench";

const AGENTS: { id: AgentId; label: string; blurb: string }[] = [
  { id: "baseline", label: "Screenshot baseline", blurb: "screenshot in · pixel coordinates out" },
  { id: "optimized", label: "DOM-grounded agent", blurb: "element list + page text in · element numbers out" },
];

type Cell = {
  trials: number;
  successes: number;
  tokens: number;
  latency: number;
  running: boolean;
  liveSteps: number;
  liveTokens: number;
  lastReason: string;
};

type FeedLine = { key: string; text: string };

type State = {
  info: BenchInfo | null;
  phase: "loading" | "idle" | "running" | "finished";
  source: "none" | "saved" | "live";
  runId: string;
  startedAt: string;
  config: RunConfig | null;
  tasks: BenchTaskInfo[];
  cells: Record<string, Cell>;
  summary: Summary | null;
  done: number;
  total: number;
  feed: FeedLine[];
  error: string;
  trialsChoice: number;
};

type Action =
  | { kind: "info"; info: BenchInfo | null }
  | { kind: "saved"; doc: ResultsDocument | null }
  | { kind: "event"; event: BenchEvent }
  | { kind: "starting" }
  | { kind: "error"; message: string }
  | { kind: "trials"; value: number };

const emptyCell: Cell = {
  trials: 0, successes: 0, tokens: 0, latency: 0, running: false, liveSteps: 0, liveTokens: 0, lastReason: "",
};
const cellKey = (taskId: string, agent: string) => `${taskId}:${agent}`;

function applyTrial(cells: Record<string, Cell>, trial: TrialRow): Record<string, Cell> {
  const key = cellKey(trial.task_id, trial.agent);
  const cell = cells[key] ?? emptyCell;
  return {
    ...cells,
    [key]: {
      trials: cell.trials + 1,
      successes: cell.successes + (trial.success ? 1 : 0),
      tokens: cell.tokens + trial.total_tokens,
      latency: cell.latency + trial.latency_s,
      running: false,
      liveSteps: 0,
      liveTokens: 0,
      lastReason: trial.success ? "" : trial.failure_reason || trial.final_step,
    },
  };
}

const initialState: State = {
  info: null, phase: "loading", source: "none", runId: "", startedAt: "", config: null, tasks: [],
  cells: {}, summary: null, done: 0, total: 0, feed: [], error: "", trialsChoice: 1,
};

function reducer(state: State, action: Action): State {
  switch (action.kind) {
    case "info":
      return { ...state, info: action.info, tasks: state.tasks.length ? state.tasks : action.info?.tasks ?? [] };
    case "saved": {
      if (state.source === "live") return state;
      const doc = action.doc;
      if (!doc) return { ...state, phase: "idle" };
      return {
        ...state,
        phase: "finished", source: "saved", runId: doc.run_id, startedAt: doc.started_at,
        config: doc.config, tasks: doc.tasks, summary: doc.summary,
        cells: doc.trials.reduce(applyTrial, {} as Record<string, Cell>),
        done: doc.trials.length, total: doc.trials.length, feed: [], error: "",
      };
    }
    case "starting":
      return { ...state, phase: "running", source: "live", cells: {}, summary: null, done: 0, total: 0, feed: [], error: "" };
    case "error":
      return { ...state, phase: state.source === "live" ? "finished" : state.phase === "loading" ? "idle" : state.phase, error: action.message };
    case "trials":
      return { ...state, trialsChoice: action.value };
    case "event": {
      const event = action.event;
      switch (event.type) {
        case "run_started":
          return {
            ...state, phase: "running", source: "live", runId: event.run_id, startedAt: "",
            config: event.config, tasks: event.tasks, cells: {}, summary: null,
            done: 0, total: event.total_trials, feed: [], error: "",
          };
        case "trial_started": {
          const key = cellKey(event.task_id, event.agent);
          return { ...state, cells: { ...state.cells, [key]: { ...(state.cells[key] ?? emptyCell), running: true, liveSteps: 0, liveTokens: 0 } } };
        }
        case "step": {
          const key = cellKey(event.task_id, event.agent);
          const cell = state.cells[key] ?? emptyCell;
          const tokens = event.step.input_tokens + event.step.output_tokens;
          const line: FeedLine = {
            key: `${key}:${event.trial}:${event.step.step}`,
            text: `${event.task_id} · ${event.agent} · step ${event.step.step}: ${JSON.stringify(event.step.action)}`
              + ` — ${tokens.toLocaleString()} tok, ${(event.step.latency_ms / 1000).toFixed(1)} s`,
          };
          return {
            ...state,
            cells: { ...state.cells, [key]: { ...cell, running: true, liveSteps: event.step.step, liveTokens: cell.liveTokens + tokens } },
            feed: [line, ...state.feed].slice(0, 8),
          };
        }
        case "trial_finished":
          return { ...state, cells: applyTrial(state.cells, event.trial), summary: event.summary, done: event.index, total: event.total_trials };
        case "run_finished":
          return {
            ...state, phase: "finished", summary: event.summary ?? state.summary,
            error: event.status === "completed" ? "" : event.error || `Run ${event.status}`,
          };
      }
    }
  }
  return state;
}

const fmt = (value: number | null | undefined, digits = 0) =>
  value === null || value === undefined ? "n/a" : value.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });

function StatCard({ label, stats }: { label: string; stats: AgentStats | undefined }) {
  const rows: [string, string][] = stats
    ? [
        ["Tasks completed", `${stats.successes}/${stats.trials} (${Math.round(stats.completion_rate * 100)}%)`],
        ["Mean latency / task", `${fmt(stats.latency_s_mean, 1)} s`],
        ["Mean tokens / task", fmt(stats.total_tokens_mean)],
        ["Mean cost / task", stats.cost_usd_mean === null ? "n/a" : `$${stats.cost_usd_mean.toFixed(5)}`],
      ]
    : [];
  return (
    <div className="rounded-2xl border border-zinc-800 bg-zinc-900 p-5">
      <h3 className="text-sm font-semibold text-zinc-100">{label}</h3>
      {stats ? (
        <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-3">
          {rows.map(([name, value]) => (
            <div key={name}>
              <dt className="text-xs uppercase tracking-widest text-zinc-500">{name}</dt>
              <dd className="mt-1 font-mono text-lg text-zinc-100">{value}</dd>
            </div>
          ))}
        </dl>
      ) : (
        <p className="mt-4 text-sm text-zinc-500">No trials yet.</p>
      )}
    </div>
  );
}

function CellView({ cell }: { cell: Cell | undefined }) {
  if (!cell || (cell.trials === 0 && !cell.running)) {
    return <span className="inline-flex items-center gap-1.5 text-zinc-600"><CircleDashed size={14} /> pending</span>;
  }
  if (cell.running) {
    return (
      <span className="inline-flex items-center gap-1.5 text-violet-300">
        <Loader2 size={14} className="animate-spin" /> running · step {cell.liveSteps} · {cell.liveTokens.toLocaleString()} tok
      </span>
    );
  }
  const allPassed = cell.successes === cell.trials;
  const Icon = allPassed ? CheckCircle2 : XCircle;
  return (
    <span className={`inline-flex flex-wrap items-center gap-1.5 ${allPassed ? "text-emerald-300" : cell.successes ? "text-amber-300" : "text-red-300"}`}>
      <Icon size={14} />
      {cell.trials === 1 ? (allPassed ? "pass" : "fail") : `${cell.successes}/${cell.trials} pass`}
      <span className="text-zinc-500">
        · {fmt(cell.tokens / cell.trials)} tok · {fmt(cell.latency / cell.trials, 1)} s
      </span>
      {!allPassed && cell.lastReason && (
        <span className="basis-full truncate text-xs text-zinc-500" title={cell.lastReason}>{cell.lastReason}</span>
      )}
    </span>
  );
}

export function BenchmarkTab() {
  const [state, dispatch] = useReducer(reducer, initialState);
  const sourceRef = useRef<EventSource | null>(null);

  function follow(runId: string) {
    sourceRef.current?.close();
    sourceRef.current = connectBenchStream(
      runId,
      (event) => dispatch({ kind: "event", event }),
      () => dispatch({ kind: "error", message: "Lost the live stream. Reload to re-attach or see the saved result." }),
    );
  }

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [info, active] = await Promise.all([fetchBenchInfo(), fetchActiveRun()]);
        if (cancelled) return;
        dispatch({ kind: "info", info });
        if (active?.run_id) {
          dispatch({ kind: "starting" });
          follow(active.run_id);
        } else {
          dispatch({ kind: "saved", doc: await fetchLatestResults() });
        }
      } catch {
        if (!cancelled) dispatch({ kind: "error", message: "Cannot reach the backend on port 8000." });
      }
    })();
    return () => {
      cancelled = true;
      sourceRef.current?.close();
    };
  }, []);

  async function start(provider: "model" | "scripted") {
    dispatch({ kind: "starting" });
    try {
      follow(await startBenchRun(provider, state.trialsChoice));
    } catch (caught) {
      dispatch({ kind: "error", message: caught instanceof Error ? caught.message : "Unable to start the benchmark" });
    }
  }

  const running = state.phase === "running";
  const scripted = state.config?.provider === "scripted";
  const comparison = state.summary?.comparison;
  const modelReady = state.info?.model_configured ?? false;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div className="max-w-2xl">
          <h2 className="text-2xl font-semibold tracking-tight">Benchmark</h2>
          <p className="mt-1 text-sm text-zinc-400">
            A screenshot baseline and the DOM-grounded agent run the same {state.tasks.length || 8} tasks on local
            fixture sites, with the same model, step budget and checker. Every step streams here live over SSE.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-2 text-sm text-zinc-400">
            Trials
            <select
              className="rounded-md border border-zinc-700 bg-zinc-900 px-2 py-2 text-zinc-100"
              value={state.trialsChoice}
              disabled={running}
              onChange={(event) => dispatch({ kind: "trials", value: Number(event.target.value) })}
            >
              {[1, 3, 5].map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
          </label>
          <button
            type="button"
            className="inline-flex h-10 items-center gap-2 rounded-md border border-zinc-700 px-4 text-sm font-medium text-zinc-200 transition hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-40"
            disabled={running}
            onClick={() => start("scripted")}
            title="Replays the reference solutions through both agents. Checks the harness; produces no model numbers."
          >
            <FlaskConical size={16} /> Self-test
          </button>
          <button
            type="button"
            className="inline-flex h-10 items-center gap-2 rounded-md bg-violet-600 px-4 text-sm font-semibold text-white transition hover:bg-violet-500 disabled:cursor-not-allowed disabled:opacity-40"
            disabled={running || !modelReady}
            onClick={() => start("model")}
            title={modelReady ? `Runs ${state.info?.model}` : "No model configured — set OPENROUTER_API_KEY or LLM_BASE_URL in .env"}
          >
            <Play size={16} /> {running ? "Running…" : "Run benchmark"}
          </button>
        </div>
      </div>

      {state.error && (
        <div role="alert" className="rounded-md border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-200">
          {state.error}
        </div>
      )}
      {!modelReady && state.info && (
        <div className="rounded-md border border-zinc-800 bg-zinc-900 px-4 py-3 text-sm text-zinc-400">
          No model endpoint is configured, so only the self-test can run. Add a key to <code>.env</code> to produce real numbers.
        </div>
      )}

      {state.config && (
        <p className="text-sm text-zinc-400">
          {state.source === "saved" ? "Saved run" : running ? "Live run" : "Finished run"}{" "}
          <span className="font-mono text-zinc-300">{state.runId}</span>
          {state.startedAt && ` · ${new Date(state.startedAt).toLocaleString()}`}
          {" · model "}<span className="font-mono text-zinc-300">{state.config.model}</span>
          {state.config.llm_host && ` via ${state.config.llm_host}`}
          {" · "}{state.done}/{state.total} trials
        </p>
      )}
      {scripted && (
        <div className="rounded-md border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm text-amber-100">
          Harness self-test: actions are replayed from reference solutions, not chosen by a model. Completion is 100% by
          construction and token counts are zero — these are not benchmark results.
        </div>
      )}
      {running && state.total > 0 && (
        <div className="h-1.5 overflow-hidden rounded-full bg-zinc-800" aria-label="Benchmark progress">
          <div className="h-full bg-violet-500 transition-all" style={{ width: `${(state.done / state.total) * 100}%` }} />
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {AGENTS.map((agent) => (
          <StatCard key={agent.id} label={`${agent.label} — ${agent.blurb}`} stats={state.summary?.per_agent[agent.id]} />
        ))}
      </div>
      {comparison && !scripted && comparison.tokens_ratio != null && (
        <p className="text-sm text-zinc-300">
          Baseline ÷ DOM-grounded: <b>{fmt(comparison.tokens_ratio, 2)}×</b> tokens,{" "}
          <b>{fmt(comparison.latency_ratio, 2)}×</b> latency
          {comparison.cost_ratio != null && <>, <b>{fmt(comparison.cost_ratio, 2)}×</b> cost</>}
          {running ? " so far." : "."}
        </p>
      )}

      <div className="overflow-x-auto rounded-2xl border border-zinc-800">
        <table className="w-full min-w-[720px] text-left text-sm">
          <thead className="bg-zinc-900 text-xs uppercase tracking-widest text-zinc-500">
            <tr>
              <th className="px-4 py-3 font-semibold">Task</th>
              {AGENTS.map((agent) => <th key={agent.id} className="px-4 py-3 font-semibold">{agent.label}</th>)}
            </tr>
          </thead>
          <tbody>
            {state.tasks.map((task) => (
              <tr key={task.id} className="border-t border-zinc-800 align-top">
                <td className="px-4 py-3">
                  <p className="font-medium text-zinc-100">{task.title}</p>
                  <p className="mt-0.5 text-xs text-zinc-500">
                    <span className="font-mono">{task.id}</span> · {task.site} · {task.language}
                  </p>
                </td>
                {AGENTS.map((agent) => (
                  <td key={agent.id} className="max-w-[320px] px-4 py-3">
                    <CellView cell={state.cells[cellKey(task.id, agent.id)]} />
                  </td>
                ))}
              </tr>
            ))}
            {state.tasks.length === 0 && (
              <tr><td className="px-4 py-6 text-zinc-500" colSpan={3}>{state.phase === "loading" ? "Loading…" : "No tasks loaded."}</td></tr>
            )}
          </tbody>
        </table>
      </div>

      {state.feed.length > 0 && (
        <div className="rounded-2xl border border-zinc-800 bg-zinc-900 p-4">
          <p className="text-xs font-semibold uppercase tracking-widest text-zinc-500">Live steps</p>
          <ul className="mt-3 space-y-1 font-mono text-xs text-zinc-400">
            {state.feed.map((line) => <li key={line.key} className="truncate">{line.text}</li>)}
          </ul>
        </div>
      )}
    </div>
  );
}
