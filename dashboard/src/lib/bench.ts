import { apiUrl } from "./api";

export type AgentId = "baseline" | "optimized";

export type BenchTaskInfo = {
  id: string;
  site: string;
  language: string;
  title: string;
  goal: string;
};

export type TrialRow = {
  task_id: string;
  agent: AgentId;
  trial: number;
  success: boolean;
  final_step: string;
  failure_reason: string;
  steps: number;
  latency_s: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  cost_usd: number | null;
  answer: string;
};

export type AgentStats = {
  trials: number;
  successes: number;
  completion_rate: number;
  latency_s_mean: number | null;
  latency_s_median: number | null;
  steps_mean: number | null;
  input_tokens_mean: number | null;
  output_tokens_mean: number | null;
  total_tokens_mean: number | null;
  cost_usd_mean: number | null;
};

export type Summary = {
  per_agent: Partial<Record<AgentId, AgentStats>>;
  comparison: {
    tokens_ratio?: number | null;
    latency_ratio?: number | null;
    cost_ratio?: number | null;
    completion_rate_delta?: number;
  };
};

export type RunConfig = {
  provider: "model" | "scripted";
  model: string;
  llm_host: string;
  trials: number;
  arms: AgentId[];
  suite: string;
};

export type StepRecord = {
  step: number;
  action: Record<string, unknown>;
  input_tokens: number;
  output_tokens: number;
  latency_ms: number;
  ok: boolean;
};

export type BenchEvent =
  | { type: "run_started"; run_id: string; config: RunConfig; tasks: BenchTaskInfo[]; total_trials: number }
  | { type: "trial_started"; run_id: string; task_id: string; agent: AgentId; trial: number; index: number; total_trials: number }
  | { type: "step"; run_id: string; task_id: string; agent: AgentId; trial: number; step: StepRecord }
  | { type: "trial_finished"; run_id: string; index: number; total_trials: number; trial: TrialRow; summary: Summary }
  | { type: "run_finished"; run_id: string; status: string; error?: string; summary?: Summary };

export type ResultsDocument = {
  run_id: string;
  status: string;
  started_at: string;
  config: RunConfig;
  tasks: BenchTaskInfo[];
  trials: TrialRow[];
  summary: Summary;
};

export type BenchInfo = {
  tasks: BenchTaskInfo[];
  model_configured: boolean;
  model: string;
};

async function getJson<T>(path: string): Promise<T | null> {
  const response = await fetch(apiUrl(path));
  if (response.status === 404) return null;
  if (!response.ok) throw new Error(`${path} returned ${response.status}`);
  return (await response.json()) as T;
}

export const fetchBenchInfo = () => getJson<BenchInfo>("/bench/tasks");
export const fetchLatestResults = () => getJson<ResultsDocument>("/bench/results/latest");
export const fetchActiveRun = () => getJson<{ run_id: string | null }>("/bench/runs/active");

export async function startBenchRun(provider: "model" | "scripted", trials: number): Promise<string> {
  const response = await fetch(apiUrl("/bench/runs"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ provider, trials }),
  });
  const payload = (await response.json().catch(() => ({}))) as { run_id?: string; detail?: string };
  if (!response.ok || !payload.run_id) {
    throw new Error(payload.detail || `Backend returned ${response.status}`);
  }
  return payload.run_id;
}

const EVENT_TYPES: BenchEvent["type"][] = [
  "run_started", "trial_started", "step", "trial_finished", "run_finished",
];

/** Follow a benchmark run over Server-Sent Events (replays from the start). */
export function connectBenchStream(
  runId: string,
  onEvent: (event: BenchEvent) => void,
  onDisconnect: () => void,
): EventSource {
  const source = new EventSource(apiUrl(`/bench/runs/${runId}/stream`));
  let finished = false;
  for (const type of EVENT_TYPES) {
    source.addEventListener(type, (raw) => {
      const event = JSON.parse((raw as MessageEvent<string>).data) as BenchEvent;
      if (event.type === "run_finished") {
        finished = true;
        source.close();
      }
      onEvent(event);
    });
  }
  source.onerror = () => {
    if (!finished) {
      source.close();
      onDisconnect();
    }
  };
  return source;
}
