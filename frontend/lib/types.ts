export type Cell = string | number | boolean | null;

export interface Citation {
  doc_id: string;
  chunk_id: string;
  title: string;
  heading?: string | null;
  status?: string | null;
  /** The start of the passage. */
  snippet?: string;
  /** The whole passage, and the sentences of it that the answer is based on. */
  passage: string;
  quotes: string[];
}

/** What POST /chat sends back (src/agent/schemas.py). Which fields are set depends on the type. */
export interface Answer {
  type: "rag_answer" | "sql_answer" | "combined_answer" | "clarification" | "handoff" | "refusal" | "error";
  request_id?: string;
  route?: string;
  route_confidence?: number;
  metadata?: { timings_ms: Record<string, number>; degraded: boolean };
  answer?: string;
  message?: string;
  code?: string;
  retryable?: boolean;
  citations?: Citation[];
  sql?: string | null;
  columns?: string[];
  rows?: Cell[][];
  truncated?: boolean;
  /** The backend runs with --demo: the answer is a fixed text. */
  canned?: boolean;
}

export interface User {
  name: string;
  role: "customer" | "agent";
}

/** GET /ops (src/service/ops.py) */
export interface OpsRequest {
  id: string;
  ts: string;
  status: string;
  error: string | null;
  route: string;
  confidence: number | null;
  basis: string | null;
  language: string | null;
  chars: number;
  ms: number;
  steps: Record<string, number>;
  degraded: boolean;
  router: string | null;
}

export interface Ops {
  now: { ready: boolean; llm: "closed" | "half_open" | "open" | null; active: number; router?: string; index?: string };
  requests: number;
  from: string | null;
  to: string | null;
  p50_ms: number | null;
  p95_ms: number | null;
  status: Record<string, number>;
  degraded: number;
  routes: { route: string; requests: number; p50_ms: number | null; p95_ms: number | null }[];
  newest: OpsRequest[];
  /** logs/drift.json, written by python -m mlops.drift check */
  drift: {
    checked_at: string;
    n: number;
    n_reference: number;
    limit: number;
    scores: Record<string, number>;
    changed: string[];
    alert: boolean;
    now: Record<string, number>;
    before: Record<string, number>;
  } | null;
}
