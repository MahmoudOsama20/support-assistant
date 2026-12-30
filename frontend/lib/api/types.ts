export type Language = "ar" | "en";
export type Tool = "rag" | "sql" | "rag+sql";
export type ClarifyOption = Tool | "handoff";
export type RefusalReason = "no_evidence" | "out_of_scope" | "unsafe_request" | "policy" | "login_required";
export type ErrorCode =
  | "timeout"
  | "llm_unavailable"
  | "llm_error"
  | "internal_error"
  | "model_error"
  | "invalid_response"
  | "unauthorized"
  | "rate_limited"
  | "busy"
  | "starting";

export interface Citation {
  doc_id: string;
  chunk_id: string;
  title: string;
  heading?: string | null;
  status?: string | null;
  snippet: string;
}

export interface Metadata {
  flags: Record<string, boolean>;
  timings_ms: Record<string, number>;
  degraded: boolean;
}

export interface BaseResponse {
  request_id: string;
  language: Language;
  intent: string | null;
  intent_confidence: number | null;
  route: string;
  route_confidence: number;
  metadata: Metadata;
}

export interface RagAnswer extends BaseResponse {
  type: "rag_answer";
  status: "success";
  tool: "rag";
  answer: string;
  citations: Citation[];
}

export interface SqlAnswer extends BaseResponse {
  type: "sql_answer";
  status: "success";
  tool: "sql";
  answer: string;
  sql: string;
  columns: string[];
  rows: (string | number | boolean | null)[][];
  row_count: number;
  truncated: boolean;
}

/** Router v2: order facts and policy text for one question. */
export interface CombinedAnswer extends Omit<SqlAnswer, "type" | "tool"> {
  type: "combined_answer";
  tool: "rag+sql";
  citations: Citation[];
}

export interface Clarification extends BaseResponse {
  type: "clarification";
  status: "clarify";
  message: string;
  tool?: Tool | null;
  /** Router v2: the actions the question offers. */
  options?: ClarifyOption[];
}

/** Router v2: a person has to do this. */
export interface Handoff extends BaseResponse {
  type: "handoff";
  status: "handoff";
  message: string;
}

export interface Refusal extends BaseResponse {
  type: "refusal";
  status: "refused";
  reason: RefusalReason;
  message: string;
  tool?: Tool | null;
  sql?: string | null;
  row_count?: number | null;
}

export interface ErrorResponse extends BaseResponse {
  type: "error";
  status: "error";
  code: ErrorCode;
  message: string;
  retryable: boolean;
}

export type ChatResponse =
  | RagAnswer
  | SqlAnswer
  | CombinedAnswer
  | Clarification
  | Handoff
  | Refusal
  | ErrorResponse;

export interface ChatRequest {
  query: string;
  /** The same id in every message of a chat: the backend then uses the earlier messages. */
  conversation_id?: string;
}

export interface HealthResponse {
  status: "ok" | "starting" | string;
  model_ready: boolean;
  /** "full" for the real assistant; "demo-stub" when the backend runs the canned-answer demo agent. */
  mode?: "full" | "demo-stub" | string;
}

export interface ApiClientConfig {
  baseUrl?: string;
  timeoutMs?: number;
}
