export type RouteLane = "LOCAL_ONLY" | "CLOUD_FAST" | "CLOUD_HEAVY";

export interface KevDecision {
  route: RouteLane;
  has_pii: boolean;
  pii_entities: string[];
  reason: string;
  confidence: number;
}

export interface LatencyBreakdownMs {
  mcp: number;
  kev_route: number;
  scrub: number;
  cloud: number;
  rehydrate: number;
  total: number;
}

export interface PrivacyInspectorMetadata {
  mcp_tools_used: string[];
  available_mcp_tools_count: number;
  selected_mcp_tools: string[];
  skipped_mcp_tools: string[];
  mcp_context_tokens_saved: number;
  local_context_chunks_count: number;
  local_context_preview: string;
  kev_decision: KevDecision;
  raw_user_prompt: string;
  sanitized_payload: string;
  local_tokens_processed: number;
  cloud_tokens_sent: number;
  token_reduction_pct: number;
  engine_used: string;
  cloud_transport_used: string;
  fallback_triggered: boolean;
  cloud_timeout_error?: string | null;
  bridge_diagnostic?: string | null;
  peak_rss_mb?: number | null;
  memory_pressure?: number | null;
  subtask_split?: string | null;
  latency_breakdown_ms: LatencyBreakdownMs;
}

export interface ChatCompletionResponse {
  id: string;
  object: string;
  created: number;
  model: string;
  choices: Array<{
    index: number;
    message: {
      role: string;
      content: string;
    };
    finish_reason: string;
  }>;
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
  privacy_inspector: PrivacyInspectorMetadata;
}

export interface UploadedDoc {
  filename: string;
  chunks_indexed: number;
  total_local_tokens: number;
  status: string;
}

export interface HealthStatus {
  status: string;
  service: string;
  indexed_documents: number;
  indexed_chunks: number;
  cloud_transport: string;
  bridge_target: string;
  bridge_pending_jobs: number;
}

export interface TelemetrySnapshot {
  cpu_per_core_pct: number[];
  cpu_total_pct: number;
  ram_used_gb: number;
  ram_total_gb: number;
  ram_pct: number;
  isolation_mode: string;
  active_endpoints: {
    local_llm: string;
    embed: string;
    kev: string;
  };
  process_rss_mb?: number | null;
  process_cpu_pct?: number | null;
  /** Laptop GPU reading; null when the gateway can't read this machine's GPU. */
  gpu?: GpuSnapshot | null;
}

export interface GpuSnapshot {
  name: string;
  vendor: "amd" | "nvidia" | "apple" | "other";
  util_pct: number | null;
  mem_used_gb: number | null;
  mem_total_gb: number | null;
  source: string;
}

export interface ChatThreadItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
  inspector?: PrivacyInspectorMetadata;
}
