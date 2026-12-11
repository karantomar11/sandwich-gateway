import type {
  ChatCompletionResponse,
  TelemetrySnapshot,
  UploadedDoc,
} from "./types";

export const DEMO_PROMPTS = [
  {
    id: "email",
    label: "Routine Email → LOCAL_ONLY",
    prompt: "Draft a polite follow-up email based on my local doc",
    lane: "LOCAL_ONLY" as const,
  },
  {
    id: "summary",
    label: "PDF Risk Summary → LOCAL_ONLY",
    prompt: "Summarize key risks in the uploaded PDF",
    lane: "LOCAL_ONLY" as const,
  },
  {
    id: "ml_arch",
    label: "PyTorch Pipeline → CLOUD_HEAVY",
    prompt: "Design a PyTorch distributed training pipeline for the specs in my doc",
    lane: "CLOUD_HEAVY" as const,
  },
];

export const INITIAL_MOCK_DOCS: UploadedDoc[] = [
  {
    filename: "helios_merger_and_cluster_brief.pdf",
    chunks_indexed: 11,
    total_local_tokens: 4200,
    status: "indexed_locally",
  },
];

/** `gpuBusy`: the local model is working, so the demo GPU reads high. */
export function generateMockTelemetry(gpuBusy = false): TelemetrySnapshot {
  const cores = Array.from({ length: 16 }, (_, idx) => {
    const base = idx < 4 ? 38 : idx < 8 ? 22 : 11;
    const jitter = Math.round((Math.random() - 0.45) * 18);
    return Math.max(2, Math.min(96, base + jitter));
  });
  const total = Math.round((cores.reduce((a, b) => a + b, 0) / cores.length) * 10) / 10;
  const gpuUtil = gpuBusy
    ? Math.round(64 + Math.random() * 26)
    : Math.round(3 + Math.random() * 7);
  return {
    gpu: {
      name: "AMD Radeon 890M",
      vendor: "amd",
      util_pct: gpuUtil,
      mem_used_gb: gpuBusy ? 5.6 : 2.1,
      mem_total_gb: 16,
      source: "demo",
    },
    cpu_per_core_pct: cores,
    cpu_total_pct: total,
    ram_used_gb: 11.4,
    ram_total_gb: 32.0,
    ram_pct: 35.6,
    isolation_mode: "cgroups_v2_pinned",
    active_endpoints: {
      local_llm: "http://127.0.0.1:8080/v1",
      embed: "http://127.0.0.1:8081/v1",
      kev: "http://127.0.0.1:8082/route",
    },
    process_rss_mb: 148.2,
    process_cpu_pct: 6.4,
  };
}

export function buildMockResponse(
  prompt: string,
  docs: UploadedDoc[]
): ChatCompletionResponse {
  const lower = prompt.toLowerCase();
  const docName = docs[0]?.filename || "helios_merger_and_cluster_brief.pdf";
  const localDocTokens = docs.reduce((sum, d) => sum + d.total_local_tokens, 0) || 4200;

  // Scenario 3: Heavy ML / Code Architecture -> CLOUD_HEAVY
  if (
    lower.includes("pytorch") ||
    lower.includes("pipeline") ||
    lower.includes("architecture") ||
    lower.includes("design") ||
    lower.includes("code")
  ) {
    const localTokens = Math.min(localDocTokens, 1480);
    const cloudTokens = 44;
    return {
      id: `chatcmpl-mock-${Date.now()}`,
      object: "chat.completion",
      created: Math.floor(Date.now() / 1000),
      model: "vpn-of-intelligence",
      choices: [
        {
          index: 0,
          finish_reason: "stop",
          message: {
            role: "assistant",
            content:
              `Based on **${docName}** (8× AMD MI300X nodes, 192 GB HBM3/GPU, 400 GbE RoCEv2), here is your tailored PyTorch distributed training architecture:\n\n` +
              `1. **Parallelism Strategy:** Use **FSDP2 (Hybrid Sharding)** with BF16 compute / FP32 master grads across your 8 MI300X nodes so 70B-class models fit comfortably inside 192 GB HBM3 without activation offloading.\n` +
              `2. **ROCm / RCCL Tuning:** Set \`RCCL_IB_GID_INDEX=3\` and enable \`torch.compile(..., mode="reduce-overhead")\` with FlashAttention-2 ROCm kernels.\n` +
              `3. **Thermal Guardrail (from your brief):** Add step-level power telemetry hooks to throttle micro-batch size automatically if HBM3 temps exceed 82°C during sustained FP8 runs.\n\n` +
              `_Note: Only a 44-token anonymized spec left your laptop; your project name, budget (\$1.2M), and contact details were re-hydrated strictly on-device._`,
          },
        },
      ],
      usage: { prompt_tokens: localTokens, completion_tokens: 165, total_tokens: localTokens + 165 },
      privacy_inspector: {
        mcp_tools_used: ["local_pdf_reader", "gemma_embedding_search"],
        available_mcp_tools_count: 4,
        selected_mcp_tools: ["search_local_docs"],
        skipped_mcp_tools: ["list_local_vault", "get_laptop_hardware", "local_notes_lookup"],
        mcp_context_tokens_saved: 520,
        local_context_chunks_count: 3,
        local_context_preview: `[Local Doc 1: ${docName} (chunk 2, score=0.914)]\nProject Helios Cluster: 8x AMD MI300X nodes (192GB HBM3 each), 400GbE RoCEv2 fabric. Lead: Dr. Elena Rostova (elena@helios-labs.internal). CapEx: $1,200,000. Risk: thermal throttling under sustained FP8 training...`,
        kev_decision: {
          route: "CLOUD_HEAVY",
          has_pii: true,
          pii_entities: ["PERSON_NAME", "EMAIL", "PROJECT_CODENAME", "MONETARY_AMOUNT"],
          reason: "Heavy ML/coding architecture reasoning — scrubbed locally and routed to Cloud Heavy.",
          confidence: 0.94,
        },
        raw_user_prompt: prompt,
        sanitized_payload:
          "Design a PyTorch distributed training pipeline (FSDP vs TP/PP, collective comms, precision, thermal throttling safeguards) for an 8-node accelerator cluster with 192GB high-bandwidth memory per device and 400GbE interconnect.",
        local_tokens_processed: localTokens,
        cloud_tokens_sent: cloudTokens,
        token_reduction_pct: Number((((localTokens - cloudTokens) / localTokens) * 100).toFixed(2)),
        engine_used: "local:gemma-3-4b-it -> bridge:gemini -> local:gemma-3-4b-it",
        cloud_transport_used: "bridge:gemini",
        fallback_triggered: false,
        latency_breakdown_ms: {
          mcp: 19,
          kev_route: 14,
          scrub: 182,
          cloud: 1420,
          rehydrate: 215,
          total: 1850,
        },
      },
    };
  }

  // Scenario 2: Summarize key risks in uploaded PDF -> LOCAL_ONLY
  if (lower.includes("summarize") || lower.includes("risk") || lower.includes("pdf")) {
    const localTokens = Math.min(localDocTokens, 1620);
    return {
      id: `chatcmpl-mock-${Date.now()}`,
      object: "chat.completion",
      created: Math.floor(Date.now() / 1000),
      model: "vpn-of-intelligence",
      choices: [
        {
          index: 0,
          finish_reason: "stop",
          message: {
            role: "assistant",
            content:
              `### Key Risks Extracted Locally from **${docName}**\n\n` +
              `- **Indemnity & Liability Cap:** Uncapped IP indemnity clause in Section 8.2 despite a \$250,000 general liability ceiling.\n` +
              `- **Thermal / Hardware SLA:** 8× MI300X rack density risks throttling under continuous FP8 workloads without liquid-cooling upgrade before Q3.\n` +
              `- **Data Residency Penalty:** €50,000/incident fine if any EU customer PII leaves on-premise hardware.\n\n` +
              `_Processed 100% on your AMD laptop via Gemma 4B + local Gemma Embeddings — 0 bytes sent to the cloud._`,
          },
        },
      ],
      usage: { prompt_tokens: localTokens, completion_tokens: 118, total_tokens: localTokens + 118 },
      privacy_inspector: {
        mcp_tools_used: ["local_pdf_reader", "gemma_embedding_search"],
        available_mcp_tools_count: 4,
        selected_mcp_tools: ["search_local_docs"],
        skipped_mcp_tools: ["list_local_vault", "get_laptop_hardware", "local_notes_lookup"],
        mcp_context_tokens_saved: 520,
        local_context_chunks_count: 3,
        local_context_preview: `[Local Doc 1: ${docName} (chunk 5, score=0.931)]\nSection 8.2 Risk Register: Uncapped IP indemnity; $250,000 liability cap; EU data residency penalty of €50,000 per violation; contact legal@helios-labs.internal...`,
        kev_decision: {
          route: "LOCAL_ONLY",
          has_pii: true,
          pii_entities: ["EMAIL", "MONETARY_AMOUNT", "ORG_NAME"],
          reason: "Local PDF risk summarization — handled 100% on-device with zero cloud egress.",
          confidence: 0.96,
        },
        raw_user_prompt: prompt,
        sanitized_payload: "ZERO EGRESS — PROCESSED 100% ON AMD SILICON",
        local_tokens_processed: localTokens,
        cloud_tokens_sent: 0,
        token_reduction_pct: 100.0,
        engine_used: "local:gemma-3-4b-it",
        cloud_transport_used: "local_only",
        fallback_triggered: false,
        latency_breakdown_ms: {
          mcp: 16,
          kev_route: 11,
          scrub: 0,
          cloud: 0,
          rehydrate: 412,
          total: 439,
        },
      },
    };
  }

  // Scenario 1 (default): Routine email drafting -> LOCAL_ONLY
  const localTokens = 890;
  return {
    id: `chatcmpl-mock-${Date.now()}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model: "vpn-of-intelligence",
    choices: [
      {
        index: 0,
        finish_reason: "stop",
        message: {
          role: "assistant",
          content:
            `**Subject:** Follow-Up: Project Helios Cluster & Contract Review\n\n` +
            `Hi Elena,\n\n` +
            `Thanks for sharing **${docName}**. We reviewed the 8× MI300X deployment timeline and the Section 8.2 liability terms. ` +
            `Could we sync Thursday at 10:00 AM CET to align on the IP indemnity cap and cooling milestones before sign-off?\n\n` +
            `Best regards,\nKaran`,
        },
      },
    ],
    usage: { prompt_tokens: localTokens, completion_tokens: 82, total_tokens: localTokens + 82 },
    privacy_inspector: {
      mcp_tools_used: ["local_pdf_reader", "gemma_embedding_search"],
      available_mcp_tools_count: 4,
      selected_mcp_tools: ["search_local_docs"],
      skipped_mcp_tools: ["list_local_vault", "get_laptop_hardware", "local_notes_lookup"],
      mcp_context_tokens_saved: 520,
      local_context_chunks_count: 2,
      local_context_preview: `[Local Doc 1: ${docName} (chunk 0, score=0.882)]\nPrepared for Dr. Elena Rostova (elena@helios-labs.internal). Sign-off target: Thursday 10:00 AM CET...`,
      kev_decision: {
        route: "LOCAL_ONLY",
        has_pii: true,
        pii_entities: ["PERSON_NAME", "EMAIL", "DATE"],
        reason: "Routine email drafting — routed 100% locally on AMD silicon ($0, zero egress).",
        confidence: 0.95,
      },
      raw_user_prompt: prompt,
      sanitized_payload: "ZERO EGRESS — PROCESSED 100% ON AMD SILICON",
      local_tokens_processed: localTokens,
      cloud_tokens_sent: 0,
      token_reduction_pct: 100.0,
      engine_used: "local:gemma-3-4b-it",
      cloud_transport_used: "local_only",
      fallback_triggered: false,
      latency_breakdown_ms: {
        mcp: 14,
        kev_route: 9,
        scrub: 0,
        cloud: 0,
        rehydrate: 298,
        total: 321,
      },
    },
  };
}
