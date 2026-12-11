import { useState } from "react";
import {
  Activity,
  ChevronDown,
  ChevronRight,
  Cpu,
  EyeOff,
  Gauge,
  Layers,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import type { PrivacyInspectorMetadata, TelemetrySnapshot } from "../types";

interface InspectorPaneProps {
  inspector: PrivacyInspectorMetadata | null;
  telemetry: TelemetrySnapshot | null;
}

export function InspectorPane({ inspector, telemetry }: InspectorPaneProps) {
  const [previewOpen, setPreviewOpen] = useState(false);

  const route = inspector?.kev_decision.route;
  const routeBadge =
    route === "LOCAL_ONLY"
      ? {
          label: "100% LOCAL AMD",
          cls: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
        }
      : route === "CLOUD_FAST"
      ? {
          label: "CLOUD FAST",
          cls: "bg-sky-500/15 text-sky-300 border-sky-500/40",
        }
      : route === "CLOUD_HEAVY"
      ? {
          label: "CLOUD HEAVY",
          cls: "bg-violet-500/15 text-violet-300 border-violet-500/40",
        }
      : {
          label: "AWAITING REQUEST",
          cls: "bg-zinc-800 text-zinc-400 border-zinc-700",
        };

  return (
    <aside className="w-[45%] h-full overflow-y-auto bg-zinc-950 p-3 space-y-2.5 min-w-0">
      {/* Card 1: Decision Model Route */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900 p-3">
        <div className="flex items-center justify-between gap-2 mb-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
            <span>1. Decision Model Route</span>
          </div>
          <span
            className={`inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] font-bold tracking-wide ${routeBadge.cls}`}
          >
            {routeBadge.label}
          </span>
        </div>

        {inspector ? (
          <div className="space-y-2">
            <p className="text-xs text-zinc-200 leading-snug">
              {inspector.kev_decision.reason}
            </p>
            <div className="flex items-center flex-wrap gap-1.5">
              <span className="text-[10px] text-zinc-500 font-mono">
                Confidence: {Math.round(inspector.kev_decision.confidence * 100)}%
              </span>
              <span className="text-zinc-700">•</span>
              <span className="text-[10px] text-zinc-500 font-mono">
                Pipe: {inspector.cloud_transport_used}
              </span>
              {inspector.fallback_triggered && (
                <span className="rounded bg-amber-500/15 border border-amber-500/30 px-1.5 py-0.5 text-[10px] text-amber-300 font-medium">
                  Local Fallback Active
                </span>
              )}
            </div>

            {inspector.kev_decision.pii_entities.length > 0 && (
              <div className="flex items-center flex-wrap gap-1 pt-1">
                <span className="inline-flex items-center gap-1 text-[10px] text-amber-400 font-medium mr-1">
                  <ShieldAlert className="w-3 h-3" />
                  PII Shielded:
                </span>
                {inspector.kev_decision.pii_entities.map((entity) => (
                  <span
                    key={entity}
                    className="rounded border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[10px] text-amber-300"
                  >
                    {entity}
                  </span>
                ))}
              </div>
            )}
          </div>
        ) : (
          <p className="text-xs text-zinc-500">
            Send a prompt to inspect real-time complexity &amp; PII routing decisions.
          </p>
        )}
      </div>

      {/* Card 2: Selective MCP Context Consumption */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900 p-3">
        <div className="flex items-center justify-between gap-2 mb-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
            <Layers className="w-3.5 h-3.5 text-emerald-400" />
            <span>2. Selective MCP Context</span>
          </div>
          {inspector && (
            <span className="text-[10px] font-mono text-emerald-400">
              {inspector.selected_mcp_tools.length} of{" "}
              {inspector.available_mcp_tools_count} tools loaded
            </span>
          )}
        </div>

        {inspector ? (
          <div className="space-y-2">
            <div className="flex flex-wrap gap-1.5">
              {inspector.selected_mcp_tools.length > 0 ? (
                inspector.selected_mcp_tools.map((tool) => (
                  <span
                    key={tool}
                    className="inline-flex items-center rounded-md border border-emerald-500/35 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-medium text-emerald-300"
                  >
                    ✓ {tool}
                  </span>
                ))
              ) : (
                <span className="text-[11px] text-zinc-500 font-mono">
                  No local MCP tools needed
                </span>
              )}

              {inspector.skipped_mcp_tools.map((tool) => (
                <span
                  key={tool}
                  className="inline-flex items-center rounded-md border border-zinc-800 bg-zinc-950 px-2 py-0.5 font-mono text-[10px] text-zinc-500 line-through"
                  title="Skipped — 0 context tokens spent"
                >
                  {tool}
                </span>
              ))}
            </div>

            {inspector.local_context_preview && (
              <div className="pt-1">
                <button
                  type="button"
                  onClick={() => setPreviewOpen((v) => !v)}
                  className="inline-flex items-center gap-1 text-[11px] text-zinc-400 hover:text-zinc-200 transition-colors"
                >
                  {previewOpen ? (
                    <ChevronDown className="w-3.5 h-3.5" />
                  ) : (
                    <ChevronRight className="w-3.5 h-3.5" />
                  )}
                  <span>
                    Retrieved Local Chunks ({inspector.local_context_chunks_count} via Gemma
                    Embeddings)
                  </span>
                </button>
                {previewOpen && (
                  <pre className="mt-1.5 max-h-24 overflow-y-auto rounded-lg border border-zinc-800 bg-zinc-950 p-2 font-mono text-[10px] text-zinc-300 whitespace-pre-wrap break-words">
                    {inspector.local_context_preview}
                  </pre>
                )}
              </div>
            )}
          </div>
        ) : (
          <p className="text-xs text-zinc-500">
            Local Gemma embeddings activate only the 1–2 MCP tools needed per query.
          </p>
        )}
      </div>

      {/* Card 3: Air-Gap Proof (What Left Your Laptop) */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900 p-3">
        <div className="flex items-center justify-between gap-2 mb-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
            <EyeOff className="w-3.5 h-3.5 text-violet-400" />
            <span>3. Air-Gap Proof (What Left Laptop)</span>
          </div>
          {inspector && (
            <span className="font-mono text-[10px] text-zinc-400">
              {inspector.cloud_tokens_sent} cloud tokens
            </span>
          )}
        </div>

        {inspector ? (
          <div className="space-y-2">
            <div>
              <div className="text-[10px] font-medium text-zinc-500 mb-1">
                RAW LOCAL PROMPT + PRIVATE CONTEXT (NEVER LEAVES DEVICE)
              </div>
              <div className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 font-mono text-[11px] text-zinc-300 max-h-16 overflow-y-auto break-words">
                {inspector.raw_user_prompt}
              </div>
            </div>

            <div>
              <div className="text-[10px] font-medium text-zinc-500 mb-1">
                ANONYMIZED PAYLOAD SENT TO CLOUD
              </div>
              <div
                className={`rounded-lg border px-2.5 py-1.5 font-mono text-[11px] max-h-20 overflow-y-auto break-words ${
                  inspector.kev_decision.route === "LOCAL_ONLY"
                    ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-300 font-semibold"
                    : "border-violet-500/35 bg-violet-500/10 text-violet-200"
                }`}
              >
                {inspector.kev_decision.route === "LOCAL_ONLY"
                  ? "ZERO EGRESS — PROCESSED 100% ON AMD SILICON"
                  : inspector.sanitized_payload}
              </div>
            </div>
          </div>
        ) : (
          <p className="text-xs text-zinc-500">
            Compare raw private input against the scrubbed payload transmitted over the wire.
          </p>
        )}
      </div>

      {/* Card 4: Token Savings & Latency */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900 p-3">
        <div className="flex items-center justify-between gap-2 mb-1.5">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
            <Gauge className="w-3.5 h-3.5 text-emerald-400" />
            <span>4. Token Savings &amp; Latency</span>
          </div>
          {inspector && (
            <span className="text-base font-bold font-mono text-emerald-400">
              {inspector.token_reduction_pct.toFixed(1)}% Saved
            </span>
          )}
        </div>

        {inspector ? (
          <div className="space-y-2">
            {/* Tailwind Progress Bar */}
            <div className="h-2 w-full rounded-full bg-zinc-950 border border-zinc-800 overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-emerald-500 to-teal-400 transition-all duration-500"
                style={{
                  width: `${Math.max(4, Math.min(100, inspector.token_reduction_pct))}%`,
                }}
              />
            </div>

            <div className="flex items-center justify-between text-[11px] font-mono text-zinc-400">
              <span>
                Local Processed:{" "}
                <strong className="text-zinc-200">
                  {inspector.local_tokens_processed.toLocaleString()}
                </strong>
              </span>
              <span>
                Cloud Sent:{" "}
                <strong className="text-emerald-300">
                  {inspector.cloud_tokens_sent.toLocaleString()}
                </strong>
              </span>
            </div>

            {/* Stage Latency Strip */}
            <div className="grid grid-cols-5 gap-1 pt-1">
              {[
                { label: "MCP", val: inspector.latency_breakdown_ms.mcp },
                { label: "Route", val: inspector.latency_breakdown_ms.kev_route },
                { label: "Scrub", val: inspector.latency_breakdown_ms.scrub },
                { label: "Cloud", val: inspector.latency_breakdown_ms.cloud },
                { label: "Re-hyd", val: inspector.latency_breakdown_ms.rehydrate },
              ].map((stage) => (
                <div
                  key={stage.label}
                  className="rounded-md border border-zinc-800 bg-zinc-950 px-1.5 py-1 text-center"
                >
                  <div className="text-[9px] uppercase text-zinc-500">{stage.label}</div>
                  <div className="font-mono text-[11px] text-zinc-200">{stage.val}ms</div>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <p className="text-xs text-zinc-500">
            Live local-vs-cloud token reduction and per-stage millisecond breakdown.
          </p>
        )}
      </div>

      {/* Card 5: AMD Linux Telemetry */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900 p-3">
        <div className="flex items-center justify-between gap-2 mb-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
            <Activity className="w-3.5 h-3.5 text-emerald-400" />
            <span>5. AMD Linux Telemetry</span>
          </div>
          {telemetry && (
            <span className="inline-flex items-center gap-1 font-mono text-[10px] text-zinc-400">
              <Cpu className="w-3 h-3 text-emerald-400" />
              {telemetry.isolation_mode}
            </span>
          )}
        </div>

        {telemetry ? (
          <div className="space-y-2.5">
            {/* Per-Core CPU Bars (Pure Tailwind Divs) */}
            <div>
              <div className="flex items-center justify-between text-[11px] mb-1">
                <span className="text-zinc-400">
                  CPU ({telemetry.cpu_per_core_pct.length} cores)
                </span>
                <span className="font-mono text-zinc-200 font-medium">
                  {telemetry.cpu_total_pct.toFixed(1)}%
                </span>
              </div>
              <div className="h-12 flex items-end gap-1 rounded-lg border border-zinc-800 bg-zinc-950 px-2 py-1.5">
                {telemetry.cpu_per_core_pct.map((pct, idx) => (
                  <div
                    key={idx}
                    className="flex-1 h-full flex items-end"
                    title={`Core ${idx}: ${pct}%`}
                  >
                    <div
                      className={`w-full rounded-t-sm transition-all duration-300 ${
                        pct > 75
                          ? "bg-amber-400"
                          : pct > 40
                          ? "bg-emerald-400"
                          : "bg-emerald-500/60"
                      }`}
                      style={{ height: `${Math.max(8, Math.min(100, pct))}%` }}
                    />
                  </div>
                ))}
              </div>
            </div>

            {/* RAM Usage Bar */}
            <div>
              <div className="flex items-center justify-between text-[11px] mb-1">
                <span className="text-zinc-400">System RAM</span>
                <span className="font-mono text-zinc-200">
                  {telemetry.ram_used_gb.toFixed(1)} / {telemetry.ram_total_gb.toFixed(1)} GB (
                  {telemetry.ram_pct.toFixed(0)}%)
                </span>
              </div>
              <div className="h-2 w-full rounded-full bg-zinc-950 border border-zinc-800 overflow-hidden">
                <div
                  className="h-full bg-sky-400 transition-all duration-300"
                  style={{ width: `${Math.max(4, Math.min(100, telemetry.ram_pct))}%` }}
                />
              </div>
            </div>
          </div>
        ) : (
          <p className="text-xs text-zinc-500">Polling /telemetry every 2 seconds...</p>
        )}
      </div>
    </aside>
  );
}
