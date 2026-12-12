import { useRef, useState } from "react";
import type { ReactNode } from "react";
import {
  ChevronDown,
  Cloud,
  Cpu,
  FileSearch,
  FolderOpen,
  Laptop,
  Lock,
  NotebookPen,
  ShieldCheck,
  Timer,
} from "lucide-react";
import type { PrivacyInspectorMetadata, TelemetrySnapshot } from "../types";
import { LaneChip, LANES, TOOL_LABELS, formatMs } from "../lib/brand";
import { UsageView, type UsageViewProps } from "./UsageView";

export type InspectorView = "answer" | "usage";

interface InspectorPaneProps {
  inspector: PrivacyInspectorMetadata | null;
  telemetry: TelemetrySnapshot | null;
  view: InspectorView;
  onViewChange: (view: InspectorView) => void;
  usage: UsageViewProps;
}

const TOOL_ICONS: Record<string, ReactNode> = {
  search_local_docs: <FileSearch className="w-4 h-4" />,
  list_local_vault: <FolderOpen className="w-4 h-4" />,
  get_laptop_hardware: <Cpu className="w-4 h-4" />,
  local_notes_lookup: <NotebookPen className="w-4 h-4" />,
};

/* ------------------------------------------------------------------ */
/* The sandwich: the signature card                                    */
/* ------------------------------------------------------------------ */

function Connector() {
  return <div className="mx-auto h-3 w-px bg-line" />;
}

function Slab({
  tone,
  eyebrow,
  title,
  meta,
  delay,
  inset = false,
}: {
  tone: "bread" | "filling" | "skipped" | "idle";
  eyebrow: string;
  title: string;
  meta?: string;
  delay: number;
  inset?: boolean;
}) {
  const toneCls = {
    bread: "bg-forest text-white",
    filling: "bg-lime text-forest-deep",
    skipped: "border border-dashed border-ink-faint/50 text-ink-soft bg-transparent",
    idle: "bg-mist text-ink-soft",
  }[tone];
  const eyebrowCls = {
    bread: "text-lime-soft/80",
    filling: "text-forest-deep/65",
    skipped: "text-ink-faint",
    idle: "text-ink-faint",
  }[tone];

  return (
    <div
      className={`rounded-[16px] px-4 py-3 flex items-center justify-between gap-3 animate-rise ${toneCls} ${
        inset ? "mx-6" : ""
      }`}
      style={{ animationDelay: `${delay}ms` }}
    >
      <div className="min-w-0">
        <div className={`text-[11.5px] font-medium ${eyebrowCls}`}>{eyebrow}</div>
        <div className="mt-0.5 text-[15px] font-semibold leading-tight truncate">{title}</div>
      </div>
      {meta && <div className="shrink-0 text-[12px] opacity-80">{meta}</div>}
    </div>
  );
}

function StatTile({
  tone,
  icon,
  label,
  value,
}: {
  tone: "local" | "cloud" | "neutral";
  icon: ReactNode;
  label: string;
  value: string;
}) {
  const cls = {
    local: "bg-forest text-white",
    cloud: "bg-lime text-forest-deep",
    neutral: "bg-mist text-ink",
  }[tone];
  const sub = { local: "text-white/70", cloud: "text-forest-deep/70", neutral: "text-ink-soft" }[tone];
  return (
    <div className={`rounded-[16px] px-3 py-3.5 text-center ${cls}`}>
      <div className="flex justify-center">{icon}</div>
      <div className={`mt-1.5 text-[11.5px] ${sub}`}>{label}</div>
      <div className="mt-0.5 text-[17px] font-semibold leading-tight">{value}</div>
    </div>
  );
}

function SandwichCard({ inspector }: { inspector: PrivacyInspectorMetadata | null }) {
  if (!inspector) {
    return (
      <div className="card p-6 animate-rise" style={{ animationDelay: "140ms" }}>
        <span className="label">The sandwich</span>
        <div className="mt-4 font-display text-[60px] font-semibold leading-none tracking-[-0.04em] text-ink-faint/60">
          —%
        </div>
        <p className="mt-2 text-[13px] text-ink-soft">
          Send a message to see how it gets split between this laptop and the cloud.
        </p>
        <div className="mt-5">
          <Slab tone="idle" eyebrow="Top bread · on device" title="Route, filter, compress" delay={0} />
          <Connector />
          <Slab tone="idle" eyebrow="Filling · cloud" title="Only the hard part" delay={60} inset />
          <Connector />
          <Slab tone="idle" eyebrow="Bottom bread · on device" title="Your details put back" delay={120} />
        </div>
      </div>
    );
  }

  const lat = inspector.latency_breakdown_ms;
  const lane = LANES[inspector.kev_decision.route];
  const cloudShare = Math.max(0, Math.min(100, 100 - inspector.token_reduction_pct));
  const animKey = `${inspector.raw_user_prompt}-${lat.total}`;

  return (
    <div key={animKey} className="card p-6 animate-rise">
      <div className="flex items-center justify-between gap-2">
        <span className="label">The sandwich</span>
        <LaneChip route={inspector.kev_decision.route} />
      </div>

      {/* Hero number */}
      <div className="mt-4 flex items-end gap-3">
        <div className="font-display text-[64px] font-semibold leading-[0.82] tracking-[-0.045em] text-ink">
          {Math.round(inspector.token_reduction_pct)}
          <span className="text-forest">%</span>
        </div>
        <div className="pb-1 text-[13px] leading-snug text-ink-soft">
          {lane.isCloud ? (
            <>
              fewer tokens
              <br />
              sent to the cloud
            </>
          ) : (
            <>
              stayed on
              <br />
              this laptop
            </>
          )}
        </div>
      </div>

      {/* Token split bar: forest = processed locally, lime = sent to the cloud */}
      <div className="mt-4 h-2.5 w-full rounded-full bg-forest overflow-hidden flex justify-end">
        {cloudShare > 0 && (
          <div
            className="h-full bg-lime origin-right animate-grow"
            style={{ width: `${Math.max(2.5, cloudShare)}%` }}
          />
        )}
      </div>

      <div className="mt-4 grid grid-cols-3 gap-2">
        <StatTile
          tone="local"
          icon={<Laptop className="h-5 w-5 text-lime" strokeWidth={2.25} />}
          label="Read on this laptop"
          value={inspector.local_tokens_processed.toLocaleString("en-US")}
        />
        <StatTile
          tone="cloud"
          icon={<Cloud className="h-5 w-5 text-forest" strokeWidth={2.25} />}
          label="Sent to the cloud"
          value={inspector.cloud_tokens_sent.toLocaleString("en-US")}
        />
        <StatTile
          tone="neutral"
          icon={<Timer className="h-5 w-5 text-ink-soft" strokeWidth={2.25} />}
          label="Total time"
          value={formatMs(lat.total)}
        />
      </div>

      {/* The three layers */}
      <div className="mt-5">
        <Slab
          tone="bread"
          eyebrow="Top bread · on device"
          title={lane.isCloud ? "Route → filter → compress" : "Route → filter"}
          meta={
            lane.isCloud
              ? `${lat.kev_route} · ${lat.mcp} · ${lat.scrub} ms`
              : `${lat.kev_route} · ${lat.mcp} ms`
          }
          delay={80}
        />
        <Connector />
        {lane.isCloud ? (
          <Slab
            tone="filling"
            eyebrow={`Filling · ${inspector.cloud_transport_used.replace(/_/g, " ")}`}
            title={`${inspector.cloud_tokens_sent} tokens of reasoning`}
            meta={formatMs(lat.cloud)}
            delay={160}
            inset
          />
        ) : (
          <Slab tone="skipped" eyebrow="Filling · skipped" title="No cloud needed" meta="0 tokens" delay={160} inset />
        )}
        <Connector />
        <Slab
          tone="bread"
          eyebrow="Bottom bread · on device"
          title={lane.isCloud ? "Your real details put back" : "Answered by the local model"}
          meta={formatMs(lat.rehydrate)}
          delay={240}
        />
      </div>

      <div className="mt-4 flex items-center flex-wrap gap-1.5 text-[11px] font-mono">
        {inspector.subtask_split && (
          <span className="rounded-full bg-forest text-lime px-2.5 py-0.5 font-semibold">
            DAG {inspector.subtask_split}
          </span>
        )}
        {inspector.peak_rss_mb != null && (
          <span className="rounded-full border border-line bg-mist px-2.5 py-0.5 text-ink">
            Peak RSS {Math.round(inspector.peak_rss_mb)} MB
          </span>
        )}
        {inspector.memory_pressure != null && (
          <span
            className={`rounded-full border px-2.5 py-0.5 ${
              inspector.memory_pressure >= 4
                ? "border-rose-400/50 bg-rose-500/15 text-rose-700"
                : inspector.memory_pressure >= 2
                ? "border-amber-400/50 bg-amber-500/15 text-amber-700"
                : "border-line bg-mist text-ink-soft"
            }`}
          >
            Pressure:{" "}
            {inspector.memory_pressure >= 4
              ? "Critical (4)"
              : inspector.memory_pressure >= 2
              ? "Warn (2)"
              : "Normal (1)"}
          </span>
        )}
      </div>

      <div className="mt-2.5 text-[11px] text-ink-faint font-mono truncate" title={inspector.engine_used}>
        {inspector.engine_used}
      </div>
      {inspector.fallback_triggered && (
        <div className="mt-3 rounded-[12px] bg-lime-pale px-3 py-2 text-[12px] text-forest-deep">
          {inspector.cloud_timeout_error
            ? `Cloud timeout (${inspector.bridge_diagnostic || "cloud_timeout"}) — refused silent local fallback.`
            : "The cloud didn't answer in time, so the local model finished the job."}
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Flow: the path this question took                                   */
/* ------------------------------------------------------------------ */

type NodeTone = "route" | "path" | "local" | "cloud" | "off";

const NODE_STYLE: Record<NodeTone, { fill: string; stroke: string; text: string; dash?: string; weight: number }> = {
  route: { fill: "#D3FF5B", stroke: "#D3FF5B", text: "#17351A", weight: 700 },
  path: { fill: "#FFFFFF", stroke: "#CFCBC3", text: "#1C211D", weight: 500 },
  local: { fill: "#244F28", stroke: "#244F28", text: "#FFFFFF", weight: 600 },
  cloud: { fill: "#E3FAA5", stroke: "#B6E43C", text: "#17351A", weight: 600 },
  off: { fill: "transparent", stroke: "#D8D4CC", text: "#B4B7B1", dash: "4 3", weight: 500 },
};

function FlowNode({
  x,
  y,
  w,
  h = 36,
  label,
  tone,
}: {
  x: number;
  y: number;
  w: number;
  h?: number;
  label: string;
  tone: NodeTone;
}) {
  const s = NODE_STYLE[tone];
  return (
    <g>
      <rect
        x={x + 0.5}
        y={y + 0.5}
        width={w - 1}
        height={h - 1}
        rx={10}
        fill={s.fill}
        stroke={s.stroke}
        strokeDasharray={s.dash}
      />
      <text
        x={x + w / 2}
        y={y + h / 2}
        dy="0.34em"
        textAnchor="middle"
        fontSize={12.5}
        fontWeight={s.weight}
        fill={s.text}
        style={tone === "route" ? { textTransform: "uppercase", letterSpacing: "0.02em" } : undefined}
      >
        {label}
      </text>
    </g>
  );
}

function FlowCard({ inspector }: { inspector: PrivacyInspectorMetadata | null }) {
  const decision = inspector?.kev_decision;
  const isCloud = decision ? LANES[decision.route].isCloud : null;
  const confidence = decision ? Math.round(decision.confidence * 100) : 0;

  // null = nothing asked yet: draw every step as available
  const localTone: NodeTone = isCloud === null ? "path" : isCloud ? "off" : "local";
  const cloudPath: NodeTone = isCloud === null ? "path" : isCloud ? "path" : "off";
  const cloudNode: NodeTone = isCloud === null ? "path" : isCloud ? "cloud" : "off";
  const on = "#1C211D";
  const off = "#D8D4CC";
  const cloudLine = isCloud === false ? off : on;
  const localLine = isCloud === true ? off : on;
  const cloudArrow = `url(#arrow-${isCloud === false ? "off" : "on"})`;
  const localArrow = `url(#arrow-${isCloud === true ? "off" : "on"})`;

  return (
    <div className="card p-6 animate-rise" style={{ animationDelay: "200ms" }}>
      <div className="flex items-center justify-between gap-2">
        <span className="label">The path it took</span>
        {decision && <span className="text-[12px] text-ink-soft">{confidence}% sure</span>}
      </div>

      <svg
        viewBox="0 0 540 236"
        className="mt-4 w-full h-auto"
        role="img"
        aria-label={
          decision
            ? `The question was routed ${LANES[decision.route].label.toLowerCase()}.`
            : "How a question moves through the gateway."
        }
      >
        <defs>
          {(
            [
              ["arrow-on", on],
              ["arrow-off", off],
            ] as const
          ).map(([id, color]) => (
            <marker
              key={id}
              id={id}
              viewBox="0 0 8 8"
              refX="7"
              refY="4"
              markerWidth="7"
              markerHeight="7"
              orient="auto-start-reverse"
            >
              <path d="M0,0.5 L7.5,4 L0,7.5" fill="none" stroke={color} strokeWidth="1.3" />
            </marker>
          ))}
        </defs>

        <g fill="none" strokeWidth={1.2}>
          {/* question -> route */}
          <path d="M160,28 H203" stroke={on} markerEnd="url(#arrow-on)" />
          {/* route -> the two lanes */}
          <path d="M280,46 V88" stroke={cloudLine} markerEnd={cloudArrow} />
          <path d="M280,66 H80 V88" stroke={localLine} markerEnd={localArrow} />
          {/* cloud lane: keep -> remove -> cloud -> put back -> answer */}
          <path d="M355,108 H383" stroke={cloudLine} markerEnd={cloudArrow} />
          <path d="M462,126 V144" stroke={cloudLine} markerEnd={cloudArrow} />
          <path d="M385,164 H357" stroke={cloudLine} markerEnd={cloudArrow} />
          <path d="M280,182 V198" stroke={cloudLine} markerEnd={cloudArrow} />
          {/* local lane -> answer */}
          <path d="M80,126 V217 H203" stroke={localLine} markerEnd={localArrow} />
        </g>

        <FlowNode x={0} y={10} w={160} label="Your question" tone="path" />
        <FlowNode
          x={205}
          y={10}
          w={150}
          label={decision ? LANES[decision.route].label : "Route"}
          tone="route"
        />
        <text x={370} y={28} dy="0.34em" fontSize={12} fill="#5A5F5A">
          {decision
            ? isCloud
              ? "needs a cloud model"
              : "this laptop can answer"
            : "a small local model decides"}
        </text>

        <FlowNode x={0} y={90} w={160} label="Answer on this laptop" tone={localTone} />
        <FlowNode x={205} y={90} w={150} label="Keep relevant parts" tone={cloudPath} />
        <FlowNode x={385} y={90} w={155} label="Remove private details" tone={cloudPath} />
        <FlowNode x={385} y={146} w={155} label="Cloud model" tone={cloudNode} />
        <FlowNode x={205} y={146} w={150} label="Put details back" tone={cloudPath} />
        <FlowNode x={205} y={200} w={150} h={34} label="Answer" tone="path" />
      </svg>

      {decision ? (
        <div className="mt-4">
          <p className="text-[13.5px] leading-relaxed text-ink-soft">{decision.reason}</p>
          <div className="mt-3 h-1.5 w-full rounded-full bg-mist overflow-hidden">
            <div
              className="h-full rounded-full bg-forest origin-left animate-grow"
              style={{ width: `${confidence}%` }}
            />
          </div>
          {decision.pii_entities.length > 0 && (
            <div className="mt-4">
              <div className="flex items-center gap-1.5 text-[12.5px] font-medium text-ink">
                <ShieldCheck className="w-4 h-4 text-forest" />
                Private details kept on this laptop
              </div>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {decision.pii_entities.map((entity) => (
                  <span
                    key={entity}
                    className="inline-flex items-center gap-1 rounded-md bg-mist px-2 py-1 text-[11.5px] text-ink"
                  >
                    <Lock className="w-3 h-3 text-forest" />
                    {entity.replace(/_/g, " ").toLowerCase()}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      ) : (
        <p className="mt-4 text-[13.5px] leading-relaxed text-ink-soft">
          A small local model reads every request first and decides: can this laptop answer it, or
          does it need a cloud model?
        </p>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Step cards                                                          */
/* ------------------------------------------------------------------ */

function FilterCard({ inspector }: { inspector: PrivacyInspectorMetadata | null }) {
  const [open, setOpen] = useState(false);
  const selected = inspector?.selected_mcp_tools ?? [];
  const skipped = inspector?.skipped_mcp_tools ?? [];
  const tools = inspector ? [...selected, ...skipped] : Object.keys(TOOL_LABELS);

  return (
    <div className="card p-6 animate-rise" style={{ animationDelay: "260ms" }}>
      <div className="flex items-center justify-between gap-2">
        <span className="label">Keep what's relevant</span>
        {inspector && (
          <span className="text-[12px] text-ink-soft">
            {selected.length} of {inspector.available_mcp_tools_count} tools
          </span>
        )}
      </div>
      <p className="mt-1.5 text-[13px] leading-relaxed text-ink-soft">
        {inspector
          ? `Only the tools this question needs were loaded. ${inspector.mcp_context_tokens_saved.toLocaleString("en-US")} tokens of tool context skipped.`
          : "Local embeddings pick the 1–2 tools a question needs and skip the rest."}
      </p>

      <div className="mt-4 space-y-2">
        {tools.map((tool) => {
          const used = selected.includes(tool);
          return (
            <div
              key={tool}
              className={`flex items-center gap-3 rounded-[14px] px-3 py-2.5 transition-colors ${
                used ? "border border-line bg-paper shadow-soft" : "border border-dashed border-line"
              } ${inspector && !used ? "opacity-55" : ""}`}
            >
              <span
                className={`h-8 w-8 shrink-0 rounded-[10px] flex items-center justify-center ${
                  used ? "bg-forest text-lime" : "bg-mist text-ink-soft"
                }`}
              >
                {TOOL_ICONS[tool] ?? <FileSearch className="w-4 h-4" />}
              </span>
              <div className="min-w-0 flex-1">
                <div className="text-[13.5px] font-medium text-ink truncate">{TOOL_LABELS[tool] ?? tool}</div>
                <div className="font-mono text-[10.5px] text-ink-faint truncate">{tool}</div>
              </div>
              {inspector && (
                <span className={`badge ${used ? "bg-forest/10 font-semibold text-forest" : "text-ink-faint"}`}>
                  {used ? "Used" : "Skipped"}
                </span>
              )}
            </div>
          );
        })}
      </div>

      {inspector?.local_context_preview && (
        <div className="mt-3">
          <button
            type="button"
            onClick={() => setOpen((v) => !v)}
            aria-expanded={open}
            className="inline-flex items-center gap-1.5 text-[12.5px] font-medium text-ink-soft hover:text-ink transition-colors"
          >
            <ChevronDown className={`w-4 h-4 transition-transform ${open ? "rotate-0" : "-rotate-90"}`} />
            {inspector.local_context_chunks_count} matching passages found locally
          </button>
          {open && (
            <pre className="mt-2 max-h-32 overflow-y-auto rounded-[12px] bg-mist p-3 font-mono text-[11px] leading-relaxed text-ink-soft whitespace-pre-wrap break-words">
              {inspector.local_context_preview}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}

function EgressCard({ inspector }: { inspector: PrivacyInspectorMetadata | null }) {
  const isCloud = inspector ? LANES[inspector.kev_decision.route].isCloud : false;

  return (
    <div className="card p-6 animate-rise" style={{ animationDelay: "320ms" }}>
      <div className="flex items-center justify-between gap-2">
        <span className="label">What left the laptop</span>
        {inspector && <span className="text-[12px] text-ink-soft">{inspector.cloud_tokens_sent} tokens out</span>}
      </div>

      {inspector ? (
        <div className="mt-4 space-y-3">
          <div>
            <div className="flex items-center gap-1.5 text-[12.5px] font-medium text-ink-soft">
              <Laptop className="w-3.5 h-3.5 text-forest" />
              You asked (stays here)
            </div>
            <div className="mt-1.5 max-h-20 overflow-y-auto rounded-[12px] bg-mist px-3.5 py-2.5 font-mono text-[12px] leading-relaxed text-ink break-words">
              {inspector.raw_user_prompt}
            </div>
          </div>

          <div>
            <div className="flex items-center gap-1.5 text-[12.5px] font-medium text-ink-soft">
              <Cloud className="w-3.5 h-3.5 text-forest" />
              The cloud saw
            </div>
            {isCloud ? (
              <div className="mt-1.5 max-h-28 overflow-y-auto rounded-[12px] bg-lime-soft px-3.5 py-2.5 font-mono text-[12px] leading-relaxed text-forest-deep break-words">
                {inspector.sanitized_payload}
              </div>
            ) : (
              <div className="mt-1.5 rounded-[12px] border border-dashed border-ink-faint/50 px-3.5 py-2.5 text-[14px] font-semibold text-ink-soft">
                Nothing. Answered on this laptop.
              </div>
            )}
          </div>
        </div>
      ) : (
        <p className="mt-1.5 text-[13px] leading-relaxed text-ink-soft">
          Compare what you typed with the short, anonymized version that actually goes over the wire.
        </p>
      )}
    </div>
  );
}

function MachineCard({ telemetry }: { telemetry: TelemetrySnapshot | null }) {
  return (
    <div className="card p-6 animate-rise" style={{ animationDelay: "380ms" }}>
      <div className="flex items-center justify-between gap-2">
        <span className="label">This laptop</span>
        {telemetry && <span className="font-mono text-[11px] text-ink-faint">{telemetry.isolation_mode}</span>}
      </div>

      {telemetry ? (
        <div className="mt-4 grid grid-cols-[1fr_auto] gap-x-5 gap-y-3 items-end">
          <div className="h-12 flex items-end gap-[3px]">
            {telemetry.cpu_per_core_pct.map((pct, idx) => (
              <div
                key={idx}
                className={`flex-1 rounded-t-[3px] transition-all duration-500 ${
                  pct > 75 ? "bg-forest-deep" : "bg-forest/75"
                }`}
                style={{ height: `${Math.max(8, Math.min(100, pct))}%` }}
                title={`Core ${idx}: ${pct}%`}
              />
            ))}
          </div>
          <div className="text-right">
            <div className="font-display text-[26px] font-semibold leading-none text-ink">
              {telemetry.cpu_total_pct.toFixed(0)}
              <span className="text-[14px] text-ink-soft">%</span>
            </div>
            <div className="mt-1 text-[11.5px] text-ink-soft">CPU · {telemetry.cpu_per_core_pct.length} cores</div>
          </div>

          <div className="h-2 w-full rounded-full bg-mist overflow-hidden">
            <div
              className="h-full rounded-full bg-forest transition-all duration-500"
              style={{ width: `${Math.max(4, Math.min(100, telemetry.ram_pct))}%` }}
            />
          </div>
          <div className="text-right text-[11px] text-ink-soft font-mono">
            {telemetry.ram_used_gb.toFixed(1)} / {telemetry.ram_total_gb.toFixed(0)} GB RAM
          </div>

          {telemetry.gpu?.util_pct != null && (
            <>
              <div className="h-2 w-full rounded-full bg-mist overflow-hidden">
                <div
                  className="h-full rounded-full bg-forest transition-all duration-500"
                  style={{ width: `${Math.max(4, Math.min(100, telemetry.gpu.util_pct))}%` }}
                />
              </div>
              <div className="text-right text-[11px] text-ink-soft font-mono" title={telemetry.gpu.name}>
                {Math.round(telemetry.gpu.util_pct)}% GPU
              </div>
            </>
          )}
        </div>
      ) : (
        <p className="mt-2 text-[13px] text-ink-soft">
          Waiting for the gateway. Switch on Demo data to see sample numbers.
        </p>
      )}
    </div>
  );
}

const TABS: Array<{ id: InspectorView; label: string }> = [
  { id: "answer", label: "This answer" },
  { id: "usage", label: "Usage · tokens & GPU" },
];

export function InspectorPane({ inspector, telemetry, view, onViewChange, usage }: InspectorPaneProps) {
  const asideRef = useRef<HTMLElement>(null);
  return (
    <aside ref={asideRef} className="w-[44%] h-full overflow-y-auto pr-1 space-y-4 min-w-0 pb-2">
      {/* Tab switcher stays on top; cards fade out as they scroll under it */}
      <div className="sticky top-0 z-20 -mb-1 pb-3 pointer-events-none bg-milk">
        <div
          role="tablist"
          aria-label="Inspector"
          className="pointer-events-auto inline-flex gap-1 rounded-[14px] border border-line bg-paper p-1"
        >
          {TABS.map((tab) => {
            const selected = view === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={selected}
                onClick={() => {
                  onViewChange(tab.id);
                  asideRef.current?.scrollTo({ top: 0 });
                }}
                className={`rounded-[10px] px-4 py-1.5 text-[13px] transition-colors ${
                  selected
                    ? "bg-lime font-semibold text-forest-deep"
                    : "font-medium text-ink-soft hover:bg-mist hover:text-ink"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      {view === "answer" ? (
        <>
          <SandwichCard inspector={inspector} />
          <FlowCard inspector={inspector} />
          <FilterCard inspector={inspector} />
          <EgressCard inspector={inspector} />
          <MachineCard telemetry={telemetry} />
        </>
      ) : (
        <UsageView {...usage} />
      )}
    </aside>
  );
}
