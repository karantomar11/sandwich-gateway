import { useMemo, useState } from "react";
import { MemoryStick, RotateCcw } from "lucide-react";
import type { RouteLane, TelemetrySnapshot } from "../types";
import { LANES } from "../lib/brand";
import {
  formatTokens,
  tokensWith,
  tokensWithout,
  totalsOf,
  type UsageEntry,
  type UsageScope,
} from "../lib/usage";
import { LineChart, LineKey, Sparkline } from "./charts";

export interface GpuSample {
  t: number;
  util: number | null;
  busy: boolean;
}

export const GPU_HISTORY_CAPACITY = 90; // 3 min at one reading every 2 s

const COLOR_WITHOUT = "#8C8F89"; // ash, on the dark coal card
const COLOR_WITH = "#D3FF5B"; // lime = the cloud
const COLOR_GPU = "#244F28"; // forest = on this laptop

const timeOf = (ms: number) =>
  new Date(ms).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });

function DemoTag({ dark = false }: { dark?: boolean }) {
  return (
    <span
      className={`badge font-semibold tracking-[0.06em] ${
        dark ? "bg-lime text-forest-deep" : "bg-mist text-ink-soft"
      }`}
    >
      Demo numbers
    </span>
  );
}

/* ------------------------------------------------------------------ */
/* Tokens: with vs without Sandwich Gateway                            */
/* ------------------------------------------------------------------ */

function TokenSavingsCard({ entries, scope }: { entries: UsageEntry[]; scope: UsageScope }) {
  const totals = useMemo(() => totalsOf(entries), [entries]);
  const { cumWithout, cumWith } = useMemo(() => {
    const a = [0];
    const b = [0];
    for (const e of entries) {
      a.push(a[a.length - 1] + tokensWithout(e));
      b.push(b[b.length - 1] + tokensWith(e));
    }
    return { cumWithout: a, cumWith: b };
  }, [entries]);

  const since = entries[0]
    ? new Date(entries[0].at).toLocaleDateString("en-GB", { day: "numeric", month: "short" })
    : null;
  const empty = totals.requests === 0;

  return (
    <div className="rounded-card bg-coal p-6 text-white shadow-card animate-rise">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[13.5px] font-semibold text-white">
          Cloud tokens{since ? <span className="font-normal text-white/55"> · since {since}</span> : ""}
        </span>
        {scope === "demo" ? (
          <DemoTag dark />
        ) : (
          <span className="font-mono text-[11px] text-white/55">
            {totals.requests} {totals.requests === 1 ? "request" : "requests"}
          </span>
        )}
      </div>

      {/* Hero */}
      <div className="mt-4 flex items-end gap-3">
        <div
          className={`font-display text-[76px] font-semibold leading-[0.8] tracking-[-0.045em] ${
            empty ? "text-white/30" : "text-lime"
          }`}
        >
          {empty ? "—" : Math.round(totals.savedPct)}
          <span className="text-[44px] tracking-[-0.02em]">%</span>
        </div>
        <div className="pb-1 text-[13px] leading-snug text-white/65">
          fewer cloud tokens than
          <br />
          a cloud-only chat
        </div>
      </div>

      {/* Two stat tiles */}
      <div className="mt-5 grid grid-cols-2 gap-3">
        <div className="rounded-tile bg-coal-soft px-4 py-3.5">
          <div className="flex items-center gap-2 text-[12px] font-medium text-white/70">
            <LineKey color={COLOR_WITHOUT} dashed />
            Without Sandwich Gateway
          </div>
          <div className="mt-2 font-display text-[28px] font-semibold leading-none text-white">
            {formatTokens(totals.without)}
          </div>
          <div className="mt-1 text-[11.5px] text-white/45">tokens to and from the cloud</div>
        </div>
        <div className="rounded-tile bg-coal-soft px-4 py-3.5">
          <div className="flex items-center gap-2 text-[12px] font-medium text-white/70">
            <LineKey color={COLOR_WITH} />
            With Sandwich Gateway
          </div>
          <div className="mt-2 font-display text-[28px] font-semibold leading-none text-white">
            {formatTokens(totals.with)}
          </div>
          <div className="mt-1 text-[11.5px] text-white/45">
            {empty ? "tokens to and from the cloud" : `${formatTokens(totals.saved)} tokens saved`}
          </div>
        </div>
      </div>

      {/* Cumulative chart */}
      {empty ? (
        <p className="mt-5 rounded-tile border border-dashed border-coal-line px-4 py-4 text-[13px] leading-relaxed text-white/65">
          Ask something to start tracking. Each answer is compared with sending the same
          question and documents straight to a cloud model.
        </p>
      ) : (
        <div className="mt-5">
          <div className="mb-1 text-[12px] font-medium text-white/65">Running total, request by request</div>
          <LineChart
            theme="dark"
            series={[
              {
                id: "without",
                label: "without Sandwich Gateway",
                endLabel: "without",
                color: COLOR_WITHOUT,
                dashed: true,
                values: cumWithout,
              },
              {
                id: "with",
                label: "with Sandwich Gateway",
                endLabel: "with",
                color: COLOR_WITH,
                values: cumWith,
              },
            ]}
            washBetween={COLOR_WITHOUT}
            format={formatTokens}
            xStartLabel="start"
            xEndLabel={`request ${entries.length}`}
            pointTitle={(i) =>
              i === 0 ? "Start" : `Request ${i} · ${timeOf(entries[i - 1].at)} · ${LANES[entries[i - 1].route].label}`
            }
            pointDetail={(i) => (i === 0 ? null : <span className="line-clamp-2">{entries[i - 1].prompt}</span>)}
            ariaLabel={`Running total of cloud tokens over ${entries.length} requests: ${formatTokens(
              totals.without
            )} without Sandwich Gateway, ${formatTokens(totals.with)} with it`}
          />
        </div>
      )}

      {/* Breakdown */}
      {!empty && (
        <>
          <table className="mt-5 w-full text-[12.5px]">
            <caption className="sr-only">Cloud tokens with and without Sandwich Gateway</caption>
            <thead>
              <tr className="text-white/45">
                <th className="pb-1.5 text-left font-medium" scope="col">
                  <span className="sr-only">Kind</span>
                </th>
                <th className="pb-1.5 text-right font-medium" scope="col">
                  Without
                </th>
                <th className="pb-1.5 text-right font-medium" scope="col">
                  With
                </th>
              </tr>
            </thead>
            <tbody style={{ fontVariantNumeric: "tabular-nums" }}>
              <tr className="border-t border-coal-line">
                <th scope="row" className="py-1.5 text-left font-normal text-white/65">
                  Sent to the cloud (question + documents)
                </th>
                <td className="py-1.5 text-right font-mono text-white">{formatTokens(totals.inLocal)}</td>
                <td className="py-1.5 text-right font-mono text-white">{formatTokens(totals.inCloud)}</td>
              </tr>
              <tr className="border-t border-coal-line">
                <th scope="row" className="py-1.5 text-left font-normal text-white/65">
                  Written by the cloud (answers)
                </th>
                <td className="py-1.5 text-right font-mono text-white">{formatTokens(totals.out)}</td>
                <td className="py-1.5 text-right font-mono text-white">{formatTokens(totals.outCloud)}</td>
              </tr>
              <tr className="border-t border-coal-line">
                <th scope="row" className="pt-1.5 text-left font-medium text-white">
                  Total cloud tokens
                </th>
                <td className="pt-1.5 text-right font-mono font-semibold text-white">{formatTokens(totals.without)}</td>
                <td className="pt-1.5 text-right font-mono font-semibold text-lime">{formatTokens(totals.with)}</td>
              </tr>
            </tbody>
          </table>
          <p className="mt-3 text-[11.5px] leading-relaxed text-white/45">
            "Without" means the same question and matching document passages sent straight to a cloud
            model, which also writes the answer. Counts are estimates (about 1.3 tokens per word),
            made the same way for both sides.
          </p>
        </>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* GPU                                                                 */
/* ------------------------------------------------------------------ */

function GpuCard({
  telemetry,
  history,
  lastAnswerPeak,
  backendOnline,
  scope,
}: {
  telemetry: TelemetrySnapshot | null;
  history: GpuSample[];
  lastAnswerPeak: number | null;
  backendOnline: boolean;
  scope: UsageScope;
}) {
  const gpu = telemetry?.gpu ?? null;
  const util = gpu?.util_pct ?? null;

  if (!gpu || util === null) {
    const why = !backendOnline && scope === "live"
      ? "The gateway is offline. Start it, or switch on Demo data to see sample numbers."
      : "The gateway can't read this machine's GPU. Supported: AMD on Linux, NVIDIA, Apple Silicon.";
    return (
      <div className="card p-6 animate-rise opacity-60" style={{ animationDelay: "80ms" }} aria-disabled="true">
        <div className="flex items-center justify-between gap-2">
          <span className="label">Laptop GPU</span>
          <span className="font-mono text-[11px] text-ink-faint">no reading</span>
        </div>
        <div className="mt-4 font-display text-[56px] font-semibold leading-none tracking-[-0.04em] text-ink-faint/70">—%</div>
        <p className="mt-3 text-[13px] leading-relaxed text-ink-soft">{why}</p>
      </div>
    );
  }

  const readings = history.map((h) => h.util).filter((v): v is number => v !== null);
  const recentMax = readings.length ? Math.max(...readings) : util;
  const memPct =
    gpu.mem_used_gb !== null && gpu.mem_total_gb ? (gpu.mem_used_gb / gpu.mem_total_gb) * 100 : null;
  const now = Date.now();
  const hasBands = history.some((h) => h.busy);

  return (
    <div className="card p-6 animate-rise" style={{ animationDelay: "80ms" }}>
      <div className="flex items-center justify-between gap-2">
        <span className="label">Laptop GPU</span>
        <div className="flex items-center gap-2">
          {scope === "demo" && <DemoTag />}
          <span className="font-mono text-[11px] text-ink-soft">{gpu.name}</span>
        </div>
      </div>

      <div className="mt-4 flex items-end justify-between gap-4">
        <div className="flex items-end gap-3">
          <div className="font-display text-[56px] font-semibold leading-[0.82] tracking-[-0.045em] text-forest">
            {Math.round(util)}
            <span className="text-[28px] tracking-[-0.02em]">%</span>
          </div>
          <div className="pb-0.5 text-[13px] leading-snug text-ink-soft">
            busy
            <br />
            right now
          </div>
        </div>
        <dl className="flex gap-2 text-left">
          <div className="rounded-tile bg-mist px-3 py-2">
            <dt className="text-[11px] text-ink-soft">Peak, last answer</dt>
            <dd className="mt-1 font-display text-[20px] font-semibold leading-none text-ink">
              {lastAnswerPeak === null ? "—" : `${lastAnswerPeak}%`}
            </dd>
          </div>
          <div className="rounded-tile bg-mist px-3 py-2">
            <dt className="text-[11px] text-ink-soft">Peak, last 3 min</dt>
            <dd className="mt-1 font-display text-[20px] font-semibold leading-none text-ink">
              {Math.round(recentMax)}%
            </dd>
          </div>
        </dl>
      </div>

      <div className="mt-4">
        <Sparkline
          values={history.map((h) => h.util)}
          bands={history.map((h) => h.busy)}
          capacity={GPU_HISTORY_CAPACITY}
          color={COLOR_GPU}
          format={(v) => `${Math.round(v)}%`}
          pointTitle={(i) => {
            const s = Math.max(0, Math.round((now - history[i].t) / 1000));
            return s < 2 ? "Now" : `${s} s ago`;
          }}
          ariaLabel={`GPU load over the last 3 minutes, now ${Math.round(util)} percent, peak ${Math.round(
            recentMax
          )} percent`}
        />
        <div className="mt-1.5 flex items-center justify-between gap-3 font-mono text-[10px] text-ink-faint">
          <span>3 min ago</span>
          {hasBands && (
            <span className="inline-flex items-center gap-1.5 font-sans text-[11px]">
              <span className="h-2.5 w-3.5 rounded-[3px] bg-lime-soft" aria-hidden="true" />
              while an answer was being made
            </span>
          )}
          <span>now</span>
        </div>
      </div>

      {memPct !== null && (
        <div className="mt-4">
          <div className="flex items-center justify-between text-[12px]">
            <span className="inline-flex items-center gap-1.5 text-ink-soft">
              <MemoryStick className="h-3.5 w-3.5" />
              {gpu.vendor === "apple" ? "Memory the GPU is using" : "GPU memory"}
            </span>
            <span className="font-mono text-[11px] text-ink-soft">
              {gpu.mem_used_gb?.toFixed(1)} / {gpu.mem_total_gb?.toFixed(0)} GB
            </span>
          </div>
          <div className="mt-1.5 h-2 w-full rounded-full bg-mist overflow-hidden">
            <div
              className="h-full rounded-full bg-forest transition-all duration-500"
              style={{ width: `${Math.max(3, Math.min(100, memPct))}%` }}
            />
          </div>
        </div>
      )}

      <p className="mt-3 text-[11.5px] leading-relaxed text-ink-faint">
        {gpu.source === "demo"
          ? "Sample numbers for an AMD laptop running the local model."
          : `Load of the whole GPU, read via ${gpu.source}${
              gpu.vendor === "apple" ? ". Apple chips share one pool of memory between CPU and GPU." : "."
            }`}
      </p>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Ledger: one row per request                                         */
/* ------------------------------------------------------------------ */

const LANE_ORDER: RouteLane[] = ["LOCAL_ONLY", "CLOUD_FAST", "CLOUD_HEAVY"];

function LedgerCard({ entries, onReset }: { entries: UsageEntry[]; onReset: () => void }) {
  const [showAll, setShowAll] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const totals = useMemo(() => totalsOf(entries), [entries]);
  const rows = useMemo(() => [...entries].reverse(), [entries]);
  const visible = showAll ? rows : rows.slice(0, 6);
  const empty = entries.length === 0;

  return (
    <div className="card p-6 animate-rise" style={{ animationDelay: "160ms" }}>
      <div className="flex items-center justify-between gap-2">
        <span className="label">Every request</span>
        {confirming ? (
          <span className="inline-flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                onReset();
                setConfirming(false);
              }}
              className="rounded-full bg-coal px-3 py-1 text-[11.5px] font-medium text-white"
            >
              Clear all
            </button>
            <button
              type="button"
              onClick={() => setConfirming(false)}
              className="rounded-full px-2.5 py-1 text-[11.5px] font-medium text-ink-soft hover:text-ink"
            >
              Keep
            </button>
          </span>
        ) : (
          <button
            type="button"
            disabled={empty}
            onClick={() => setConfirming(true)}
            className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11.5px] font-medium text-ink-soft transition-colors hover:text-ink disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:text-ink-soft"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </button>
        )}
      </div>

      {/* Where answers were made */}
      <div className="mt-4 space-y-2">
        {LANE_ORDER.map((lane) => {
          const count = totals.lanes[lane];
          const share = totals.requests ? (count / totals.requests) * 100 : 0;
          return (
            <div key={lane} className={`grid grid-cols-[112px_1fr_36px] items-center gap-3 ${empty ? "opacity-50" : ""}`}>
              <span className="inline-flex items-center gap-2 text-[12.5px] text-ink">
                <span className={`h-2 w-2 rounded-full ${LANES[lane].dot}`} />
                {LANES[lane].label}
              </span>
              <div className="h-2 rounded-full bg-mist overflow-hidden">
                {count > 0 && (
                  <div
                    className={`h-full rounded-full ${LANES[lane].bar} origin-left animate-grow`}
                    style={{ width: `${Math.max(4, share)}%` }}
                  />
                )}
              </div>
              <span className="text-right font-mono text-[11.5px] text-ink-soft">{count}</span>
            </div>
          );
        })}
      </div>

      {empty ? (
        <p className="mt-4 text-[13px] text-ink-soft">No requests yet.</p>
      ) : (
        <>
          <table className="mt-5 w-full table-fixed text-[12.5px]">
            <caption className="sr-only">Tokens and GPU load for each request, newest first</caption>
            <thead>
              <tr className="text-ink-faint">
                <th scope="col" className="pb-1.5 text-left font-medium">Request</th>
                <th scope="col" className="w-[76px] pb-1.5 text-right font-medium">Without</th>
                <th scope="col" className="w-[64px] pb-1.5 text-right font-medium">With</th>
                <th scope="col" className="w-[52px] pb-1.5 text-right font-medium">GPU</th>
              </tr>
            </thead>
            <tbody style={{ fontVariantNumeric: "tabular-nums" }}>
              {visible.map((e) => (
                <tr key={e.id + e.at} className="border-t border-line align-top">
                  <td className="py-2 pr-3">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className={`h-2 w-2 shrink-0 rounded-full ${LANES[e.route].dot}`} />
                      <span className="truncate text-ink" title={e.prompt}>
                        {e.prompt}
                      </span>
                    </div>
                    <div className="mt-0.5 pl-4 font-mono text-[10.5px] text-ink-faint">
                      {timeOf(e.at)} · {LANES[e.route].label}
                      {e.fallback ? " · local fallback" : ""}
                    </div>
                  </td>
                  <td className="py-2 text-right font-mono text-ink">{formatTokens(tokensWithout(e))}</td>
                  <td className="py-2 text-right font-mono text-ink">{formatTokens(tokensWith(e))}</td>
                  <td className="py-2 text-right font-mono text-ink-soft">
                    {e.gpuPeak === null ? "—" : `${e.gpuPeak}%`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {rows.length > 6 && (
            <button
              type="button"
              onClick={() => setShowAll((v) => !v)}
              className="mt-2 text-[12.5px] font-medium text-ink-soft hover:text-ink"
            >
              {showAll ? "Show the latest 6" : `Show all ${rows.length}`}
            </button>
          )}
        </>
      )}
      <p className="mt-3 text-[11.5px] leading-relaxed text-ink-faint">
        Saved in this browser only. GPU is the highest load seen while each answer was made.
      </p>
    </div>
  );
}

/* ------------------------------------------------------------------ */

export interface UsageViewProps {
  entries: UsageEntry[];
  scope: UsageScope;
  onReset: () => void;
  telemetry: TelemetrySnapshot | null;
  gpuHistory: GpuSample[];
  backendOnline: boolean;
}

export function UsageView({ entries, scope, onReset, telemetry, gpuHistory, backendOnline }: UsageViewProps) {
  const lastAnswerPeak = entries.length ? entries[entries.length - 1].gpuPeak : null;
  return (
    <>
      <TokenSavingsCard entries={entries} scope={scope} />
      <GpuCard
        telemetry={telemetry}
        history={gpuHistory}
        lastAnswerPeak={lastAnswerPeak}
        backendOnline={backendOnline}
        scope={scope}
      />
      <LedgerCard entries={entries} onReset={onReset} />
    </>
  );
}
