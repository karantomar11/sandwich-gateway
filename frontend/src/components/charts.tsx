import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent, PointerEvent, ReactNode } from "react";

/*
 * Small SVG charts for the Usage view.
 * Specs: 2px lines with round caps, 8px end dots with a 2px surface ring,
 * solid 1px hairline grid, values in text inks (never the series colour),
 * crosshair + tooltip on hover and on keyboard focus (arrow keys).
 */

export type ChartTheme = "light" | "dark";

const THEMES = {
  light: { grid: "#E4E1DB", surface: "#FFFFFF", ink: "#1C211D", inkSoft: "#5A5F5A", inkFaint: "#989C96" },
  dark: { grid: "#474747", surface: "#2C2C2C", ink: "#FFFFFF", inkSoft: "#C9CBC6", inkFaint: "#8C8F89" },
};
const BAND = "#E3FAA5"; // lime-soft: "an answer was being made"

function useElementWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    setWidth(el.getBoundingClientRect().width);
    const ro = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width] as const;
}

/** Round an axis maximum up to 1 / 2 / 2.5 / 5 × 10^n. */
function niceCeil(value: number): number {
  if (value <= 0) return 1;
  const exp = Math.pow(10, Math.floor(Math.log10(value)));
  const f = value / exp;
  const nice = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
  return nice * exp;
}

export function LineKey({ color, dashed = false }: { color: string; dashed?: boolean }) {
  return (
    <svg width="18" height="4" aria-hidden="true" className="shrink-0">
      <line
        x1="1"
        y1="2"
        x2="17"
        y2="2"
        stroke={color}
        strokeWidth="2"
        strokeLinecap="round"
        strokeDasharray={dashed ? "4 3" : undefined}
      />
    </svg>
  );
}

function Tooltip({
  x,
  top,
  flip,
  children,
}: {
  x: number;
  top: number;
  flip: boolean;
  children: ReactNode;
}) {
  return (
    <div
      role="status"
      className="pointer-events-none absolute z-10 min-w-[170px] max-w-[260px] rounded-tile border border-line bg-paper px-3 py-2.5 shadow-glass"
      style={{
        left: x,
        top,
        transform: flip ? "translateX(calc(-100% - 12px))" : "translateX(12px)",
      }}
    >
      {children}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Multi-line chart (cumulative tokens)                                */
/* ------------------------------------------------------------------ */

export interface ChartSeries {
  id: string;
  label: string;
  endLabel: string;
  color: string;
  dashed?: boolean;
  values: number[];
}

interface LineChartProps {
  series: ChartSeries[];
  format: (v: number) => string;
  pointTitle: (i: number) => string;
  pointDetail?: (i: number) => ReactNode;
  ariaLabel: string;
  xStartLabel: string;
  xEndLabel: string;
  height?: number;
  /** Light wash between the first (upper) and second (lower) series. */
  washBetween?: string;
  theme?: ChartTheme;
}

export function LineChart({
  series,
  format,
  pointTitle,
  pointDetail,
  ariaLabel,
  xStartLabel,
  xEndLabel,
  height = 190,
  washBetween,
  theme = "light",
}: LineChartProps) {
  const { grid: GRID, surface: SURFACE, ink: INK, inkSoft: INK_SOFT, inkFaint: INK_FAINT } = THEMES[theme];
  const [wrapRef, width] = useElementWidth<HTMLDivElement>();
  const [active, setActive] = useState<number | null>(null);

  const n = series[0]?.values.length ?? 0;
  const pad = { l: 46, r: 116, t: 12, b: 24 };
  const plotW = Math.max(10, width - pad.l - pad.r);
  const plotH = height - pad.t - pad.b;
  const maxV = niceCeil(Math.max(1, ...series.flatMap((s) => s.values)));
  const x = (i: number) => pad.l + (n <= 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const y = (v: number) => pad.t + plotH - (v / maxV) * plotH;
  const linePath = (vals: number[]) =>
    vals.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");

  // End labels: keep them at least 16px apart; a leader line joins a nudged label to its line.
  const ends = series
    .map((s) => ({ s, v: s.values[n - 1] ?? 0, lineY: y(s.values[n - 1] ?? 0) }))
    .sort((a, b) => a.lineY - b.lineY);
  const labelY: Record<string, number> = {};
  ends.forEach((e, idx) => {
    let ly = e.lineY;
    if (idx > 0) {
      const prev = labelY[ends[idx - 1].s.id];
      if (ly - prev < 16) ly = prev + 16;
    }
    labelY[e.s.id] = ly;
  });
  const lowest = Math.max(...Object.values(labelY));
  const overflow = lowest - (pad.t + plotH + 2);
  if (overflow > 0) for (const k of Object.keys(labelY)) labelY[k] -= overflow;

  const handleMove = (e: PointerEvent<SVGSVGElement>) => {
    if (n === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const i = n <= 1 ? 0 : Math.round(((px - pad.l) / plotW) * (n - 1));
    setActive(Math.max(0, Math.min(n - 1, i)));
  };
  const handleKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowRight") {
      setActive((a) => Math.min(n - 1, (a ?? -1) + 1));
      e.preventDefault();
    } else if (e.key === "ArrowLeft") {
      setActive((a) => Math.max(0, (a ?? n) - 1));
      e.preventDefault();
    } else if (e.key === "Escape") {
      setActive(null);
    }
  };

  const washPath =
    washBetween && series.length >= 2 && n > 1
      ? `${linePath(series[0].values)}${series[1].values
          .map((v, i) => [i, v] as const)
          .reverse()
          .map(([i, v]) => `L${x(i).toFixed(1)},${y(v).toFixed(1)}`)
          .join("")}Z`
      : null;

  return (
    <div
      ref={wrapRef}
      className="relative outline-none focus-visible:ring-2 focus-visible:ring-lime rounded-2xl"
      style={{ height }}
      tabIndex={0}
      aria-label={`${ariaLabel}. Use the left and right arrow keys to read each point.`}
      onKeyDown={handleKey}
      onFocus={() => setActive((a) => a ?? n - 1)}
      onBlur={() => setActive(null)}
    >
      {width > 0 && n > 0 && (
        <svg
          width={width}
          height={height}
          role="img"
          aria-label={ariaLabel}
          onPointerMove={handleMove}
          onPointerLeave={() => setActive(null)}
          className="block touch-none"
        >
          {/* grid + y ticks */}
          {[0, maxV / 2, maxV].map((t) => (
            <g key={t}>
              <line x1={pad.l} x2={pad.l + plotW} y1={y(t)} y2={y(t)} stroke={GRID} strokeWidth={1} />
              <text
                x={pad.l - 8}
                y={y(t)}
                dy="0.32em"
                textAnchor="end"
                className="font-mono"
                fontSize={10}
                fill={INK_FAINT}
                style={{ fontVariantNumeric: "tabular-nums" }}
              >
                {format(t)}
              </text>
            </g>
          ))}
          {/* x labels */}
          <text x={x(0)} y={height - 6} fontSize={10} className="font-mono" fill={INK_FAINT} textAnchor="start">
            {xStartLabel}
          </text>
          <text x={x(n - 1)} y={height - 6} fontSize={10} className="font-mono" fill={INK_FAINT} textAnchor="end">
            {xEndLabel}
          </text>

          {washPath && <path d={washPath} fill={washBetween} opacity={theme === "dark" ? 0.14 : 0.12} />}

          {series.map((s) => (
            <path
              key={s.id}
              d={linePath(s.values)}
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeDasharray={s.dashed ? "6 5" : undefined}
            />
          ))}

          {/* end dots + direct labels */}
          {ends.map(({ s, v, lineY }) => {
            const ly = labelY[s.id];
            const nudged = Math.abs(ly - lineY) > 1;
            return (
              <g key={s.id}>
                <circle cx={x(n - 1)} cy={lineY} r={4} fill={s.color} stroke={SURFACE} strokeWidth={2} />
                {nudged && (
                  <line x1={x(n - 1) + 6} y1={lineY} x2={x(n - 1) + 12} y2={ly} stroke={INK_FAINT} strokeWidth={1} />
                )}
                <text x={x(n - 1) + 14} y={ly} dy="0.32em" fontSize={11.5}>
                  <tspan fill={INK} fontWeight={600}>
                    {format(v)}
                  </tspan>
                  <tspan fill={INK_SOFT}> {s.endLabel}</tspan>
                </text>
              </g>
            );
          })}

          {/* crosshair */}
          {active !== null && (
            <g>
              <line x1={x(active)} x2={x(active)} y1={pad.t} y2={pad.t + plotH} stroke={INK_FAINT} strokeWidth={1} />
              {series.map((s) => (
                <circle
                  key={s.id}
                  cx={x(active)}
                  cy={y(s.values[active])}
                  r={4.5}
                  fill={s.color}
                  stroke={SURFACE}
                  strokeWidth={2}
                />
              ))}
            </g>
          )}
          {/* generous hit area */}
          <rect x={pad.l - 8} y={0} width={plotW + 16} height={height} fill="transparent" />
        </svg>
      )}

      {active !== null && width > 0 && (
        <Tooltip x={x(active)} top={pad.t} flip={x(active) > width * 0.55}>
          <div className="text-[11px] font-medium text-ink-soft">{pointTitle(active)}</div>
          {pointDetail && <div className="mt-0.5 text-[11.5px] text-ink-faint">{pointDetail(active)}</div>}
          <div className="mt-1.5 space-y-1">
            {series.map((s) => (
              <div key={s.id} className="flex items-center gap-2 text-[12px]">
                <LineKey color={s.color} dashed={s.dashed} />
                <span className="font-semibold text-ink" style={{ fontVariantNumeric: "tabular-nums" }}>
                  {format(s.values[active])}
                </span>
                <span className="text-ink-soft truncate">{s.label}</span>
              </div>
            ))}
          </div>
        </Tooltip>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Sparkline (GPU load over the last few minutes)                      */
/* ------------------------------------------------------------------ */

interface SparklineProps {
  values: (number | null)[];
  /** true where an answer was being made: drawn as a soft band behind the line */
  bands?: boolean[];
  capacity: number;
  color: string;
  max?: number;
  height?: number;
  format: (v: number) => string;
  pointTitle: (i: number) => string;
  ariaLabel: string;
}

export function Sparkline({
  values,
  bands = [],
  capacity,
  color,
  max = 100,
  height = 76,
  format,
  pointTitle,
  ariaLabel,
}: SparklineProps) {
  const { grid: GRID, surface: SURFACE, inkFaint: INK_FAINT } = THEMES.light;
  const [wrapRef, width] = useElementWidth<HTMLDivElement>();
  const [active, setActive] = useState<number | null>(null);
  const n = values.length;
  const pad = { l: 0, r: 8, t: 8, b: 2 };
  const plotW = Math.max(10, width - pad.l - pad.r);
  const plotH = height - pad.t - pad.b;
  const slot = plotW / Math.max(1, capacity - 1);
  const x = (i: number) => pad.l + (capacity - n + i) * slot;
  const y = (v: number) => pad.t + plotH - (Math.max(0, Math.min(max, v)) / max) * plotH;
  const base = pad.t + plotH;

  // Split into runs without gaps
  const runs: Array<Array<[number, number]>> = [];
  let cur: Array<[number, number]> = [];
  values.forEach((v, i) => {
    if (v === null) {
      if (cur.length) runs.push(cur);
      cur = [];
    } else cur.push([i, v]);
  });
  if (cur.length) runs.push(cur);

  const bandRects: Array<[number, number]> = [];
  let start: number | null = null;
  bands.forEach((b, i) => {
    if (b && start === null) start = i;
    if ((!b || i === bands.length - 1) && start !== null) {
      bandRects.push([start, b ? i : i - 1]);
      start = null;
    }
  });

  const handleMove = (e: PointerEvent<SVGSVGElement>) => {
    if (!n) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const i = Math.round((e.clientX - rect.left - pad.l) / slot) - (capacity - n);
    setActive(Math.max(0, Math.min(n - 1, i)));
  };
  const handleKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowRight") {
      setActive((a) => Math.min(n - 1, (a ?? -1) + 1));
      e.preventDefault();
    } else if (e.key === "ArrowLeft") {
      setActive((a) => Math.max(0, (a ?? n) - 1));
      e.preventDefault();
    } else if (e.key === "Escape") setActive(null);
  };

  const last = [...values].reverse().find((v) => v !== null) ?? null;
  const lastIdx = last === null ? -1 : values.lastIndexOf(last);
  const activeValue = active !== null ? values[active] : null;

  return (
    <div
      ref={wrapRef}
      className="relative outline-none focus-visible:ring-2 focus-visible:ring-lime rounded-xl"
      style={{ height }}
      tabIndex={0}
      aria-label={`${ariaLabel}. Use the left and right arrow keys to read each reading.`}
      onKeyDown={handleKey}
      onFocus={() => setActive((a) => a ?? n - 1)}
      onBlur={() => setActive(null)}
    >
      {width > 0 && (
        <svg
          width={width}
          height={height}
          role="img"
          aria-label={ariaLabel}
          onPointerMove={handleMove}
          onPointerLeave={() => setActive(null)}
          className="block touch-none"
        >
          {bandRects.map(([a, b]) => (
            <rect
              key={`${a}-${b}`}
              x={x(a) - slot / 2}
              y={pad.t}
              width={Math.max(slot, x(b) - x(a) + slot)}
              height={plotH}
              rx={4}
              fill={BAND}
            />
          ))}
          <line x1={pad.l} x2={pad.l + plotW} y1={pad.t} y2={pad.t} stroke={GRID} strokeWidth={1} />
          <line x1={pad.l} x2={pad.l + plotW} y1={base} y2={base} stroke={GRID} strokeWidth={1} />
          {runs.map((run, idx) => {
            const d = run.map(([i, v], k) => `${k ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
            const area =
              run.length > 1
                ? `${d}L${x(run[run.length - 1][0]).toFixed(1)},${base}L${x(run[0][0]).toFixed(1)},${base}Z`
                : null;
            return (
              <g key={idx}>
                {area && <path d={area} fill={color} opacity={0.1} />}
                <path d={d} fill="none" stroke={color} strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" />
              </g>
            );
          })}
          {last !== null && (
            <circle cx={x(lastIdx)} cy={y(last)} r={4} fill={color} stroke={SURFACE} strokeWidth={2} />
          )}
          {active !== null && activeValue !== null && (
            <g>
              <line x1={x(active)} x2={x(active)} y1={pad.t} y2={base} stroke={INK_FAINT} strokeWidth={1} />
              <circle cx={x(active)} cy={y(activeValue)} r={4.5} fill={color} stroke={SURFACE} strokeWidth={2} />
            </g>
          )}
          <rect x={0} y={0} width={width} height={height} fill="transparent" />
        </svg>
      )}
      {active !== null && width > 0 && (
        <Tooltip x={x(active)} top={0} flip={x(active) > width * 0.55}>
          <div className="text-[11px] font-medium text-ink-soft">{pointTitle(active)}</div>
          <div className="mt-1 flex items-center gap-2 text-[12px]">
            <LineKey color={color} />
            <span className="font-semibold text-ink" style={{ fontVariantNumeric: "tabular-nums" }}>
              {activeValue === null ? "no reading" : format(activeValue)}
            </span>
            <span className="text-ink-soft">GPU busy</span>
          </div>
          {bands[active] && <div className="mt-1 text-[11px] text-ink-faint">An answer was being made</div>}
        </Tooltip>
      )}
    </div>
  );
}
