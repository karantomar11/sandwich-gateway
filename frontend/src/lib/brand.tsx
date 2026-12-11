import type { RouteLane } from "../types";

/**
 * Sandwich Gateway mark: two slabs of "bread" (work done on this laptop)
 * around a thinner filling (the only part that reaches the cloud).
 * Always drawn in forest green on a lime tile.
 */
export function LogoMark({ size = 32, className = "" }: { size?: number; className?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true" className={className}>
      <rect x="6" y="7" width="20" height="6" rx="2.5" fill="#244F28" />
      <rect x="9.5" y="14.75" width="13" height="2.5" rx="1.25" fill="#244F28" />
      <rect x="6" y="19" width="20" height="6" rx="2.5" fill="#244F28" />
    </svg>
  );
}

/** The lime app-icon tile with the mark in it. */
export function LogoTile({ size = 44, className = "" }: { size?: number; className?: string }) {
  return (
    <div
      className={`shrink-0 rounded-[14px] bg-lime flex items-center justify-center ${className}`}
      style={{ width: size, height: size, borderRadius: size * 0.3 }}
    >
      <LogoMark size={Math.round(size * 0.66)} />
    </div>
  );
}

interface LaneStyle {
  label: string;
  /** badge on light surfaces */
  chip: string;
  /** small dot */
  dot: string;
  /** meter / bar fill */
  bar: string;
  isCloud: boolean;
}

// Colour rule: forest green = stayed on the laptop, lime = went to the cloud.
export const LANES: Record<RouteLane, LaneStyle> = {
  LOCAL_ONLY: {
    label: "On device",
    chip: "bg-forest text-white",
    dot: "bg-forest",
    bar: "bg-forest",
    isCloud: false,
  },
  CLOUD_FAST: {
    label: "Cloud · fast",
    chip: "bg-lime-soft text-forest-deep",
    dot: "bg-lime-soft ring-1 ring-forest/35",
    bar: "bg-lime",
    isCloud: true,
  },
  CLOUD_HEAVY: {
    label: "Cloud · heavy",
    chip: "bg-lime text-forest-deep",
    dot: "bg-lime ring-1 ring-forest/35",
    bar: "bg-lime",
    isCloud: true,
  },
};

export function LaneChip({ route, className = "" }: { route: RouteLane; className?: string }) {
  const lane = LANES[route];
  return <span className={`badge font-semibold ${lane.chip} ${className}`}>{lane.label}</span>;
}

/** Human names for the gateway's local tools (ids come from the backend). */
export const TOOL_LABELS: Record<string, string> = {
  search_local_docs: "Search my documents",
  list_local_vault: "List the vault",
  get_laptop_hardware: "Read laptop hardware",
  local_notes_lookup: "Look up local notes",
};

export function formatMs(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${ms} ms`;
}
