import { useCallback, useState } from "react";
import type { ChatCompletionResponse, RouteLane } from "../types";

/**
 * Token ledger: one row per answered request, kept in this browser's localStorage.
 *
 * "Without the app" = what a plain cloud chat would use: the question plus the
 * matching document passages go straight to the cloud model, which also writes the answer.
 * "With the app"    = what Sandwich Gateway actually sent to, and got back from, the cloud.
 *
 * Token counts come from the gateway (about 1.3 tokens per word), so both sides
 * are counted the same way.
 */
export interface UsageEntry {
  id: string;
  at: number;
  prompt: string;
  route: RouteLane;
  fallback: boolean;
  /** Question + local passages, read on the laptop. A cloud-only app would send all of it. */
  inLocal: number;
  /** Tokens that actually went to the cloud. */
  inCloud: number;
  /** Tokens in the final answer. */
  out: number;
  /** Answer tokens written by the cloud model (0 when the laptop answered). */
  outCloud: number;
  /** Highest GPU load seen while this answer was being made, in %. */
  gpuPeak: number | null;
  ms: number;
}

export type UsageScope = "live" | "demo";

const STORAGE_PREFIX = "sandwich-gateway.usage.v1.";
const MAX_ENTRIES = 1000;

export const tokensWithout = (e: UsageEntry) => e.inLocal + e.out;
export const tokensWith = (e: UsageEntry) => e.inCloud + e.outCloud;

export function entryFromResponse(
  prompt: string,
  response: ChatCompletionResponse,
  gpuPeak: number | null
): UsageEntry | null {
  const pi = response.privacy_inspector;
  if (!pi) return null;
  const out = response.usage?.completion_tokens ?? 0;
  const cloudAnswered = pi.kev_decision.route !== "LOCAL_ONLY" && !pi.fallback_triggered;
  return {
    id: response.id || `req-${Date.now()}`,
    at: Date.now(),
    prompt: prompt.slice(0, 160),
    route: pi.kev_decision.route,
    fallback: pi.fallback_triggered,
    inLocal: pi.local_tokens_processed,
    inCloud: pi.cloud_tokens_sent,
    out,
    outCloud: cloudAnswered ? out : 0,
    gpuPeak: gpuPeak === null ? null : Math.round(gpuPeak),
    ms: pi.latency_breakdown_ms.total,
  };
}

export interface UsageTotals {
  requests: number;
  inLocal: number;
  inCloud: number;
  out: number;
  outCloud: number;
  without: number;
  with: number;
  saved: number;
  savedPct: number;
  lanes: Record<RouteLane, number>;
}

export function totalsOf(entries: UsageEntry[]): UsageTotals {
  const t: UsageTotals = {
    requests: entries.length,
    inLocal: 0,
    inCloud: 0,
    out: 0,
    outCloud: 0,
    without: 0,
    with: 0,
    saved: 0,
    savedPct: 0,
    lanes: { LOCAL_ONLY: 0, CLOUD_FAST: 0, CLOUD_HEAVY: 0 },
  };
  for (const e of entries) {
    t.inLocal += e.inLocal;
    t.inCloud += e.inCloud;
    t.out += e.out;
    t.outCloud += e.outCloud;
    t.lanes[e.route] += 1;
  }
  t.without = t.inLocal + t.out;
  t.with = t.inCloud + t.outCloud;
  t.saved = Math.max(0, t.without - t.with);
  t.savedPct = t.without > 0 ? (t.saved / t.without) * 100 : 0;
  return t;
}

/** 1,284 · 12.9K · 4.2M */
export function formatTokens(n: number): string {
  const abs = Math.abs(n);
  if (abs >= 1_000_000) return `${(n / 1_000_000).toFixed(abs >= 10_000_000 ? 0 : 1)}M`;
  if (abs >= 10_000) return `${(n / 1000).toFixed(abs >= 100_000 ? 0 : 1)}K`;
  return Math.round(n).toLocaleString("en-US");
}

function load(scope: UsageScope): UsageEntry[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_PREFIX + scope);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function save(scope: UsageScope, entries: UsageEntry[]) {
  try {
    window.localStorage.setItem(STORAGE_PREFIX + scope, JSON.stringify(entries));
  } catch {
    /* storage full or blocked: the ledger still works for this session */
  }
}

/** Live and demo numbers are kept apart so demo answers never inflate real usage. */
export function useUsageLedger(scope: UsageScope) {
  const [state, setState] = useState(() => ({ scope, entries: load(scope) }));
  if (state.scope !== scope) {
    setState({ scope, entries: load(scope) });
  }

  const add = useCallback((target: UsageScope, entry: UsageEntry) => {
    const next = [...load(target), entry].slice(-MAX_ENTRIES);
    save(target, next);
    setState((prev) => (prev.scope === target ? { scope: target, entries: next } : prev));
  }, []);

  const reset = useCallback(() => {
    save(scope, []);
    setState({ scope, entries: [] });
  }, [scope]);

  const entries = state.scope === scope ? state.entries : [];
  return { entries, add, reset };
}
