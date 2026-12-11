import { Cloud, Gauge, Radio } from "lucide-react";
import type { HealthStatus } from "../types";
import { API_BASE_URL } from "../api";
import { LogoTile } from "../lib/brand";
import { formatTokens } from "../lib/usage";

interface HeaderProps {
  health: HealthStatus | null;
  backendOnline: boolean;
  mockMode: boolean;
  onToggleMockMode: () => void;
  tokensSaved: number;
  requestsTracked: number;
  onOpenUsage: () => void;
}

export function Header({
  health,
  backendOnline,
  mockMode,
  onToggleMockMode,
  tokensSaved,
  requestsTracked,
  onOpenUsage,
}: HeaderProps) {
  const isBridge = health?.cloud_transport === "bridge" || (mockMode && !backendOnline);
  const hostLabel = API_BASE_URL.replace(/^https?:\/\//, "");

  return (
    <header className="relative z-10 shrink-0 px-6 pt-5 pb-4 flex items-center justify-between gap-4 animate-rise">
      {/* Brand */}
      <div className="flex items-center gap-3 min-w-0">
        <LogoTile size={44} />
        <div className="min-w-0">
          <h1 className="font-display text-[20px] font-semibold leading-none tracking-[-0.02em] text-ink">
            Sandwich Gateway
          </h1>
          <p className="mt-1.5 text-[12.5px] text-ink-soft truncate">
            Easy tasks stay on your laptop. The cloud only gets what matters.
          </p>
        </div>
      </div>

      {/* Usage, status, transport, demo switch */}
      <div className="flex items-center gap-2 shrink-0">
        <button
          type="button"
          onClick={onOpenUsage}
          className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-[12.5px] font-medium transition-colors ${
            requestsTracked > 0
              ? "bg-lime text-forest-deep hover:bg-lime-deep"
              : "border border-line bg-paper text-ink hover:bg-mist"
          }`}
          title="Open token and GPU usage"
        >
          <Gauge className="w-3.5 h-3.5" />
          {requestsTracked > 0 ? (
            <span>
              <span className="font-semibold">{formatTokens(tokensSaved)}</span> cloud tokens saved
            </span>
          ) : (
            <span>Usage</span>
          )}
        </button>

        <div className="pill" title={`Gateway backend: ${API_BASE_URL}`}>
          <span className="relative flex h-2 w-2">
            {backendOnline && (
              <span className="absolute inline-flex h-full w-full rounded-full bg-forest opacity-50 animate-ping" />
            )}
            <span
              className={`relative inline-flex h-2 w-2 rounded-full ${
                backendOnline ? "bg-forest" : "border border-ink-faint"
              }`}
            />
          </span>
          <span>{backendOnline ? "Gateway live" : "Gateway offline"}</span>
          <span className="hidden lg:inline font-mono text-[10.5px] text-ink-faint">{hostLabel}</span>
        </div>

        <div className="pill hidden md:inline-flex">
          {isBridge ? (
            <Radio className="w-3.5 h-3.5 text-ink-soft" />
          ) : (
            <Cloud className="w-3.5 h-3.5 text-ink-soft" />
          )}
          <span>{isBridge ? "Cloud via browser tab" : "Cloud via API"}</span>
        </div>

        <button
          type="button"
          role="switch"
          aria-checked={mockMode}
          onClick={onToggleMockMode}
          title="Use built-in demo answers instead of the backend"
          className="inline-flex items-center gap-2.5 rounded-full bg-coal pl-3.5 pr-1.5 py-1.5 text-[12.5px] font-medium text-white transition-transform active:scale-[0.97]"
        >
          <span>Demo data</span>
          <span
            className={`relative h-5 w-9 rounded-full transition-colors ${
              mockMode ? "bg-lime" : "bg-coal-line"
            }`}
          >
            <span
              className={`absolute top-0.5 h-4 w-4 rounded-full transition-all duration-300 ${
                mockMode ? "left-[18px] bg-forest" : "left-0.5 bg-white"
              }`}
            />
          </span>
        </button>
      </div>
    </header>
  );
}
