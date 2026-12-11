import { Cpu, Globe, Radio, ShieldCheck, Sparkles } from "lucide-react";
import type { HealthStatus } from "../types";
import { API_BASE_URL } from "../api";

interface HeaderProps {
  health: HealthStatus | null;
  backendOnline: boolean;
  mockMode: boolean;
  onToggleMockMode: () => void;
}

export function Header({
  health,
  backendOnline,
  mockMode,
  onToggleMockMode,
}: HeaderProps) {
  const isBridge =
    health?.cloud_transport === "bridge" ||
    (mockMode && !backendOnline);

  const hostLabel = API_BASE_URL.replace(/^https?:\/\//, "");

  return (
    <header className="h-[52px] shrink-0 border-b border-zinc-800 bg-zinc-950 px-4 flex items-center justify-between gap-3">
      {/* Left: Brand & Subtitle */}
      <div className="flex items-center gap-2.5 min-w-0">
        <div className="h-8 w-8 rounded-lg bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-center shrink-0">
          <ShieldCheck className="w-4 h-4 text-emerald-400" />
        </div>
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h1 className="text-sm font-semibold tracking-tight text-zinc-100 truncate">
              VPN of Intelligence
            </h1>
            <span className="hidden sm:inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium bg-zinc-900 text-zinc-400 border border-zinc-800">
              <Cpu className="w-2.5 h-2.5 text-emerald-400" />
              v0.2
            </span>
          </div>
          <p className="text-[11px] text-zinc-400 truncate">
            Local-First AI Workspace • Selective MCP • AMD Linux
          </p>
        </div>
      </div>

      {/* Right: Health Dot, Cloud Pipe Badge, Mock Mode Toggle */}
      <div className="flex items-center gap-2 shrink-0">
        {/* Live Backend Health */}
        <div
          className="flex items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-[11px]"
          title={`Backend gateway: ${API_BASE_URL}`}
        >
          <span
            className={`h-2 w-2 rounded-full ${
              backendOnline
                ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.75)]"
                : "bg-amber-400"
            }`}
          />
          <span className="font-mono text-zinc-300 hidden md:inline">
            {hostLabel}
          </span>
          <span
            className={
              backendOnline ? "text-emerald-400 font-medium" : "text-amber-400 font-medium"
            }
          >
            {backendOnline ? "Live" : "Offline"}
          </span>
        </div>

        {/* Cloud Pipe Badge */}
        <div
          className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11px] font-medium ${
            isBridge
              ? "border-violet-500/30 bg-violet-500/10 text-violet-300"
              : "border-sky-500/30 bg-sky-500/10 text-sky-300"
          }`}
        >
          {isBridge ? (
            <>
              <Radio className="w-3 h-3" />
              <span>Zero-API Browser Bridge</span>
            </>
          ) : (
            <>
              <Globe className="w-3 h-3" />
              <span>Cloud Pipe: API</span>
            </>
          )}
        </div>

        {/* Mock Mode Toggle */}
        <button
          type="button"
          onClick={onToggleMockMode}
          className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors ${
            mockMode
              ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/20"
              : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200 hover:border-zinc-700"
          }`}
          title="Toggle built-in 3-scenario demo mode"
        >
          <Sparkles className="w-3 h-3" />
          <span>Mock Mode: {mockMode ? "ON" : "OFF"}</span>
        </button>
      </div>
    </header>
  );
}
