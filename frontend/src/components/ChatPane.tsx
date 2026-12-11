import { useEffect, useRef, useState } from "react";
import {
  Bot,
  Loader2,
  Mic,
  MicOff,
  Send,
  Shield,
  User,
  Zap,
} from "lucide-react";
import type { ChatThreadItem, PrivacyInspectorMetadata, UploadedDoc } from "../types";
import { DEMO_PROMPTS } from "../mockData";
import { VaultBar } from "./VaultBar";

interface ChatPaneProps {
  messages: ChatThreadItem[];
  docs: UploadedDoc[];
  loading: boolean;
  uploading: boolean;
  selectedMessageId: string | null;
  onSelectMessage: (id: string) => void;
  onSendPrompt: (prompt: string) => void;
  onUploadFiles: (files: FileList) => void;
}

interface SpeechRecognitionEventLike {
  results: {
    [index: number]: {
      [index: number]: { transcript: string };
    };
  };
}

interface SpeechRecognitionLike {
  lang: string;
  interimResults: boolean;
  maxAlternatives: number;
  start: () => void;
  stop: () => void;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
}

function RoutePill({ inspector }: { inspector: PrivacyInspectorMetadata }) {
  const route = inspector.kev_decision.route;
  if (route === "LOCAL_ONLY") {
    return (
      <span className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
        100% LOCAL AMD
      </span>
    );
  }
  if (route === "CLOUD_FAST") {
    return (
      <span className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-semibold bg-sky-500/15 text-sky-300 border border-sky-500/30">
        CLOUD FAST
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-semibold bg-violet-500/15 text-violet-300 border border-violet-500/30">
      CLOUD HEAVY
    </span>
  );
}

export function ChatPane({
  messages,
  docs,
  loading,
  uploading,
  selectedMessageId,
  onSelectMessage,
  onSendPrompt,
  onUploadFiles,
}: ChatPaneProps) {
  const [input, setInput] = useState("");
  const [listening, setListening] = useState(false);
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const handleSubmit = () => {
    const trimmed = input.trim();
    if (!trimmed || loading) return;
    setInput("");
    onSendPrompt(trimmed);
  };

  const toggleVoiceInput = () => {
    if (listening && recognitionRef.current) {
      recognitionRef.current.stop();
      setListening(false);
      return;
    }

    const win = window as unknown as {
      SpeechRecognition?: new () => SpeechRecognitionLike;
      webkitSpeechRecognition?: new () => SpeechRecognitionLike;
    };
    const SpeechRec = win.SpeechRecognition || win.webkitSpeechRecognition;
    if (!SpeechRec) {
      return;
    }

    const recognition = new SpeechRec();
    recognition.lang = "en-US";
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;
    recognition.onresult = (event) => {
      const transcript = event.results?.[0]?.[0]?.transcript;
      if (transcript) {
        setInput((prev) => (prev ? `${prev} ${transcript}` : transcript));
      }
    };
    recognition.onerror = () => setListening(false);
    recognition.onend = () => setListening(false);

    recognitionRef.current = recognition;
    setListening(true);
    recognition.start();
  };

  return (
    <section className="w-[55%] h-full flex flex-col border-r border-zinc-800 bg-zinc-950 min-w-0">
      {/* Local Document Vault Bar */}
      <VaultBar docs={docs} uploading={uploading} onUploadFiles={onUploadFiles} />

      {/* Scrollable Chat Thread */}
      <div className="flex-1 overflow-y-auto px-4 py-3 space-y-3">
        {messages.length === 0 && (
          <div className="h-full flex flex-col items-center justify-center text-center px-6 py-8">
            <div className="h-11 w-11 rounded-xl bg-emerald-500/10 border border-emerald-500/25 flex items-center justify-center mb-3">
              <Shield className="w-5 h-5 text-emerald-400" />
            </div>
            <h2 className="text-sm font-semibold text-zinc-100">
              Private Local-First AI Workspace
            </h2>
            <p className="mt-1 text-xs text-zinc-400 max-w-md leading-relaxed">
              Drop a confidential PDF above or pick one of the 3 stage demo prompts below.
              Selective MCP retrieves only relevant local context, and PII never leaves your AMD laptop.
            </p>
          </div>
        )}

        {messages.map((msg) => {
          const isUser = msg.role === "user";
          const isSelected = !isUser && msg.id === selectedMessageId;
          const inspector = msg.inspector;

          return (
            <div
              key={msg.id}
              className={`flex gap-2.5 ${isUser ? "justify-end" : "justify-start"}`}
            >
              {!isUser && (
                <div className="h-7 w-7 rounded-lg bg-zinc-900 border border-zinc-800 flex items-center justify-center shrink-0 mt-0.5">
                  <Bot className="w-3.5 h-3.5 text-emerald-400" />
                </div>
              )}

              <div
                onClick={() => {
                  if (!isUser && inspector) onSelectMessage(msg.id);
                }}
                className={`max-w-[85%] rounded-xl px-3.5 py-2.5 text-[13px] leading-relaxed ${
                  isUser
                    ? "bg-zinc-800/90 text-zinc-100 border border-zinc-700/70"
                    : `bg-zinc-900 text-zinc-200 border transition-colors ${
                        inspector ? "cursor-pointer" : ""
                      } ${
                        isSelected
                          ? "border-emerald-500/50 ring-1 ring-emerald-500/20"
                          : "border-zinc-800 hover:border-zinc-700"
                      }`
                }`}
              >
                <div className="whitespace-pre-wrap break-words">{msg.content}</div>

                {/* Compact Assistant Metadata Footer */}
                {!isUser && inspector && (
                  <div className="mt-2.5 pt-2 border-t border-zinc-800/90 flex items-center flex-wrap gap-1.5 text-[10px] text-zinc-400">
                    <RoutePill inspector={inspector} />
                    <span>•</span>
                    <span className="font-mono text-zinc-300">
                      MCP:{" "}
                      {inspector.selected_mcp_tools.length > 0
                        ? inspector.selected_mcp_tools.join(", ")
                        : "none"}
                    </span>
                    <span>•</span>
                    <span className="text-emerald-400 font-medium">
                      {inspector.token_reduction_pct.toFixed(0)}% tokens saved
                    </span>
                    <span>•</span>
                    <span className="font-mono text-zinc-400">
                      {inspector.latency_breakdown_ms.total}ms
                    </span>
                  </div>
                )}
              </div>

              {isUser && (
                <div className="h-7 w-7 rounded-lg bg-zinc-800 border border-zinc-700 flex items-center justify-center shrink-0 mt-0.5">
                  <User className="w-3.5 h-3.5 text-zinc-300" />
                </div>
              )}
            </div>
          );
        })}

        {loading && (
          <div className="flex items-center gap-2.5">
            <div className="h-7 w-7 rounded-lg bg-zinc-900 border border-zinc-800 flex items-center justify-center shrink-0">
              <Loader2 className="w-3.5 h-3.5 animate-spin text-emerald-400" />
            </div>
            <div className="rounded-xl bg-zinc-900 border border-zinc-800 px-3.5 py-2 text-xs text-zinc-400">
              Running 5-Step Sandwich Air-Gap (Selective MCP → Route → Scrub → Synthesize)...
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Quick Demo Chips + Input Bar */}
      <div className="shrink-0 border-t border-zinc-800 bg-zinc-950 px-3.5 py-2.5 space-y-2">
        {/* 3 One-Click Stage Demo Chips */}
        <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
          <span className="inline-flex items-center gap-1 text-[10px] font-medium text-zinc-500 uppercase tracking-wider shrink-0 mr-0.5">
            <Zap className="w-3 h-3 text-emerald-400" />
            Demo:
          </span>
          {DEMO_PROMPTS.map((chip) => (
            <button
              key={chip.id}
              type="button"
              disabled={loading}
              onClick={() => onSendPrompt(chip.prompt)}
              className={`shrink-0 rounded-full border px-2.5 py-1 text-[11px] font-medium transition-colors disabled:opacity-50 ${
                chip.lane === "CLOUD_HEAVY"
                  ? "border-violet-500/30 bg-violet-500/10 text-violet-300 hover:bg-violet-500/20"
                  : "border-emerald-500/30 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20"
              }`}
              title={chip.prompt}
            >
              {chip.label}
            </button>
          ))}
        </div>

        {/* Input Row */}
        <div className="flex items-end gap-2">
          <textarea
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit();
              }
            }}
            placeholder="Ask privately about your local docs, or test heavy reasoning..."
            className="flex-1 resize-none rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-emerald-500/50 max-h-24"
          />

          <button
            type="button"
            onClick={toggleVoiceInput}
            title="Push-to-Talk Voice Input (Browser SpeechRecognition)"
            className={`h-9 w-9 shrink-0 rounded-lg border flex items-center justify-center transition-colors ${
              listening
                ? "border-rose-500/50 bg-rose-500/20 text-rose-300 animate-pulse"
                : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200 hover:border-zinc-700"
            }`}
          >
            {listening ? <MicOff className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
          </button>

          <button
            type="button"
            disabled={loading || !input.trim()}
            onClick={handleSubmit}
            className="h-9 px-3.5 shrink-0 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-zinc-950 font-semibold text-xs inline-flex items-center gap-1.5 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
          >
            <Send className="w-3.5 h-3.5" />
            <span>Send</span>
          </button>
        </div>
      </div>
    </section>
  );
}
