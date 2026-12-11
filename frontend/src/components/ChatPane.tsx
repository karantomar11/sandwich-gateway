import { useEffect, useRef, useState } from "react";
import { ArrowUp, Cloud, Laptop, Mic, MicOff, ShieldCheck } from "lucide-react";
import type { ChatThreadItem, UploadedDoc } from "../types";
import { DEMO_PROMPTS } from "../mockData";
import { LaneChip, LANES, LogoTile, formatMs } from "../lib/brand";
import { Markdown } from "../lib/markdown";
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

// Friendlier names for the built-in demo prompts (ids come from mockData.ts)
const DEMO_LABELS: Record<string, string> = {
  email: "Draft a follow-up email",
  summary: "Summarize the risks in my PDF",
  ml_arch: "Design a training pipeline",
};

function MakingSandwich() {
  return (
    <div className="flex items-center gap-3 animate-rise">
      <div className="h-9 w-9 rounded-[11px] bg-lime flex flex-col items-center justify-center gap-[3px]">
        <span className="h-[4px] w-5 rounded-sm bg-forest animate-stack" />
        <span className="h-[2.5px] w-3.5 rounded-sm bg-forest animate-stack" style={{ animationDelay: "0.15s" }} />
        <span className="h-[4px] w-5 rounded-sm bg-forest animate-stack" style={{ animationDelay: "0.3s" }} />
      </div>
      <div className="text-[13px] text-ink-soft">
        <span className="font-semibold text-ink">Making the sandwich…</span> route, filter, compress
      </div>
    </div>
  );
}

const PROMISES = [
  { icon: Laptop, label: "Easy tasks", value: "On device" },
  { icon: ShieldCheck, label: "Private details", value: "Stay here" },
  { icon: Cloud, label: "Hard tasks", value: "Compressed" },
];

function EmptyHero() {
  return (
    <div className="relative flex-1 min-h-[360px] rounded-[24px] bg-lime p-8 flex flex-col justify-end overflow-hidden animate-rise">
      {/* Floating frosted tiles, like a phone widget */}
      <div className="glass absolute right-6 top-6 grid grid-cols-3 gap-2 p-2">
        {PROMISES.map(({ icon: Icon, label, value }) => (
          <div key={label} className="w-[104px] rounded-[14px] bg-lime/90 px-3 py-3 text-center">
            <Icon className="mx-auto h-5 w-5 text-forest" strokeWidth={2.25} />
            <div className="mt-1.5 text-[11px] text-forest-deep/70">{label}</div>
            <div className="mt-0.5 text-[13.5px] font-semibold text-forest-deep">{value}</div>
          </div>
        ))}
      </div>

      <h2 className="headline text-[54px]">
        Easy work
        <br />
        stays here.
        <br />
        <span className="text-forest">The cloud gets</span>
        <br />
        <span className="text-forest">only what matters.</span>
      </h2>
      <p className="mt-5 max-w-[470px] text-[14px] leading-relaxed text-forest-deep/80">
        Ask anything. A small model on this laptop decides if it can answer by itself. If it
        can't, it keeps only the relevant parts, compresses them and removes your private
        details, so the cloud sees a fraction of the tokens.
      </p>
    </div>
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
    <section
      className="card w-[56%] h-full flex flex-col min-w-0 overflow-hidden animate-rise"
      style={{ animationDelay: "80ms" }}
    >
      <VaultBar docs={docs} uploading={uploading} onUploadFiles={onUploadFiles} />

      {/* Thread */}
      <div className="flex-1 overflow-y-auto px-6 py-5 flex flex-col gap-6">
        {messages.length === 0 && <EmptyHero />}

        {messages.map((msg) => {
          const isUser = msg.role === "user";
          const isSelected = !isUser && msg.id === selectedMessageId;
          const inspector = msg.inspector;

          if (isUser) {
            return (
              <div key={msg.id} className="flex justify-end animate-rise">
                <div className="max-w-[78%] rounded-[20px] rounded-br-md bg-mist px-4 py-3 text-[14px] leading-relaxed text-ink whitespace-pre-wrap break-words">
                  {msg.content}
                </div>
              </div>
            );
          }

          return (
            <div key={msg.id} className="flex gap-3 animate-rise">
              <LogoTile size={36} />
              <div
                role={inspector ? "button" : undefined}
                tabIndex={inspector ? 0 : undefined}
                onClick={() => {
                  if (inspector) onSelectMessage(msg.id);
                }}
                onKeyDown={(e) => {
                  if (inspector && (e.key === "Enter" || e.key === " ")) {
                    e.preventDefault();
                    onSelectMessage(msg.id);
                  }
                }}
                className={`min-w-0 flex-1 rounded-[20px] border px-4 py-3 text-[14px] leading-relaxed text-ink transition-all ${
                  inspector ? "cursor-pointer" : ""
                } ${
                  isSelected
                    ? "border-forest/25 bg-lime-pale/60 ring-2 ring-lime"
                    : "border-transparent hover:border-line hover:bg-mist/50"
                }`}
              >
                <div className="break-words">
                  <Markdown text={msg.content} />
                </div>

                {inspector && (
                  <div className="mt-3 flex items-center flex-wrap gap-2 text-[12.5px] text-ink-soft">
                    <LaneChip route={inspector.kev_decision.route} />
                    <span className="font-medium text-ink">
                      {LANES[inspector.kev_decision.route].isCloud
                        ? `${Math.round(inspector.token_reduction_pct)}% fewer cloud tokens`
                        : "0 tokens to the cloud"}
                    </span>
                    <span className="text-ink-faint">·</span>
                    <span className="text-[12px] text-ink-faint">
                      {formatMs(inspector.latency_breakdown_ms.total)}
                    </span>
                  </div>
                )}
              </div>
            </div>
          );
        })}

        {loading && <MakingSandwich />}
        <div ref={bottomRef} />
      </div>

      {/* Demo prompts + composer */}
      <div className="shrink-0 px-5 pb-5 pt-2 space-y-3">
        <div className="flex items-center gap-2 overflow-x-auto pb-1">
          <span className="shrink-0 mr-1 text-[12.5px] font-semibold text-ink">Try</span>
          {DEMO_PROMPTS.map((chip) => (
            <button
              key={chip.id}
              type="button"
              disabled={loading}
              onClick={() => onSendPrompt(chip.prompt)}
              title={chip.prompt}
              className="pill shrink-0 transition-colors hover:bg-mist disabled:opacity-50"
            >
              <span className={`h-2 w-2 rounded-full ${LANES[chip.lane].dot}`} />
              <span>{DEMO_LABELS[chip.id] ?? chip.label}</span>
            </button>
          ))}
        </div>

        <div className="flex items-end gap-2.5">
          <div className="flex-1 rounded-[16px] border border-line bg-paper px-4 py-3 transition-shadow focus-within:border-forest/40 focus-within:ring-4 focus-within:ring-lime/50">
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
              placeholder="Send a message… easy tasks never leave this laptop"
              aria-label="Message"
              className="block w-full resize-none bg-transparent text-[14px] leading-6 text-ink placeholder:text-ink-faint focus:outline-none max-h-28"
            />
          </div>

          <button
            type="button"
            onClick={toggleVoiceInput}
            title="Dictate (browser speech recognition)"
            aria-label={listening ? "Stop dictation" : "Dictate"}
            className={`h-12 w-12 shrink-0 rounded-[16px] flex items-center justify-center transition-colors ${
              listening ? "bg-forest text-lime animate-pulse" : "border border-line bg-paper text-ink hover:bg-mist"
            }`}
          >
            {listening ? <MicOff className="w-[18px] h-[18px]" /> : <Mic className="w-[18px] h-[18px]" />}
          </button>

          <button
            type="button"
            disabled={loading || !input.trim()}
            onClick={handleSubmit}
            className="h-12 shrink-0 rounded-[16px] bg-lime px-5 text-[14px] font-semibold text-forest-deep inline-flex items-center gap-2 transition-all hover:bg-lime-deep active:scale-[0.97] disabled:opacity-40 disabled:cursor-not-allowed"
          >
            <span>Send</span>
            <ArrowUp className="w-4 h-4" />
          </button>
        </div>
      </div>
    </section>
  );
}
