import { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  Cloud,
  Laptop,
  Loader2,
  Mic,
  MicOff,
  ShieldCheck,
  Square,
  Volume2,
  VolumeX,
} from "lucide-react";
import type { ChatThreadItem, UploadedDoc } from "../types";
import { DEMO_PROMPTS } from "../mockData";
import { synthesizeLocalSpeech, transcribeAudioBlob } from "../api";
import { LaneChip, LANES, LogoTile, formatMs } from "../lib/brand";
import { Markdown } from "../lib/markdown";
import { VaultBar } from "./VaultBar";

interface ChatPaneProps {
  messages: ChatThreadItem[];
  docs: UploadedDoc[];
  loading: boolean;
  activeStage?: { stage: string; detail?: string } | null;
  uploading: boolean;
  selectedMessageId: string | null;
  onSelectMessage: (id: string) => void;
  onSendPrompt: (prompt: string, forceLocalFallback?: boolean) => void;
  onStopGeneration?: () => void;
  onUploadFiles: (files: FileList) => void;
}

interface SpeechRecognitionResultLike {
  isFinal?: boolean;
  0?: { transcript: string };
}

interface SpeechRecognitionEventLike {
  results: {
    length: number;
    [index: number]: SpeechRecognitionResultLike;
  };
}

interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives: number;
  start: () => void;
  stop: () => void;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
}

const DEMO_LABELS: Record<string, string> = {
  email: "Draft a follow-up email",
  summary: "Summarize the risks in my PDF",
  ml_arch: "Design a training pipeline",
};

const STAGE_LABELS: Record<string, string> = {
  routing: "Routing",
  decomposing: "Decomposing",
  running_local: "Local LLM",
  running_cloud: "Cloud Reasoning",
  rehydrating: "Re-hydrating",
};

function MakingSandwich({ activeStage }: { activeStage?: { stage: string; detail?: string } | null }) {
  const badge = activeStage?.stage ? STAGE_LABELS[activeStage.stage] || activeStage.stage : "Working";
  return (
    <div className="flex items-center gap-3 animate-rise">
      <div className="h-9 w-9 rounded-[11px] bg-lime flex flex-col items-center justify-center gap-[3px]">
        <span className="h-[4px] w-5 rounded-sm bg-forest animate-stack" />
        <span className="h-[2.5px] w-3.5 rounded-sm bg-forest animate-stack" style={{ animationDelay: "0.15s" }} />
        <span className="h-[4px] w-5 rounded-sm bg-forest animate-stack" style={{ animationDelay: "0.3s" }} />
      </div>
      <div className="flex items-center gap-2 text-[13px] text-ink-soft">
        <span className="rounded-full bg-forest text-lime px-2.5 py-0.5 text-[11px] font-semibold">
          {badge}
        </span>
        <span>{activeStage?.detail || "route, filter, compress"}</span>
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

function stripMarkdownForBrowserSpeech(text: string): string {
  return text
    .replace(/```[\s\S]*?```/g, " code block. ")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/[*#_~]+/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function splitSpeechChunks(text: string, maxChars = 175): string[] {
  const clean = stripMarkdownForBrowserSpeech(text)
    // Insert a space when scraped markdown headings/lists touch punctuation (e.g. "patterns.1.")
    .replace(/([.!?])([A-Z0-9])/g, "$1 $2");
  if (!clean) return [];

  const rawSentences = clean.split(/(?<=[.!?])\s+/).filter(Boolean);
  const chunks: string[] = [];

  for (const sentence of rawSentences) {
    if (sentence.length <= maxChars) {
      if (chunks.length > 0 && chunks[chunks.length - 1].length + sentence.length + 1 <= maxChars) {
        chunks[chunks.length - 1] = `${chunks[chunks.length - 1]} ${sentence}`;
      } else {
        chunks.push(sentence);
      }
      continue;
    }
    // Hard-wrap long run-on sentences on word boundaries so Chrome speechSynthesis never hangs
    let current = "";
    for (const word of sentence.split(/\s+/)) {
      if (current && current.length + word.length + 1 > maxChars) {
        chunks.push(current.trim());
        current = word;
      } else {
        current = current ? `${current} ${word}` : word;
      }
    }
    if (current.trim()) chunks.push(current.trim());
  }

  return chunks.slice(0, 16);
}

function pickBestNaturalBrowserVoice(): SpeechSynthesisVoice | null {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return null;
  const voices = window.speechSynthesis.getVoices();
  if (!voices.length) return null;
  const preferred = [
    "Google US English",
    "Samantha",
    "Ava (Enhanced)",
    "Ava",
    "Zoe",
    "Allison",
    "Natural",
    "Enhanced",
    "Microsoft Aria",
    "Microsoft Jenny",
  ];
  for (const name of preferred) {
    const match = voices.find((v) => v.name.includes(name) && v.lang.toLowerCase().startsWith("en"));
    if (match) return match;
  }
  return voices.find((v) => v.lang.toLowerCase().startsWith("en")) || voices[0] || null;
}

export function ChatPane({
  messages,
  docs,
  loading,
  activeStage,
  uploading,
  selectedMessageId,
  onSelectMessage,
  onSendPrompt,
  onStopGeneration,
  onUploadFiles,
}: ChatPaneProps) {
  const [input, setInput] = useState("");
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [voiceNote, setVoiceNote] = useState<string | null>(null);
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [speakingMessageId, setSpeakingMessageId] = useState<string | null>(null);
  const [loadingAudioId, setLoadingAudioId] = useState<string | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const baseInputRef = useRef<string>("");
  const whisperAvailableRef = useRef<boolean>(true);
  const audioPlayerRef = useRef<HTMLAudioElement | null>(null);
  const activeUtteranceRef = useRef<SpeechSynthesisUtterance | null>(null);
  const speechSessionRef = useRef<number>(0);
  const lastAutoSpokenIdRef = useRef<string | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  // Live recording seconds counter
  useEffect(() => {
    if (!recording) {
      setRecordSeconds(0);
      return;
    }
    const id = window.setInterval(() => setRecordSeconds((s) => s + 1), 1000);
    return () => window.clearInterval(id);
  }, [recording]);

  // Clean up audio & mic streams on unmount
  useEffect(() => {
    return () => {
      if (audioPlayerRef.current) {
        audioPlayerRef.current.pause();
      }
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
      mediaStreamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  const stopSpeaking = useCallback(() => {
    speechSessionRef.current += 1;
    if (audioPlayerRef.current) {
      audioPlayerRef.current.pause();
      audioPlayerRef.current = null;
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setSpeakingMessageId(null);
    setLoadingAudioId(null);
  }, []);

  const speakWithBrowserFallback = useCallback((msgId: string, text: string) => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
      setSpeakingMessageId(null);
      setLoadingAudioId(null);
      return;
    }
    const chunks = splitSpeechChunks(text, 175);
    if (chunks.length === 0) {
      setSpeakingMessageId(null);
      setLoadingAudioId(null);
      return;
    }

    const sessionId = speechSessionRef.current;
    window.speechSynthesis.cancel();
    setLoadingAudioId(null);
    setSpeakingMessageId(msgId);

    const bestVoice = pickBestNaturalBrowserVoice();

    const speakNext = (idx: number) => {
      if (speechSessionRef.current !== sessionId || idx >= chunks.length) {
        if (speechSessionRef.current === sessionId) {
          activeUtteranceRef.current = null;
          setSpeakingMessageId(null);
        }
        return;
      }
      const utter = new SpeechSynthesisUtterance(chunks[idx]);
      if (bestVoice) utter.voice = bestVoice;
      utter.rate = 1.04;
      utter.onend = () => speakNext(idx + 1);
      utter.onerror = () => {
        if (speechSessionRef.current === sessionId) {
          activeUtteranceRef.current = null;
          setSpeakingMessageId(null);
        }
      };
      // Keep reference alive so Chrome GC never drops onend mid-sentence
      activeUtteranceRef.current = utter;
      window.speechSynthesis.speak(utter);
    };

    // 60ms delay after cancel() avoids Chrome macOS silent-drop bug
    window.setTimeout(() => speakNext(0), 60);
  }, []);

  const speakMessage = useCallback(
    async (msgId: string, text: string) => {
      if (speakingMessageId === msgId || loadingAudioId === msgId) {
        stopSpeaking();
        return;
      }
      stopSpeaking();
      const sessionId = speechSessionRef.current;
      const chunks = splitSpeechChunks(text, 190);
      if (chunks.length === 0) return;

      setLoadingAudioId(msgId);

      // Chunked local TTS: synthesize short 1-2 sentence chunks with 4.5s timeout on chunk 1
      // and prefetch chunk i+1 while chunk i plays so audio starts in <1s instead of hanging!
      try {
        let nextPromise: Promise<Blob> | null = synthesizeLocalSpeech(chunks[0], 4500);

        for (let i = 0; i < chunks.length; i++) {
          if (speechSessionRef.current !== sessionId) return;
          const blob = await nextPromise!;
          if (speechSessionRef.current !== sessionId) return;

          // Prefetch next chunk in background while current chunk plays
          nextPromise =
            i + 1 < chunks.length ? synthesizeLocalSpeech(chunks[i + 1], 8000) : null;

          const url = URL.createObjectURL(blob);
          const audio = new Audio(url);
          audioPlayerRef.current = audio;
          setLoadingAudioId(null);
          setSpeakingMessageId(msgId);

          await new Promise<void>((resolve, reject) => {
            audio.onended = () => {
              URL.revokeObjectURL(url);
              resolve();
            };
            audio.onerror = () => {
              URL.revokeObjectURL(url);
              reject(new Error("Audio playback error"));
            };
            audio.play().catch((err) => {
              URL.revokeObjectURL(url);
              reject(err);
            });
          });
        }

        if (speechSessionRef.current === sessionId) {
          audioPlayerRef.current = null;
          setSpeakingMessageId(null);
          setLoadingAudioId(null);
        }
        return;
      } catch {
        audioPlayerRef.current = null;
      }

      // Instant fallback to natural browser voice if backend TTS is slow/unavailable
      if (speechSessionRef.current === sessionId) {
        speakWithBrowserFallback(msgId, text);
      }
    },
    [loadingAudioId, speakingMessageId, speakWithBrowserFallback, stopSpeaking]
  );

  // Auto-read latest assistant reply when Auto-speak is ON
  useEffect(() => {
    if (!autoSpeak || loading || messages.length === 0) return;
    const latest = messages[messages.length - 1];
    if (latest.role === "assistant" && latest.id !== lastAutoSpokenIdRef.current) {
      lastAutoSpokenIdRef.current = latest.id;
      void speakMessage(latest.id, latest.content);
    }
  }, [autoSpeak, loading, messages, speakMessage]);

  const handleSubmit = () => {
    const trimmed = input.trim();
    if (!trimmed || loading) return;
    setInput("");
    setVoiceNote(null);
    onSendPrompt(trimmed);
  };

  // Fixed browser SpeechRecognition fallback (ZERO repeated/duplicated phrases)
  const startBrowserSpeechFallback = () => {
    const win = window as unknown as {
      SpeechRecognition?: new () => SpeechRecognitionLike;
      webkitSpeechRecognition?: new () => SpeechRecognitionLike;
    };
    const SpeechRec = win.SpeechRecognition || win.webkitSpeechRecognition;
    if (!SpeechRec) {
      setVoiceNote("Voice input unavailable in this browser.");
      return;
    }

    baseInputRef.current = input.trim();
    const recognition = new SpeechRec();
    recognition.lang = "en-US";
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;

    recognition.onresult = (event) => {
      const finals: string[] = [];
      let interim = "";
      for (let i = 0; i < event.results.length; i++) {
        const res = event.results[i];
        const piece = res?.[0]?.transcript?.trim();
        if (!piece) continue;
        if (res.isFinal) {
          finals.push(piece);
        } else {
          interim = piece;
        }
      }
      const spoken = [...finals, interim].filter(Boolean).join(" ").trim();
      const prefix = baseInputRef.current;
      // Always replace from baseInputRef instead of appending — zero duplicate cascades!
      setInput(prefix ? `${prefix} ${spoken}` : spoken);
    };
    recognition.onerror = () => {
      setRecording(false);
    };
    recognition.onend = () => {
      setRecording(false);
      recognitionRef.current = null;
      setVoiceNote(null);
    };

    recognitionRef.current = recognition;
    setVoiceNote("Live dictation — speak naturally (click mic to stop)");
    setRecording(true);
    recognition.start();
  };

  const toggleVoiceInput = async () => {
    // Stop active live streaming recognition
    if (recording && recognitionRef.current) {
      recognitionRef.current.stop();
      setRecording(false);
      return;
    }

    // Stop active MediaRecorder -> send blob to local Whisper (/v1/audio/transcriptions)
    if (recording && mediaRecorderRef.current) {
      mediaRecorderRef.current.stop();
      setRecording(false);
      return;
    }

    // Instant Antigravity-style live streaming dictation (zero wait, zero duplication)
    const win = window as unknown as {
      SpeechRecognition?: new () => SpeechRecognitionLike;
      webkitSpeechRecognition?: new () => SpeechRecognitionLike;
    };
    if (win.SpeechRecognition || win.webkitSpeechRecognition) {
      startBrowserSpeechFallback();
      return;
    }

    // 100% offline Local Whisper mode (MediaRecorder -> /v1/audio/transcriptions)
    if (
      whisperAvailableRef.current &&
      typeof navigator !== "undefined" &&
      navigator.mediaDevices?.getUserMedia &&
      typeof MediaRecorder !== "undefined"
    ) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaStreamRef.current = stream;
        const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
          ? "audio/webm;codecs=opus"
          : MediaRecorder.isTypeSupported("audio/webm")
          ? "audio/webm"
          : "";
        const recorder = mimeType
          ? new MediaRecorder(stream, { mimeType })
          : new MediaRecorder(stream);

        audioChunksRef.current = [];
        recorder.ondataavailable = (ev) => {
          if (ev.data.size > 0) audioChunksRef.current.push(ev.data);
        };

        recorder.onstop = async () => {
          stream.getTracks().forEach((t) => t.stop());
          mediaStreamRef.current = null;
          mediaRecorderRef.current = null;

          const blob = new Blob(audioChunksRef.current, {
            type: recorder.mimeType || "audio/webm",
          });
          if (blob.size < 200) return;

          setTranscribing(true);
          setVoiceNote("Transcribing locally with Whisper…");
          try {
            const result = await transcribeAudioBlob(blob);
            if (result.text) {
              setInput((prev) => (prev.trim() ? `${prev.trim()} ${result.text}` : result.text));
              setVoiceNote(`Transcribed locally (${result.engine}, ${result.latency_ms}ms)`);
            } else {
              setVoiceNote("No speech detected — try speaking closer to the mic.");
            }
          } catch (err) {
            const status = (err as Error & { status?: number }).status;
            if (status === 503) {
              whisperAvailableRef.current = false;
              setVoiceNote(
                "Local Whisper not installed yet (run `pip install faster-whisper`). Click mic again to use fixed browser voice."
              );
            } else {
              setVoiceNote("Whisper server unreachable — click mic again for browser voice.");
              whisperAvailableRef.current = false;
            }
          } finally {
            setTranscribing(false);
          }
        };

        mediaRecorderRef.current = recorder;
        setVoiceNote("Recording for local Whisper… click mic to stop");
        setRecording(true);
        recorder.start();
        return;
      } catch {
        // Mic denied or unavailable; fall through to browser recognition
      }
    }

    startBrowserSpeechFallback();
  };

  const formatTimer = (sec: number) =>
    `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;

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
          const isSpeaking = speakingMessageId === msg.id;
          const isLoadingAudio = loadingAudioId === msg.id;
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

                {inspector?.cloud_timeout_error && (
                  <div
                    className="mt-3 flex items-center flex-wrap gap-2"
                    onClick={(e) => e.stopPropagation()}
                  >
                    <button
                      type="button"
                      disabled={loading}
                      onClick={() => onSendPrompt(inspector.raw_user_prompt, false)}
                      className="pill bg-forest text-lime border-forest hover:opacity-90 disabled:opacity-50"
                    >
                      Retry Cloud
                    </button>
                    <button
                      type="button"
                      disabled={loading}
                      onClick={() => onSendPrompt(inspector.raw_user_prompt, true)}
                      className="pill hover:bg-mist disabled:opacity-50"
                    >
                      Force Local Anyway
                    </button>
                  </div>
                )}

                <div className="mt-3 flex items-center justify-between flex-wrap gap-2 text-[12.5px] text-ink-soft">
                  <div className="flex items-center flex-wrap gap-2">
                    {inspector && (
                      <>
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
                      </>
                    )}
                  </div>

                  {/* Local TTS Play/Stop Button */}
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      void speakMessage(msg.id, msg.content);
                    }}
                    title={isSpeaking ? "Stop audio" : "Read aloud locally"}
                    className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11.5px] font-medium transition-colors ${
                      isSpeaking
                        ? "border-forest/40 bg-forest text-lime"
                        : "border-line bg-paper text-ink-soft hover:text-ink hover:bg-mist"
                    }`}
                  >
                    {isLoadingAudio ? (
                      <>
                        <Loader2 className="h-3 w-3 animate-spin" />
                        <span>Loading…</span>
                      </>
                    ) : isSpeaking ? (
                      <>
                        <Square className="h-3 w-3 fill-current" />
                        <span>Stop</span>
                      </>
                    ) : (
                      <>
                        <Volume2 className="h-3.5 w-3.5" />
                        <span>Listen</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
            </div>
          );
        })}

        {loading && <MakingSandwich activeStage={activeStage} />}
        <div ref={bottomRef} />
      </div>

      {/* Demo prompts + Auto-speak + composer */}
      <div className="shrink-0 px-5 pb-5 pt-2 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 overflow-x-auto pb-1 min-w-0">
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

          <button
            type="button"
            onClick={() => {
              if (autoSpeak) stopSpeaking();
              setAutoSpeak((v) => !v);
            }}
            title="Automatically speak new replies using local audio"
            className={`pill shrink-0 transition-colors ${
              autoSpeak ? "bg-forest text-lime border-forest" : "hover:bg-mist"
            }`}
          >
            {autoSpeak ? (
              <Volume2 className="h-3.5 w-3.5" />
            ) : (
              <VolumeX className="h-3.5 w-3.5 text-ink-soft" />
            )}
            <span>{autoSpeak ? "Voice Reply ON" : "Voice Reply"}</span>
          </button>
        </div>

        {voiceNote && (
          <div className="flex items-center justify-between text-[11.5px] text-ink-soft px-1">
            <span>{voiceNote}</span>
            {recording && (
              <span className="font-mono font-semibold text-forest">
                ● {formatTimer(recordSeconds)}
              </span>
            )}
          </div>
        )}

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
              placeholder="Send a message or click the mic for local Whisper voice…"
              aria-label="Message"
              className="block w-full resize-none bg-transparent text-[14px] leading-6 text-ink placeholder:text-ink-faint focus:outline-none max-h-28"
            />
          </div>

          <button
            type="button"
            disabled={transcribing}
            onClick={() => void toggleVoiceInput()}
            title={recording ? "Stop recording & transcribe" : "Speak (Local Whisper STT)"}
            aria-label={recording ? "Stop recording" : "Speak"}
            className={`h-12 w-12 shrink-0 rounded-[16px] flex items-center justify-center transition-colors disabled:opacity-60 ${
              recording
                ? "bg-forest text-lime animate-pulse"
                : "border border-line bg-paper text-ink hover:bg-mist"
            }`}
          >
            {transcribing ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : recording ? (
              <MicOff className="h-4 w-4" />
            ) : (
              <Mic className="h-4 w-4" />
            )}
          </button>

          {loading && onStopGeneration ? (
            <button
              type="button"
              onClick={onStopGeneration}
              title="Stop generation immediately"
              aria-label="Stop generation"
              className="h-12 w-12 shrink-0 rounded-[16px] bg-forest text-lime hover:opacity-90 flex items-center justify-center transition-colors"
            >
              <Square className="h-4 w-4 fill-current" />
            </button>
          ) : (
            <button
              type="button"
              disabled={loading || !input.trim()}
              onClick={handleSubmit}
              aria-label="Send message"
              className="h-12 w-12 shrink-0 rounded-[16px] bg-lime text-forest-deep hover:bg-lime-hover flex items-center justify-center transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <ArrowUp className="h-5 w-5" strokeWidth={2.5} />
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
