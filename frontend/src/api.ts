import type {
  ChatCompletionResponse,
  HealthStatus,
  TelemetrySnapshot,
  UploadedDoc,
} from "./types";

export const API_BASE_URL = (
  import.meta.env.VITE_API_URL || "http://localhost:8000"
).replace(/\/$/, "");

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE_URL}/health`);
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function fetchTelemetry(): Promise<TelemetrySnapshot> {
  const res = await fetch(`${API_BASE_URL}/telemetry`);
  if (!res.ok) throw new Error(`Telemetry failed (${res.status})`);
  return res.json();
}

export async function uploadLocalDoc(file: File): Promise<UploadedDoc> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE_URL}/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || `Upload failed (${res.status})`);
  }
  return res.json();
}

export async function sendChatCompletion(
  messages: Array<{ role: string; content: string }>,
  useLocalDocs = true,
  forceLocalFallback = false
): Promise<ChatCompletionResponse> {
  const res = await fetch(`${API_BASE_URL}/v1/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: "vpn-of-intelligence",
      messages,
      temperature: 0.2,
      max_tokens: 1024,
      use_local_docs: useLocalDocs,
      force_local_fallback: forceLocalFallback,
    }),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || `Chat completion failed (${res.status})`);
  }
  return res.json();
}

export interface StreamStageEvent {
  stage: "routing" | "decomposing" | "running_local" | "running_cloud" | "rehydrating" | string;
  detail?: string;
}

export interface StreamCallbacks {
  onStage?: (ev: StreamStageEvent) => void;
  onToken?: (delta: string) => void;
  onError?: (err: { error: string; diagnostic?: string }) => void;
  onDone?: (response: ChatCompletionResponse) => void;
}

export async function streamChatCompletion(
  messages: Array<{ role: string; content: string }>,
  options: {
    useLocalDocs?: boolean;
    forceLocalFallback?: boolean;
    signal?: AbortSignal;
  },
  callbacks: StreamCallbacks
): Promise<ChatCompletionResponse | null> {
  const res = await fetch(`${API_BASE_URL}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: "vpn-of-intelligence",
      messages,
      temperature: 0.2,
      max_tokens: 1024,
      use_local_docs: options.useLocalDocs ?? true,
      force_local_fallback: options.forceLocalFallback ?? false,
    }),
    signal: options.signal,
  });

  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || `Chat stream failed (${res.status})`);
  }
  if (!res.body) {
    throw new Error("Streaming response body missing");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResponse: ChatCompletionResponse | null = null;

  const dispatchBlock = (rawBlock: string) => {
    const lines = rawBlock.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of lines) {
      if (!line || line.startsWith(":")) continue;
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    const rawData = dataLines.join("\n");
    try {
      const parsed = JSON.parse(rawData);
      if (eventName === "stage") {
        callbacks.onStage?.(parsed as StreamStageEvent);
      } else if (eventName === "token" && typeof parsed.delta === "string") {
        callbacks.onToken?.(parsed.delta);
      } else if (eventName === "error") {
        callbacks.onError?.(parsed);
      } else if (eventName === "done") {
        finalResponse = parsed as ChatCompletionResponse;
        callbacks.onDone?.(finalResponse);
      }
    } catch {
      // Ignore malformed chunk
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() ?? "";
      for (const block of blocks) {
        if (block.trim()) dispatchBlock(block);
      }
    }
    if (buffer.trim()) {
      dispatchBlock(buffer);
    }
  } finally {
    reader.releaseLock();
  }

  return finalResponse;
}

export interface TranscriptionResult {
  text: string;
  engine: string;
  latency_ms: number;
}

export async function transcribeAudioBlob(blob: Blob): Promise<TranscriptionResult> {
  const ext = blob.type.includes("mp4") ? "m4a" : blob.type.includes("ogg") ? "ogg" : "webm";
  const form = new FormData();
  form.append("file", blob, `voice.${ext}`);
  const res = await fetch(`${API_BASE_URL}/v1/audio/transcriptions`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = new Error(`Whisper STT unavailable (${res.status})`);
    (err as Error & { status?: number }).status = res.status;
    throw err;
  }
  return res.json();
}

export async function synthesizeLocalSpeech(text: string, timeoutMs = 15000): Promise<Blob> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${API_BASE_URL}/v1/audio/speech`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input: text, speed: 1.0 }),
      signal: controller.signal,
    });
    if (!res.ok) {
      throw new Error(`Local TTS unavailable (${res.status})`);
    }
    const blob = await res.blob();
    if (blob.size < 100) {
      throw new Error("Local TTS returned empty audio");
    }
    return blob;
  } finally {
    window.clearTimeout(timer);
  }
}
