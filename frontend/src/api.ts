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
