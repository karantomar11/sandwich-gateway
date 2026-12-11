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
  useLocalDocs = true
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
    }),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || `Chat completion failed (${res.status})`);
  }
  return res.json();
}
