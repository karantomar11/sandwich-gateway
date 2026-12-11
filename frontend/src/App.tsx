import { useEffect, useState } from "react";
import {
  fetchHealth,
  fetchTelemetry,
  sendChatCompletion,
  uploadLocalDoc,
} from "./api";
import {
  buildMockResponse,
  generateMockTelemetry,
  INITIAL_MOCK_DOCS,
} from "./mockData";
import type {
  ChatThreadItem,
  HealthStatus,
  PrivacyInspectorMetadata,
  TelemetrySnapshot,
  UploadedDoc,
} from "./types";
import { Header } from "./components/Header";
import { ChatPane } from "./components/ChatPane";
import { InspectorPane } from "./components/InspectorPane";

export default function App() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [backendOnline, setBackendOnline] = useState(false);
  const [mockMode, setMockMode] = useState(false);

  const [docs, setDocs] = useState<UploadedDoc[]>([]);
  const [uploading, setUploading] = useState(false);

  const [messages, setMessages] = useState<ChatThreadItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [selectedMessageId, setSelectedMessageId] = useState<string | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);

  // Poll /health every 5s
  useEffect(() => {
    let active = true;
    const pollHealth = async () => {
      try {
        const data = await fetchHealth();
        if (active) {
          setHealth(data);
          setBackendOnline(true);
        }
      } catch {
        if (active) {
          setBackendOnline(false);
        }
      }
    };
    pollHealth();
    const id = window.setInterval(pollHealth, 5000);
    return () => {
      active = false;
      window.clearInterval(id);
    };
  }, []);

  // Poll /telemetry every 2s (or simulate AMD 16-core telemetry in Mock Mode)
  useEffect(() => {
    let active = true;
    const pollTelemetry = async () => {
      if (mockMode) {
        if (active) setTelemetry(generateMockTelemetry());
        return;
      }
      try {
        const snap = await fetchTelemetry();
        if (active) setTelemetry(snap);
      } catch {
        if (active) setTelemetry(generateMockTelemetry());
      }
    };
    pollTelemetry();
    const id = window.setInterval(pollTelemetry, 2000);
    return () => {
      active = false;
      window.clearInterval(id);
    };
  }, [mockMode]);

  const handleToggleMockMode = () => {
    setMockMode((prev) => {
      const next = !prev;
      if (next && docs.length === 0) {
        setDocs(INITIAL_MOCK_DOCS);
      }
      return next;
    });
  };

  const handleUploadFiles = async (fileList: FileList) => {
    setUploading(true);
    try {
      for (const file of Array.from(fileList)) {
        if (mockMode || !backendOnline) {
          const estTokens = Math.max(350, Math.round(file.size / 4));
          setDocs((prev) => [
            ...prev,
            {
              filename: file.name,
              chunks_indexed: Math.max(1, Math.ceil(estTokens / 400)),
              total_local_tokens: estTokens,
              status: "indexed_locally",
            },
          ]);
        } else {
          const uploaded = await uploadLocalDoc(file);
          setDocs((prev) => [...prev, uploaded]);
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Upload failed";
      setMessages((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          role: "assistant",
          content: `Document upload error: ${msg}`,
          timestamp: new Date().toLocaleTimeString(),
        },
      ]);
    } finally {
      setUploading(false);
    }
  };

  const handleSendPrompt = async (prompt: string) => {
    const userItem: ChatThreadItem = {
      id: `user-${Date.now()}`,
      role: "user",
      content: prompt,
      timestamp: new Date().toLocaleTimeString(),
    };
    const nextHistory = [...messages, userItem];
    setMessages(nextHistory);
    setLoading(true);

    try {
      let response;
      if (mockMode) {
        await new Promise((r) => setTimeout(r, 420));
        response = buildMockResponse(prompt, docs);
      } else {
        const apiMessages = nextHistory.map((m) => ({
          role: m.role,
          content: m.content,
        }));
        response = await sendChatCompletion(apiMessages, true);
      }

      const assistantText =
        response.choices?.[0]?.message?.content || "No response generated.";
      const assistantItem: ChatThreadItem = {
        id: response.id || `asst-${Date.now()}`,
        role: "assistant",
        content: assistantText,
        timestamp: new Date().toLocaleTimeString(),
        inspector: response.privacy_inspector,
      };
      setMessages((prev) => [...prev, assistantItem]);
      setSelectedMessageId(assistantItem.id);
    } catch (err) {
      const errMsg = err instanceof Error ? err.message : "Unknown error";
      setMessages((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          role: "assistant",
          content:
            `Gateway request failed (${errMsg}).\n\n` +
            `Tip: Start the backend with \`uvicorn main:app --port 8000\`, or toggle **Mock Mode: ON** in the top-right header to run the 3 demo scenarios immediately.`,
          timestamp: new Date().toLocaleTimeString(),
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const activeInspector: PrivacyInspectorMetadata | null =
    messages.find((m) => m.id === selectedMessageId)?.inspector ||
    [...messages].reverse().find((m) => m.inspector)?.inspector ||
    null;

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-zinc-950 text-zinc-100">
      <Header
        health={health}
        backendOnline={backendOnline}
        mockMode={mockMode}
        onToggleMockMode={handleToggleMockMode}
      />
      <main className="flex-1 flex min-h-0 overflow-hidden">
        <ChatPane
          messages={messages}
          docs={docs}
          loading={loading}
          uploading={uploading}
          selectedMessageId={selectedMessageId}
          onSelectMessage={setSelectedMessageId}
          onSendPrompt={handleSendPrompt}
          onUploadFiles={handleUploadFiles}
        />
        <InspectorPane inspector={activeInspector} telemetry={telemetry} />
      </main>
    </div>
  );
}
