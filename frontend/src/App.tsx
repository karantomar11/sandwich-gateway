import { useEffect, useRef, useState } from "react";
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
import { InspectorPane, type InspectorView } from "./components/InspectorPane";
import { GPU_HISTORY_CAPACITY, type GpuSample } from "./components/UsageView";
import { entryFromResponse, totalsOf, useUsageLedger } from "./lib/usage";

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
  const [inspectorView, setInspectorView] = useState<InspectorView>("answer");

  // Token ledger (live and demo numbers are kept apart) + GPU history
  const usageScope = mockMode ? "demo" : "live";
  const usage = useUsageLedger(usageScope);
  const usageTotals = totalsOf(usage.entries);
  const [gpuHistory, setGpuHistory] = useState<GpuSample[]>([]);
  const loadingRef = useRef(false);
  const gpuPeakRef = useRef<number | null>(null);
  const demoGpuBusyUntil = useRef(0);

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

  // Poll /telemetry every 2s, every 1s while an answer is being made (or simulate it in Demo data).
  // When the gateway is offline outside Demo data there are no readings, so nothing fake is shown.
  useEffect(() => {
    let active = true;
    const pollTelemetry = async () => {
      if (mockMode) {
        const busy = loadingRef.current || Date.now() < demoGpuBusyUntil.current;
        if (active) setTelemetry(generateMockTelemetry(busy));
        return;
      }
      try {
        const snap = await fetchTelemetry();
        if (active) setTelemetry(snap);
      } catch {
        if (active) setTelemetry(null);
      }
    };
    pollTelemetry();
    const id = window.setInterval(pollTelemetry, loading ? 1000 : 2000);
    return () => {
      active = false;
      window.clearInterval(id);
    };
  }, [mockMode, loading]);

  // Every reading goes into the GPU history; while answering, keep the highest one.
  useEffect(() => {
    if (!telemetry) return;
    const util = telemetry.gpu?.util_pct ?? null;
    if (loadingRef.current && util !== null) {
      gpuPeakRef.current = Math.max(gpuPeakRef.current ?? 0, util);
    }
    setGpuHistory((prev) =>
      [...prev, { t: Date.now(), util, busy: loadingRef.current }].slice(-GPU_HISTORY_CAPACITY)
    );
  }, [telemetry]);

  useEffect(() => {
    setGpuHistory([]);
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

  const handleSendPrompt = async (prompt: string, forceLocalFallback = false) => {
    const userItem: ChatThreadItem = {
      id: `user-${Date.now()}`,
      role: "user",
      content: prompt,
      timestamp: new Date().toLocaleTimeString(),
    };
    const nextHistory = [...messages, userItem];
    const scope = usageScope;
    setMessages(nextHistory);
    setLoading(true);
    loadingRef.current = true;
    gpuPeakRef.current = telemetry?.gpu?.util_pct ?? null;
    if (mockMode) setTelemetry(generateMockTelemetry(true));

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
        response = await sendChatCompletion(apiMessages, true, forceLocalFallback);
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

      const entry = entryFromResponse(prompt, response, gpuPeakRef.current);
      if (entry) usage.add(scope, entry);
      if (mockMode) demoGpuBusyUntil.current = Date.now() + 2500;
    } catch (err) {
      const errMsg = err instanceof Error ? err.message : "Unknown error";
      setMessages((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          role: "assistant",
          content:
            `Gateway request failed (${errMsg}).\n\n` +
            `Tip: Start the backend with \`uvicorn main:app --port 8000\`, or switch on **Demo data** in the top-right corner to run the 3 demo scenarios right away.`,
          timestamp: new Date().toLocaleTimeString(),
        },
      ]);
    } finally {
      loadingRef.current = false;
      setLoading(false);
    }
  };

  const activeInspector: PrivacyInspectorMetadata | null =
    messages.find((m) => m.id === selectedMessageId)?.inspector ||
    [...messages].reverse().find((m) => m.inspector)?.inspector ||
    null;

  return (
    <div className="relative h-screen w-screen overflow-hidden flex flex-col bg-milk text-ink">
      <Header
        health={health}
        backendOnline={backendOnline}
        mockMode={mockMode}
        onToggleMockMode={handleToggleMockMode}
        tokensSaved={usageTotals.saved}
        requestsTracked={usageTotals.requests}
        onOpenUsage={() => setInspectorView("usage")}
      />
      <main className="relative z-10 flex-1 flex gap-4 min-h-0 overflow-hidden px-6 pb-6">
        <ChatPane
          messages={messages}
          docs={docs}
          loading={loading}
          uploading={uploading}
          selectedMessageId={selectedMessageId}
          onSelectMessage={(id) => {
            setSelectedMessageId(id);
            setInspectorView("answer");
          }}
          onSendPrompt={handleSendPrompt}
          onUploadFiles={handleUploadFiles}
        />
        <InspectorPane
          inspector={activeInspector}
          telemetry={telemetry}
          view={inspectorView}
          onViewChange={setInspectorView}
          usage={{
            entries: usage.entries,
            scope: usageScope,
            onReset: usage.reset,
            telemetry,
            gpuHistory,
            backendOnline,
          }}
        />
      </main>
    </div>
  );
}
