/**
 * VPN of Intelligence — Zero-API Chrome Bridge Service Worker (MV3)
 * Polls http://localhost:8000/bridge/next every 500ms while enabled,
 * dispatches scrubbed prompts to an already-open Gemini/ChatGPT/Claude tab,
 * keeps MV3 alive during long cloud replies (up to 90s), and posts results
 * back to http://localhost:8000/bridge/result.
 */

const GATEWAY_BASE = "http://localhost:8000";
const POLL_INTERVAL_MS = 500;
const HEARTBEAT_INTERVAL_MS = 10000;
const KEEPALIVE_ALARM = "sandwich_bridge_keepalive";

const TARGET_DOMAINS = {
  gemini: "gemini.google.com",
  chatgpt: "chatgpt.com",
  claude: "claude.ai",
  deepseek: "chat.deepseek.com",
};

let pollTimer = null;
const processingTargets = new Set();
const targetQueues = new Map();
const submittedJobIds = new Set();

function enqueueForTarget(target, fn) {
  const prev = targetQueues.get(target) || Promise.resolve();
  const next = prev.catch(() => {}).then(fn);
  targetQueues.set(target, next);
  next.finally(() => {
    if (targetQueues.get(target) === next) {
      targetQueues.delete(target);
    }
  });
  return next;
}

async function postBridgeChunk(jobId, delta, provider) {
  if (!jobId || !delta || submittedJobIds.has(jobId)) return;
  try {
    await fetch(`${GATEWAY_BASE}/bridge/chunk`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        job_id: jobId,
        delta,
        provider: provider || null,
      }),
    });
  } catch (_) {
    // Best-effort live chunk push; final /bridge/result reconciles any dropped delta
  }
}

async function ensureDefaults() {
  const stored = await chrome.storage.local.get(["bridgeEnabled"]);
  if (typeof stored.bridgeEnabled !== "boolean") {
    await chrome.storage.local.set({ bridgeEnabled: true });
  }
}

async function setStatusStorage(patch) {
  await chrome.storage.local.set({
    ...patch,
    updatedAt: Date.now(),
  });
}

async function findTargetTab(target) {
  const domain = TARGET_DOMAINS[target] || TARGET_DOMAINS.gemini;
  const tabs = await chrome.tabs.query({ url: `https://${domain}/*` });
  if (!tabs || tabs.length === 0) {
    return null;
  }
  const active = tabs.find((t) => t.active) || tabs[0];
  return active;
}

async function sendToTabWithInjection(tabId, message) {
  try {
    return await chrome.tabs.sendMessage(tabId, message);
  } catch (_) {
    await chrome.scripting.executeScript({
      target: { tabId },
      files: ["content.js"],
    });
    return await chrome.tabs.sendMessage(tabId, message);
  }
}

async function postBridgeResultOnce(jobId, content, provider, error = null) {
  if (!jobId || submittedJobIds.has(jobId)) {
    return false;
  }
  submittedJobIds.add(jobId);
  if (submittedJobIds.size > 100) {
    const oldest = submittedJobIds.values().next().value;
    submittedJobIds.delete(oldest);
  }

  const body = {
    job_id: jobId,
    content: content || null,
    error: error || null,
    provider: provider || null,
  };
  const res = await fetch(`${GATEWAY_BASE}/bridge/result`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(`POST /bridge/result failed (${res.status})`);
  }
  return true;
}

async function executeBridgeJob(job) {
  const jobId = job.job_id;
  const target = (job.target || "gemini").toLowerCase();
  const prompt = job.sanitized_payload || job.prompt || "";
  const preview = prompt.length > 180 ? `${prompt.slice(0, 180)}...` : prompt;

  await setStatusStorage({
    activeJob: { job_id: jobId, target, promptPreview: preview },
    lastPromptPreview: preview,
    lastTarget: target,
    lastError: null,
    lastStatus: `Waiting for ${target} reply...`,
  });

  const tab = await findTargetTab(target);
  if (!tab || !tab.id) {
    const errMsg = `Open a ${target} tab first`;
    await setStatusStorage({
      activeJob: null,
      lastError: errMsg,
      lastStatus: errMsg,
    });
    try {
      await postBridgeResultOnce(jobId, null, target, errMsg);
    } catch (_) {
      // Gateway may have already timed out
    }
    return;
  }

  // Keep MV3 service worker awake while waiting up to 85s for slow cloud reasoning
  const heartbeat = setInterval(() => {
    void chrome.runtime.getPlatformInfo();
  }, HEARTBEAT_INTERVAL_MS);

  try {
    const result = await sendToTabWithInjection(tab.id, {
      type: "EXECUTE_PROMPT",
      job_id: jobId,
      target,
      prompt,
    });

    if (submittedJobIds.has(jobId)) {
      // Already delivered via BRIDGE_JOB_RESULT backup message
      return;
    }

    const responseText = result?.response_text?.trim();
    if (!responseText) {
      const errMsg = result?.error || `No reply scraped from ${target} tab`;
      await setStatusStorage({
        activeJob: null,
        lastError: errMsg,
        lastStatus: `Failed: ${errMsg}`,
      });
      await postBridgeResultOnce(jobId, null, target, errMsg);
      return;
    }

    await postBridgeResultOnce(jobId, responseText, target, null);
    await setStatusStorage({
      activeJob: null,
      lastError: null,
      lastStatus: `Bridged via ${target} (${responseText.length} chars)`,
      lastCompletedJobId: jobId,
    });
  } catch (err) {
    if (submittedJobIds.has(jobId)) return;
    const errMsg = err?.message || String(err);
    await setStatusStorage({
      activeJob: null,
      lastError: errMsg,
      lastStatus: `Error: ${errMsg}`,
    });
    try {
      await postBridgeResultOnce(jobId, null, target, errMsg);
    } catch (_) {
      // Ignore secondary network failure
    }
  } finally {
    clearInterval(heartbeat);
  }
}

async function pollOnce() {
  const { bridgeEnabled = true } = await chrome.storage.local.get(["bridgeEnabled"]);
  if (!bridgeEnabled) return;

  try {
    // Drain all immediately available jobs for distinct provider tabs in parallel
    for (let i = 0; i < 4; i++) {
      const res = await fetch(`${GATEWAY_BASE}/bridge/next`, {
        method: "GET",
        cache: "no-store",
      });
      if (!res.ok) return;

      const data = await res.json();
      const hasJob =
        data &&
        data.job_id &&
        (data.status === "job_available" || data.sanitized_payload || data.prompt);

      if (!hasJob) return;

      const target = (data.target || "gemini").toLowerCase();
      // Strict per-tab FIFO serialization: never dispatch two jobs into the same tab concurrently
      enqueueForTarget(target, async () => {
        processingTargets.add(target);
        try {
          await executeBridgeJob(data);
        } finally {
          processingTargets.delete(target);
        }
      });
    }
  } catch (_) {
    // Local backend offline; silently retry on next 500ms tick
  }
}

function startPollingLoop() {
  if (pollTimer !== null) return;
  pollTimer = setInterval(() => {
    void pollOnce();
  }, POLL_INTERVAL_MS);
}

async function handleManualGrab() {
  const { activeJob, lastTarget = "gemini" } = await chrome.storage.local.get([
    "activeJob",
    "lastTarget",
  ]);
  const target = (activeJob?.target || lastTarget || "gemini").toLowerCase();
  const tab = await findTargetTab(target);

  if (!tab || !tab.id) {
    const errMsg = `Open a ${target} tab first`;
    await setStatusStorage({ lastError: errMsg, lastStatus: errMsg });
    return { ok: false, error: errMsg };
  }

  try {
    const res = await sendToTabWithInjection(tab.id, {
      type: "MANUAL_GRAB",
      target,
      job_id: activeJob?.job_id || null,
    });

    const responseText = res?.response_text?.trim();
    if (!responseText) {
      const errMsg = res?.error || "Could not find an assistant reply on the page.";
      await setStatusStorage({ lastError: errMsg });
      return { ok: false, error: errMsg };
    }

    if (activeJob?.job_id) {
      await postBridgeResultOnce(activeJob.job_id, responseText, target, null);
      await setStatusStorage({
        activeJob: null,
        lastError: null,
        lastStatus: `Force-grabbed reply via ${target} (${responseText.length} chars)`,
      });
      return { ok: true, submitted: true, chars: responseText.length };
    }

    await setStatusStorage({
      lastError: null,
      lastStatus: `Grabbed latest ${target} reply (${responseText.length} chars, no active job)`,
    });
    return { ok: true, submitted: false, chars: responseText.length };
  } catch (err) {
    const errMsg = err?.message || String(err);
    await setStatusStorage({ lastError: errMsg });
    return { ok: false, error: errMsg };
  }
}

chrome.runtime.onInstalled.addListener(async () => {
  await ensureDefaults();
  chrome.alarms.create(KEEPALIVE_ALARM, { periodInMinutes: 0.5 });
  startPollingLoop();
});

chrome.runtime.onStartup.addListener(async () => {
  await ensureDefaults();
  chrome.alarms.create(KEEPALIVE_ALARM, { periodInMinutes: 0.5 });
  startPollingLoop();
});

chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === KEEPALIVE_ALARM) {
    startPollingLoop();
    void pollOnce();
  }
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  (async () => {
    if (message?.type === "BRIDGE_JOB_CHUNK" && message.job_id && message.delta) {
      const target = (message.target || "gemini").toLowerCase();
      void postBridgeChunk(message.job_id, message.delta, target);
      sendResponse({ ok: true });
      return;
    }

    if (message?.type === "BRIDGE_JOB_RESULT" && message.job_id) {
      const target = (message.target || "gemini").toLowerCase();
      const responseText = message.response_text?.trim();
      try {
        if (responseText) {
          const submitted = await postBridgeResultOnce(message.job_id, responseText, target, null);
          if (submitted) {
            await setStatusStorage({
              activeJob: null,
              lastError: null,
              lastStatus: `Bridged via ${target} (${responseText.length} chars)`,
              lastCompletedJobId: message.job_id,
            });
          }
        } else {
          const errMsg = message.error || `No reply scraped from ${target} tab`;
          await postBridgeResultOnce(message.job_id, null, target, errMsg);
          await setStatusStorage({
            activeJob: null,
            lastError: errMsg,
            lastStatus: `Failed: ${errMsg}`,
          });
        }
        sendResponse({ ok: true });
      } catch (err) {
        sendResponse({ ok: false, error: err?.message || String(err) });
      }
      return;
    }

    if (message?.type === "MANUAL_GRAB") {
      const result = await handleManualGrab();
      sendResponse(result);
      return;
    }

    if (message?.type === "SET_BRIDGE_ENABLED") {
      const enabled = Boolean(message.enabled);
      await chrome.storage.local.set({ bridgeEnabled: enabled });
      if (enabled) {
        startPollingLoop();
        void pollOnce();
      }
      sendResponse({ ok: true, bridgeEnabled: enabled });
      return;
    }

    if (message?.type === "GET_TAB_STATUS") {
      const target = (message.target || "gemini").toLowerCase();
      const tab = await findTargetTab(target);
      sendResponse({
        ok: true,
        target,
        ready: Boolean(tab && tab.id),
        tabTitle: tab?.title || null,
      });
      return;
    }

    sendResponse({ ok: false, error: "Unknown message type" });
  })();
  return true;
});

void ensureDefaults().then(() => {
  chrome.alarms.create(KEEPALIVE_ALARM, { periodInMinutes: 0.5 });
  startPollingLoop();
});
