/**
 * VPN of Intelligence — Zero-API Chrome Bridge Popup Controller
 */

const GATEWAY_HEALTH_URL = "http://localhost:8000/health";

const healthDot = document.getElementById("healthDot");
const healthText = document.getElementById("healthText");
const targetTabStatus = document.getElementById("targetTabStatus");
const toggleBtn = document.getElementById("toggleBtn");
const promptPreview = document.getElementById("promptPreview");
const statusLine = document.getElementById("statusLine");
const grabBtn = document.getElementById("grabBtn");

let currentEnabled = true;
let activeTarget = "gemini";

function capitalize(str) {
  if (!str) return "Gemini";
  return str.charAt(0).toUpperCase() + str.slice(1);
}

function renderToggle(enabled) {
  currentEnabled = enabled;
  toggleBtn.textContent = enabled ? "ON" : "OFF";
  toggleBtn.classList.toggle("active", enabled);
}

async function refreshHealth() {
  try {
    const res = await fetch(GATEWAY_HEALTH_URL, { cache: "no-store" });
    if (!res.ok) throw new Error("Offline");
    const data = await res.json();
    healthDot.classList.add("online");
    healthText.textContent = "localhost:8000";
    if (data.bridge_target) {
      activeTarget = data.bridge_target.toLowerCase();
    }
  } catch (_) {
    healthDot.classList.remove("online");
    healthText.textContent = "Offline";
  }
}

async function refreshTabStatus() {
  try {
    const res = await chrome.runtime.sendMessage({
      type: "GET_TAB_STATUS",
      target: activeTarget,
    });
    const label = capitalize(activeTarget);
    if (res?.ready) {
      targetTabStatus.textContent = `${label} Tab Ready`;
      targetTabStatus.classList.remove("missing");
    } else {
      targetTabStatus.textContent = `No ${label} Tab Found`;
      targetTabStatus.classList.add("missing");
    }
  } catch (_) {
    targetTabStatus.textContent = "Tab status unavailable";
    targetTabStatus.classList.add("missing");
  }
}

async function refreshStorageState() {
  const data = await chrome.storage.local.get([
    "bridgeEnabled",
    "lastPromptPreview",
    "lastStatus",
    "lastError",
    "lastTarget",
  ]);

  renderToggle(typeof data.bridgeEnabled === "boolean" ? data.bridgeEnabled : true);
  if (data.lastTarget) {
    activeTarget = data.lastTarget.toLowerCase();
  }

  if (data.lastPromptPreview) {
    promptPreview.textContent = data.lastPromptPreview;
  }

  if (data.lastError) {
    statusLine.textContent = data.lastError;
    statusLine.classList.add("error");
  } else if (data.lastStatus) {
    statusLine.textContent = data.lastStatus;
    statusLine.classList.remove("error");
  } else {
    statusLine.textContent = "Listening on /bridge/next";
    statusLine.classList.remove("error");
  }
}

toggleBtn.addEventListener("click", async () => {
  const next = !currentEnabled;
  renderToggle(next);
  await chrome.runtime.sendMessage({
    type: "SET_BRIDGE_ENABLED",
    enabled: next,
  });
  await refreshStorageState();
});

grabBtn.addEventListener("click", async () => {
  grabBtn.disabled = true;
  grabBtn.textContent = "Grabbing Latest Reply...";
  try {
    const res = await chrome.runtime.sendMessage({ type: "MANUAL_GRAB" });
    if (!res?.ok) {
      statusLine.textContent = res?.error || "Force grab failed";
      statusLine.classList.add("error");
    } else {
      statusLine.textContent = res.submitted
        ? `Submitted latest reply (${res.chars} chars)`
        : `Scraped reply (${res.chars} chars — no active job)`;
      statusLine.classList.remove("error");
    }
  } catch (err) {
    statusLine.textContent = err?.message || "Force grab failed";
    statusLine.classList.add("error");
  } finally {
    grabBtn.disabled = false;
    grabBtn.textContent = "Force Grab Latest Reply";
    await refreshStorageState();
  }
});

async function init() {
  await refreshHealth();
  await refreshStorageState();
  await refreshTabStatus();
}

void init();
