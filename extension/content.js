/**
 * VPN of Intelligence — Zero-API Chrome Bridge Content Script
 * Runs on gemini.google.com, chatgpt.com, and claude.ai.
 * Hot-patchable SELECTORS map at top for 5-second hackathon fixes.
 */

(() => {
  if (window.__SANDWICH_BRIDGE_LOADED__) return;
  window.__SANDWICH_BRIDGE_LOADED__ = true;

  // =========================================================================
  // HOT-PATCHABLE SELECTORS (update any selector here in 5 seconds)
  // =========================================================================
  const SELECTORS = {
    gemini: {
      input: [
        'rich-textarea div.ql-editor[contenteditable="true"]',
        'div.ql-editor[contenteditable="true"]',
        'div[contenteditable="true"][role="textbox"]',
        "textarea",
      ],
      sendButton: [
        'button.send-button[aria-label*="Send"]',
        'button[aria-label="Send message"]',
        'button[aria-label*="Send"]',
        "button.send-button",
      ],
      assistantMessages: [
        "model-response .markdown",
        "model-response message-content",
        "message-content .markdown",
        "model-response",
      ],
    },
    chatgpt: {
      input: [
        "#prompt-textarea",
        'div[contenteditable="true"][id="prompt-textarea"]',
        'div[contenteditable="true"][role="textbox"]',
        "textarea",
      ],
      sendButton: [
        'button[data-testid="send-button"]',
        'button[aria-label="Send prompt"]',
        'button[aria-label*="Send"]',
      ],
      assistantMessages: [
        'div[data-message-author-role="assistant"] .markdown',
        'div[data-message-author-role="assistant"]',
        "article .markdown",
      ],
    },
    claude: {
      input: [
        'div.ProseMirror[contenteditable="true"]',
        'div[contenteditable="true"][role="textbox"]',
        "textarea",
      ],
      sendButton: [
        'button[aria-label="Send Message"]',
        'button[aria-label="Send message"]',
        'button[aria-label*="Send"]',
      ],
      assistantMessages: [
        ".font-claude-message",
        'div[data-is-streaming] .font-claude-message',
        '[data-testid="chat-message-text"]',
      ],
    },
  };

  const STABILITY_DEBOUNCE_MS = 2000;
  const HARD_MAX_WAIT_MS = 22000;
  const SEND_DELAY_MS = 200;

  function detectProvider(explicitTarget) {
    if (explicitTarget && SELECTORS[explicitTarget]) return explicitTarget;
    const host = window.location.hostname;
    if (host.includes("gemini.google.com")) return "gemini";
    if (host.includes("chatgpt.com")) return "chatgpt";
    if (host.includes("claude.ai")) return "claude";
    return "gemini";
  }

  function queryFirst(selectorList) {
    for (const sel of selectorList) {
      const el = document.querySelector(sel);
      if (el) return el;
    }
    return null;
  }

  function queryAssistantNodes(provider) {
    const lists = SELECTORS[provider]?.assistantMessages || [];
    for (const sel of lists) {
      const nodes = Array.from(document.querySelectorAll(sel));
      if (nodes.length > 0) return nodes;
    }
    return [];
  }

  function extractCleanText(node) {
    if (!node) return "";
    return (node.innerText || node.textContent || "").trim();
  }

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function injectPromptIntoEditor(editor, promptText) {
    editor.focus();

    if (editor.tagName === "TEXTAREA" || editor.tagName === "INPUT") {
      const proto =
        editor.tagName === "TEXTAREA"
          ? window.HTMLTextAreaElement.prototype
          : window.HTMLInputElement.prototype;
      const nativeSetter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
      if (nativeSetter) {
        nativeSetter.call(editor, promptText);
      } else {
        editor.value = promptText;
      }
      editor.dispatchEvent(new InputEvent("input", { bubbles: true, data: promptText }));
      editor.dispatchEvent(new Event("change", { bubbles: true }));
      return;
    }

    // contenteditable="true" (Gemini Quill, ChatGPT ProseMirror, Claude ProseMirror)
    editor.innerHTML = "";
    const p = document.createElement("p");
    p.textContent = promptText;
    editor.appendChild(p);

    // Move caret to end so frameworks register content
    const selection = window.getSelection();
    if (selection) {
      const range = document.createRange();
      range.selectNodeContents(editor);
      range.collapse(false);
      selection.removeAllRanges();
      selection.addRange(range);
    }

    editor.dispatchEvent(
      new InputEvent("input", {
        bubbles: true,
        cancelable: true,
        inputType: "insertText",
        data: promptText,
      })
    );
  }

  function triggerSend(provider, editor) {
    const btn = queryFirst(SELECTORS[provider].sendButton);
    if (btn && !btn.disabled && btn.getAttribute("aria-disabled") !== "true") {
      btn.click();
      return;
    }

    // Enter-key fallback
    editor.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "Enter",
        code: "Enter",
        keyCode: 13,
        which: 13,
        bubbles: true,
        cancelable: true,
      })
    );
  }

  function waitForStableReply(provider, baselineCount, baselineLastText) {
    return new Promise((resolve) => {
      let lastSeenText = "";
      let debounceTimer = null;
      let finished = false;

      const finish = (text) => {
        if (finished) return;
        finished = true;
        observer.disconnect();
        clearTimeout(debounceTimer);
        clearTimeout(hardCapTimer);
        resolve(text.trim());
      };

      const checkLatest = () => {
        const nodes = queryAssistantNodes(provider);
        if (nodes.length === 0) return;

        const hasNewNode = nodes.length > baselineCount;
        const latestText = extractCleanText(nodes[nodes.length - 1]);
        const changedLastNode = !hasNewNode && latestText && latestText !== baselineLastText;

        if (!hasNewNode && !changedLastNode) return;
        if (!latestText) return;

        if (latestText !== lastSeenText) {
          lastSeenText = latestText;
          clearTimeout(debounceTimer);
          debounceTimer = setTimeout(() => {
            finish(lastSeenText);
          }, STABILITY_DEBOUNCE_MS);
        }
      };

      const observer = new MutationObserver(() => {
        checkLatest();
      });

      observer.observe(document.body, {
        childList: true,
        subtree: true,
        characterData: true,
      });

      // Hard 22-second max cap so the backend's 25-second bridge watchdog always gets a reply
      const hardCapTimer = setTimeout(() => {
        checkLatest();
        if (lastSeenText) {
          finish(lastSeenText);
        } else {
          const nodes = queryAssistantNodes(provider);
          const fallbackText =
            nodes.length > 0 ? extractCleanText(nodes[nodes.length - 1]) : "";
          finish(fallbackText !== baselineLastText ? fallbackText : "");
        }
      }, HARD_MAX_WAIT_MS);
    });
  }

  async function executePrompt(message) {
    const provider = detectProvider(message.target);
    const editor = queryFirst(SELECTORS[provider].input);
    if (!editor) {
      return {
        job_id: message.job_id,
        response_text: "",
        error: `Could not locate prompt input on ${provider} tab.`,
      };
    }

    const existingNodes = queryAssistantNodes(provider);
    const baselineCount = existingNodes.length;
    const baselineLastText =
      baselineCount > 0 ? extractCleanText(existingNodes[baselineCount - 1]) : "";

    injectPromptIntoEditor(editor, message.prompt || "");
    await sleep(SEND_DELAY_MS);
    triggerSend(provider, editor);

    const replyText = await waitForStableReply(provider, baselineCount, baselineLastText);
    return {
      job_id: message.job_id,
      response_text: replyText,
      error: replyText ? null : `Timed out waiting for ${provider} response.`,
    };
  }

  function grabLatestReply(message) {
    const provider = detectProvider(message.target);
    const nodes = queryAssistantNodes(provider);
    if (nodes.length === 0) {
      return {
        job_id: message.job_id,
        response_text: "",
        error: `No assistant messages found on ${provider} tab.`,
      };
    }
    const text = extractCleanText(nodes[nodes.length - 1]);
    return {
      job_id: message.job_id,
      response_text: text,
      error: text ? null : "Latest assistant message was empty.",
    };
  }

  chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
    (async () => {
      if (message?.type === "EXECUTE_PROMPT") {
        const res = await executePrompt(message);
        sendResponse(res);
        return;
      }

      if (message?.type === "MANUAL_GRAB") {
        const res = grabLatestReply(message);
        sendResponse(res);
        return;
      }

      sendResponse({ error: "Unknown content script message" });
    })();
    return true;
  });
})();
