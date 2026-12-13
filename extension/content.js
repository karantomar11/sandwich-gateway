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
      stopButton: [
        'button[aria-label*="Stop"]',
        'button[aria-label*="stop"]',
        "button.stop-button",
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
      stopButton: [
        'button[data-testid="stop-button"]',
        'button[aria-label*="Stop"]',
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
      stopButton: [
        'button[aria-label*="Stop"]',
        '[data-is-streaming="true"]',
      ],
      assistantMessages: [
        ".font-claude-message",
        'div[data-is-streaming] .font-claude-message',
        '[data-testid="chat-message-text"]',
      ],
    },
    deepseek: {
      input: [
        "textarea#chat-input",
        'textarea[placeholder*="Message"]',
        "textarea",
        'div[contenteditable="true"]',
      ],
      sendButton: [
        'div[role="button"][aria-disabled="false"]:has(svg)',
        'button[aria-label*="Send"]',
        'button[type="submit"]',
      ],
      stopButton: [
        'button[aria-label*="Stop"]',
        'div[role="button"][aria-label*="Stop"]',
      ],
      assistantMessages: [
        ".ds-markdown.ds-markdown--block",
        ".ds-markdown",
        'div[class*="markdown"]',
      ],
    },
  };

  const PERIODIC_CHECK_MS = 180;
  const STABILITY_DEBOUNCE_MS = 2500;
  const HARD_MAX_WAIT_MS = 85000; // Matches backend 90s BRIDGE_TIMEOUT_SECONDS
  const SEND_DELAY_MS = 250;

  function detectProvider(explicitTarget) {
    if (explicitTarget && SELECTORS[explicitTarget]) return explicitTarget;
    const host = window.location.hostname;
    if (host.includes("gemini.google.com")) return "gemini";
    if (host.includes("chatgpt.com")) return "chatgpt";
    if (host.includes("claude.ai")) return "claude";
    if (host.includes("chat.deepseek.com")) return "deepseek";
    return "gemini";
  }

  function queryFirst(selectorList) {
    for (const sel of selectorList || []) {
      const el = document.querySelector(sel);
      if (el) return el;
    }
    return null;
  }

  function isElementVisible(el) {
    if (!el) return false;
    const style = window.getComputedStyle(el);
    return style.display !== "none" && style.visibility !== "hidden" && el.offsetParent !== null;
  }

  function isStillGenerating(provider) {
    const stopList = SELECTORS[provider]?.stopButton || [];
    for (const sel of stopList) {
      const el = document.querySelector(sel);
      if (el && isElementVisible(el)) return true;
    }
    return false;
  }

  function queryAssistantNodes(provider) {
    const lists = SELECTORS[provider]?.assistantMessages || [];
    for (const sel of lists) {
      const nodes = Array.from(document.querySelectorAll(sel));
      if (nodes.length > 0) return nodes;
    }
    return [];
  }

  const BLOCK_TAGS = new Set([
    "P", "DIV", "H1", "H2", "H3", "H4", "H5", "H6",
    "LI", "PRE", "TR", "BLOCKQUOTE", "SECTION", "ARTICLE", "HR",
  ]);

  function serializeBlockText(root) {
    const parts = [];
    const walk = (el) => {
      if (!el) return;
      if (el.nodeType === 3) {
        // Text node
        parts.push(el.nodeValue || "");
        return;
      }
      if (el.nodeType !== 1) return;
      const tag = (el.tagName || "").toUpperCase();
      if (tag === "BR") {
        parts.push("\n");
        return;
      }
      if (tag === "SCRIPT" || tag === "STYLE") return;
      const isBlock = BLOCK_TAGS.has(tag);
      if (isBlock && parts.length > 0 && !parts[parts.length - 1].endsWith("\n")) {
        parts.push("\n");
      }
      for (const child of el.childNodes) {
        walk(child);
      }
      if (isBlock && parts.length > 0 && !parts[parts.length - 1].endsWith("\n")) {
        parts.push("\n");
      }
    };
    walk(root);
    return parts.join("").replace(/\r\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
  }

  function extractCleanText(node) {
    if (!node) return "";
    if (typeof node.cloneNode !== "function" || typeof node.querySelector !== "function") {
      return (node.innerText || node.textContent || "").trim();
    }

    const hasMathOrHidden = Boolean(
      node.querySelector(".katex-mathml, mjx-assistive-mml, .katex, .sr-only, .cdk-visually-hidden")
    );
    if (!hasMathOrHidden) {
      return (node.innerText || node.textContent || "").trim();
    }

    // Clone so we never mutate the live provider DOM or trigger MutationObserver loops
    const clone = node.cloneNode(true);
    const hiddenMath = clone.querySelectorAll(
      ".katex-mathml, mjx-assistive-mml, annotation, .sr-only, .cdk-visually-hidden"
    );
    hiddenMath.forEach((el) => el.remove());

    // Collapse stacked vertical spans inside .katex-html into clean single-line inline math
    const katexVisible = clone.querySelectorAll(".katex-html, .katex");
    katexVisible.forEach((el) => {
      const singleLine = (el.textContent || "")
        .replace(/\s*\n+\s*/g, " ")
        .replace(/\s{2,}/g, " ")
        .trim();
      if (singleLine) {
        el.textContent = singleLine;
      }
    });

    return serializeBlockText(clone);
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

  function waitForStableReply(provider, baselineCount, baselineLastText, onChunk) {
    return new Promise((resolve) => {
      let lastSeenText = "";
      let lastSentText = "";
      let lastChangeAt = 0;
      let finished = false;

      const emitDeltaIfGrown = (latestText) => {
        if (typeof onChunk !== "function" || !latestText) return;
        if (latestText.length > lastSentText.length && latestText.startsWith(lastSentText)) {
          const delta = latestText.slice(lastSentText.length);
          lastSentText = latestText;
          if (delta) {
            onChunk(delta);
          }
        }
      };

      const finish = (text) => {
        if (finished) return;
        finished = true;
        observer.disconnect();
        clearInterval(periodicTimer);
        clearTimeout(hardCapTimer);
        const finalClean = (text || "").trim();
        emitDeltaIfGrown(finalClean);
        resolve(finalClean);
      };

      const checkLatest = () => {
        const nodes = queryAssistantNodes(provider);
        if (nodes.length === 0) return;

        const hasNewNode = nodes.length > baselineCount;
        const latestText = extractCleanText(nodes[nodes.length - 1]);
        const changedLastNode = !hasNewNode && latestText && latestText !== baselineLastText;

        if (!hasNewNode && !changedLastNode) return;
        if (!latestText) return;

        const now = Date.now();
        if (latestText !== lastSeenText) {
          lastSeenText = latestText;
          lastChangeAt = now;
          emitDeltaIfGrown(latestText);
          return;
        }

        // Only finish once text has been stable for STABILITY_DEBOUNCE_MS
        // AND the provider is no longer showing an active Stop/Streaming indicator.
        if (lastSeenText && now - lastChangeAt >= STABILITY_DEBOUNCE_MS && !isStillGenerating(provider)) {
          finish(lastSeenText);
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

      // Periodic 500ms polling catches streaming completions even when DOM mutations pause
      const periodicTimer = setInterval(() => {
        checkLatest();
      }, PERIODIC_CHECK_MS);

      // Hard 85-second max cap (just under backend's 90s bridge timeout)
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

    const replyText = await waitForStableReply(
      provider,
      baselineCount,
      baselineLastText,
      (delta) => {
        try {
          chrome.runtime
            .sendMessage({
              type: "BRIDGE_JOB_CHUNK",
              job_id: message.job_id,
              target: provider,
              delta,
            })
            .catch(() => {});
        } catch (_) {
          // Ignore transient SW wakeups during chunk streaming
        }
      }
    );
    const payload = {
      job_id: message.job_id,
      target: provider,
      response_text: replyText,
      error: replyText ? null : `Timed out waiting for ${provider} response.`,
    };

    // Belt-and-suspenders: push result via runtime message in case the original
    // sendMessage channel closed during a long (30-85s) cloud generation.
    try {
      await chrome.runtime.sendMessage({
        type: "BRIDGE_JOB_RESULT",
        ...payload,
      });
    } catch (_) {
      // Primary sendResponse path will still deliver the result
    }

    return payload;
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
