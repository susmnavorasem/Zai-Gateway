"use strict";

const readline = require("readline");
const { chromium } = require("playwright");

const CDP_URL = process.env.CDP_URL || "http://127.0.0.1:9222";
const DEFAULT_TIMEOUT_MS = 90000;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function maskKeys(h) {
  const out = {};
  for (const k of Object.keys(h || {})) {
    const lk = k.toLowerCase();
    if (/authorization|captcha|token|cookie|jwt|secret|x-api-key|api-key|bearer/.test(lk)) {
      out[k] = `<masked len=${String(h[k] || "").length}>`;
    } else out[k] = h[k];
  }
  return out;
}

function diag(...args) {
  try {
    process.stderr.write("[sidecar] " + args.map(a => typeof a === "string" ? a : JSON.stringify(a)).join(" ") + "\n");
  } catch (_) {}
}

let browser = null;

async function ensureBrowser() {
  if (browser && browser.isConnected()) return browser;
  if (browser) { try { await browser.close(); } catch (_) {} browser = null; }
  try {
    browser = await chromium.connectOverCDP(CDP_URL);
  } catch (e) {
    browser = null;
    throw new Error(`CDP connection failed: ${String(e && e.message ? e.message : e)}`);
  }
  browser.on("disconnected", () => { diag("CDP disconnected"); browser = null; });
  return browser;
}

function findRenderer(b) {
  for (const ctx of b.contexts()) {
    for (const pg of ctx.pages()) {
      try { if (pg.url().includes("renderer/index.html")) return pg; } catch (_) {}
    }
  }
  return null;
}

async function trySelectModel(renderer, model) {
  if (!model) return;
  try {
    const trigger = renderer.locator('[data-testid="chat-model-select-trigger"]');
    if (!(await trigger.count())) { diag("model trigger absent"); return; }
    const cur = (await trigger.innerText({ timeout: 3000 }).catch(() => "")).trim();
    if (cur && cur.toLowerCase().includes(String(model).toLowerCase())) {
      diag("model already selected:", cur.slice(0, 40));
      return;
    }
    await trigger.click();
    await sleep(500);
    const safe = String(model).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const opt = renderer.locator(`text=/${safe.replace(/[-_ ]/g, "[-_ ]?")}/i`).first();
    if (await opt.count()) { await opt.click(); diag("selected model:", String(model).slice(0, 40)); }
    else { await renderer.keyboard.press("Escape").catch(() => {}); diag("model option not found"); }
    await sleep(400);
  } catch (e) { diag("model select skipped:", String(e).slice(0, 80)); }
}

/**
 * Drive ONE generation through the renderer UI and capture the assistant reply
 * via DOM scraping (reading [data-testid="conversation"] after send).
 * This is more reliable than CDP Network interception because the upstream
 * POST is made by a separate node-agent subprocess, not the renderer page.
 */
async function runGenerate(renderer, prompt, model, timeoutMs) {
  const input = renderer.locator('[data-testid="chat-input"]');
  const sendBtn = renderer.locator('[data-testid="chat-send-button"]');
  const conversation = renderer.locator('[data-testid="conversation"]');

  await input.waitFor({ state: "visible", timeout: 15000 });

  // Snapshot conversation text BEFORE sending (to detect new reply).
  const beforeText = await conversation.innerText({ timeout: 3000 }).catch(() => "");
  const beforeLen = beforeText.length;

  await trySelectModel(renderer, model);

  // Focus + clear, then type prompt.
  // Use evaluate to focus the input directly (avoids overlay interception).
  await renderer.evaluate(() => {
    const el = document.querySelector('[data-testid="chat-input"]');
    if (el) { el.focus(); }
  });
  await sleep(150);
  await renderer.keyboard.press("Control+A").catch(() => {});
  await renderer.keyboard.press("Delete").catch(() => {});
  await sleep(100);
  // Use evaluate to set text via innerHTML/contenteditable (faster, no overlay issue).
  await renderer.evaluate((text) => {
    const el = document.querySelector('[data-testid="chat-input"]');
    if (el) {
      // Clear existing content
      el.innerHTML = "";
      // Create a paragraph element (Lexical editor expects this structure)
      const p = document.createElement("p");
      const textNode = document.createTextNode(text);
      p.appendChild(textNode);
      el.appendChild(p);
      // Dispatch input event so Lexical picks it up
      el.dispatchEvent(new InputEvent("input", { bubbles: true, data: text, inputType: "insertText" }));
      el.focus();
    }
  }, prompt);
  await sleep(300);

  // Send: use evaluate to click the button directly (avoids overlay).
  await renderer.evaluate(() => {
    const btn = document.querySelector('[data-testid="chat-send-button"]');
    if (btn) btn.click();
  });
  diag("clicked send button via evaluate");
  await sleep(500);
  // Fallback: if button didn't work, try Enter
  const sent = await renderer.evaluate(() => {
    const conv = document.querySelector('[data-testid="chat-messages"]');
    return conv ? conv.innerText.length : 0;
  }).catch(() => 0);
  if (sent === 0) {
    await renderer.keyboard.press("Enter");
    diag("pressed Enter fallback");
  }

  // Wait for the assistant reply to appear in the conversation DOM.
  // The reply text grows as the model streams; we wait until it stabilizes
  // (no change for 3 seconds) or timeout.
  const deadline = Date.now() + (timeoutMs || DEFAULT_TIMEOUT_MS);
  let lastText = "";
  let stableSince = 0;
  let lastChange = Date.now();

  while (Date.now() < deadline) {
    await sleep(500);
    const currentText = await conversation.innerText({ timeout: 2000 }).catch(() => "");
    if (currentText.length > beforeLen + 5) {
      // New content appeared
      if (currentText !== lastText) {
        lastText = currentText;
        lastChange = Date.now();
      } else if (Date.now() - lastChange > 3000) {
        // Text stable for 3s — generation likely complete
        break;
      }
    }
  }

  // Extract ONLY the latest assistant reply from [data-testid="chat-messages"].
  // The DOM innerText contains the full conversation with UI labels (Copy, Like, etc).
  // Strategy: split on "Copy" markers and take the last meaningful chunk.
  const msgLocator = renderer.locator('[data-testid="chat-messages"]');
  const afterText = await msgLocator.innerText({ timeout: 3000 }).catch(
    async () => await conversation.innerText({ timeout: 3000 }).catch(() => "")
  );
  // Split on "Copy" and clean each chunk — the last meaningful chunk is the reply.
  const chunks = afterText.split(/\n\s*Copy\s*\n?/);
  // Filter out empty/UI-only chunks and take the last one with real content.
  let reply = "";
  for (let i = chunks.length - 1; i >= 0; i--) {
    const chunk = chunks[i]
      .replace(/\n\s*Like\s*$/g, "")
      .replace(/\n\s*Dislike\s*$/g, "")
      .replace(/\n\s*Edit\s*$/g, "")
      .replace(/\d{1,2}:\d{2}\s*(?:AM|PM)/gi, "")
      .replace(/Worked for \d+s/gi, "")
      .trim();
    if (chunk.length > 1 && !/^(Like|Dislike|Copy|Edit|Send|Plan mode|Full access)/.test(chunk)) {
      reply = chunk;
      break;
    }
  }
  // Fallback: delta from before-snapshot.
  if ((!reply || reply.length < 2) && afterText.length > beforeLen) {
    reply = afterText.substring(beforeLen).trim();
  }
  // Last resort: tail of conversation.
  if (!reply || reply.length < 2) {
    reply = afterText.slice(-800).trim();
  }

  if (!reply || reply.length < 2) {
    throw new Error(`timed out after ${timeoutMs || DEFAULT_TIMEOUT_MS}ms — no assistant reply detected in DOM`);
  }

  return { status: 200, body: reply };
}

async function handleGenerate(msg) {
  const id = msg.id != null ? msg.id : null;
  const prompt = typeof msg.prompt === "string" ? msg.prompt : "";
  if (!prompt) return { id, ok: false, error: "missing or empty prompt" };
  const model = msg.model || null;
  const timeoutMs = Number.isFinite(msg.timeout_ms) && msg.timeout_ms > 0 ? msg.timeout_ms : DEFAULT_TIMEOUT_MS;

  let b;
  try { b = await ensureBrowser(); }
  catch (e) { return { id, ok: false, error: String(e && e.message ? e.message : e) }; }

  const renderer = findRenderer(b);
  if (!renderer) {
    if (browser) { try { await browser.close(); } catch (_) {} browser = null; }
    return { id, ok: false, error: "renderer page not found (ZCode not on chat view?)" };
  }

  try {
    const result = await runGenerate(renderer, prompt, model, timeoutMs);
    return { id, ok: true, status: result.status, body: result.body };
  } catch (e) {
    return { id, ok: false, error: String(e && e.message ? e.message : e) };
  }
}

// ---- stdin/stdout JSON-RPC loop -------------------------------------------
const rl = readline.createInterface({ input: process.stdin, terminal: false });

rl.on("line", (line) => {
  let msg;
  try { msg = JSON.parse(line); } catch (_) { return; }
  if (msg.cmd === "ping") {
    process.stdout.write(JSON.stringify({ id: msg.id || null, ok: true, pong: true }) + "\n");
    return;
  }
  if (msg.cmd === "shutdown") {
    process.stdout.write(JSON.stringify({ id: msg.id || null, ok: true }) + "\n");
    if (browser) { try { browser.close(); } catch (_) {} }
    process.exit(0);
  }
  if (msg.cmd === "generate") {
    handleGenerate(msg).then((resp) => {
      process.stdout.write(JSON.stringify(resp) + "\n");
    }).catch((e) => {
      process.stdout.write(JSON.stringify({ id: msg.id || null, ok: false, error: String(e) }) + "\n");
    });
    return;
  }
});

rl.on("close", () => {
  if (browser) { try { browser.close(); } catch (_) {} }
  process.exit(0);
});
