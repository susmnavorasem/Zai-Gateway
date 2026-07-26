/**
 * Stage-1 P2 probe: drive the ZCode renderer UI to trigger ONE generation,
 * capturing the upstream POST to .../zcode-plan/anthropic/v1/messages via CDP
 * Network domain. Confirms HTTP status and whether the renderer auto-attached
 * the x-aliyun-captcha-verify-param header (value is MASKED, never printed).
 *
 * Exactly one generation. No bundle patching. CDP only.
 */
const { chromium } = require("playwright");

const CDP = process.env.CDP_URL || "http://127.0.0.1:9222";
const PROMPT = "Reply with the single word: OK";
const TARGET = "zcode-plan/anthropic/v1/messages";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function maskKeys(h) {
  const out = {};
  for (const k of Object.keys(h || {})) {
    const lk = k.toLowerCase();
    if (/authorization|captcha|token|cookie|jwt|secret/.test(lk)) {
      const v = String(h[k] || "");
      out[k] = `<masked len=${v.length}>`;
    } else out[k] = h[k];
  }
  return out;
}

(async () => {
  const browser = await chromium.connectOverCDP(CDP);
  const report = { steps: [], upstream: null, reply: null };
  try {
    let renderer = null;
    for (const ctx of browser.contexts())
      for (const pg of ctx.pages())
        if (pg.url().includes("renderer/index.html")) renderer = pg;
    if (!renderer) throw new Error("renderer not found");

    const ctx = renderer.context();
    const cdp = await ctx.newCDPSession(renderer);
    await cdp.send("Network.enable");

    const reqMap = new Map(); // requestId -> {url, method, headers}
    const capture = { request: null, extraReqHeaders: null, status: null, respHeaders: null };

    cdp.on("Network.requestWillBeSent", (e) => {
      if (e.request && e.request.url && e.request.url.includes(TARGET)) {
        reqMap.set(e.requestId, e.request);
        capture.request = {
          url: e.request.url,
          method: e.request.method,
          headers: maskKeys(e.request.headers),
          hasCaptchaParam: Object.keys(e.request.headers || {}).some(
            (k) => k.toLowerCase() === "x-aliyun-captcha-verify-param"
          ),
          captchaParamLen: (() => {
            for (const k of Object.keys(e.request.headers || {}))
              if (k.toLowerCase() === "x-aliyun-captcha-verify-param")
                return String(e.request.headers[k]).length;
            return 0;
          })(),
        };
      }
    });
    cdp.on("Network.requestWillBeSentExtraInfo", (e) => {
      // headers added by the network stack (may include captcha if injected late)
      const r = reqMap.get(e.requestId);
      if (r) {
        capture.extraReqHeaders = maskKeys(e.headers);
        const hasC = Object.keys(e.headers || {}).some(
          (k) => k.toLowerCase() === "x-aliyun-captcha-verify-param"
        );
        if (hasC) {
          capture.request.hasCaptchaParam = true;
          for (const k of Object.keys(e.headers))
            if (k.toLowerCase() === "x-aliyun-captcha-verify-param")
              capture.request.captchaParamLen = String(e.headers[k]).length;
        }
      }
    });
    cdp.on("Network.responseReceived", (e) => {
      if (e.response && e.response.url && e.response.url.includes(TARGET)) {
        capture.status = e.response.status;
        capture.respHeaders = maskKeys(e.response.headers);
      }
    });

    // --- locate chat input + send button ---
    const input = renderer.locator('[data-testid="chat-input"]');
    const sendBtn = renderer.locator('[data-testid="chat-send-button"]');
    await input.waitFor({ state: "visible", timeout: 15000 });
    report.steps.push("chat-input visible");

    // --- ensure model GLM-5.2 selected ---
    try {
      const modelTrigger = renderer.locator('[data-testid="chat-model-select-trigger"]');
      const curModel = (await modelTrigger.innerText({ timeout: 3000 })).trim();
      report.steps.push("model trigger text: " + curModel.slice(0, 60));
      if (!/5\.2/i.test(curModel)) {
        await modelTrigger.click();
        await sleep(600);
        // try to click an option mentioning 5.2
        const opt = renderer.locator('text=/GLM[- ]?5\\.2/i').first();
        if (await opt.count()) { await opt.click(); report.steps.push("selected GLM-5.2"); }
        else { await renderer.keyboard.press("Escape"); report.steps.push("GLM-5.2 option not found, kept current"); }
        await sleep(400);
      }
    } catch (e) { report.steps.push("model select skip: " + String(e).slice(0, 80)); }

    // --- type the prompt into the contenteditable ---
    await input.click();
    await sleep(200);
    await renderer.keyboard.type(PROMPT, { delay: 15 });
    report.steps.push("typed prompt");
    await sleep(300);

    // snapshot assistant message count before send (to detect new reply)
    const beforeCount = await renderer.locator('[data-testid="conversation"] *').count().catch(() => 0);

    // --- send ---
    if (await sendBtn.isEnabled().catch(() => false)) {
      await sendBtn.click();
      report.steps.push("clicked send button");
    } else {
      await renderer.keyboard.press("Enter");
      report.steps.push("pressed Enter (send disabled)");
    }

    // --- wait for upstream POST + response (max ~60s) ---
    const deadline = Date.now() + 60000;
    while (Date.now() < deadline) {
      if (capture.status != null) break;
      await sleep(500);
    }
    report.upstream = capture;

    // --- give the reply a moment to render, then scrape last assistant text ---
    await sleep(4000);
    report.reply = await renderer.evaluate(() => {
      const conv = document.querySelector('[data-testid="conversation"]') || document.body;
      const txt = (conv.innerText || "");
      return txt.slice(-1200);
    });

    console.log(JSON.stringify(report, null, 2));
  } catch (e) {
    report.error = String(e && e.stack ? e.stack : e);
    console.log(JSON.stringify(report, null, 2));
  } finally {
    await browser.close();
  }
})();
