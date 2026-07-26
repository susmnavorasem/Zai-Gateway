/**
 * Stage-1 read-only inspection of the ZCode renderer via CDP.
 * Does NOT trigger any generation. Reports:
 *  - which page is the renderer
 *  - candidate global handles for programmatic sendPrompt (P1)
 *  - candidate DOM elements for UI automation (P2)
 * No tokens/secrets are printed.
 */
const { chromium } = require("playwright");

const CDP = process.env.CDP_URL || "http://127.0.0.1:9222";

(async () => {
  const browser = await chromium.connectOverCDP(CDP);
  const out = { contexts: [], renderer: null, p1: null, p2: null };
  try {
    const contexts = browser.contexts();
    let renderer = null;
    for (const ctx of contexts) {
      for (const pg of ctx.pages()) {
        const url = pg.url();
        out.contexts.push({ url: url.slice(0, 120) });
        if (url.includes("renderer/index.html")) renderer = pg;
      }
    }
    if (!renderer) {
      out.error = "renderer page not found";
      console.log(JSON.stringify(out, null, 2));
      await browser.close();
      return;
    }
    out.renderer = renderer.url().slice(0, 140);

    // ---- P1: probe window for service handles (no calls, just shape) ----
    out.p1 = await renderer.evaluate(() => {
      const res = { topLevelKeys: [], candidates: {}, electronBridge: [] };
      try {
        const keys = Object.keys(window);
        res.topLevelKeys = keys.filter(k => /zcode|session|agent|api|service|ipc|electron|bridge|store|prompt/i.test(k)).slice(0, 60);
        const probe = (name) => {
          try {
            const v = window[name];
            if (v == null) return;
            const t = typeof v;
            const entry = { type: t };
            if (t === "object" || t === "function") {
              entry.ownKeys = Object.keys(v).slice(0, 40);
              const proto = Object.getPrototypeOf(v);
              if (proto) entry.protoKeys = Object.getOwnPropertyNames(proto).slice(0, 40);
            }
            res.candidates[name] = entry;
          } catch (e) { res.candidates[name] = { err: String(e).slice(0, 80) }; }
        };
        ["zcode", "zcodeSessionService", "sessionService", "$9", "api", "electronAPI",
         "electron", "ipcRenderer", "__ZCODE__", "store", "appStore"].forEach(probe);
        // search for any function named sendPrompt anywhere reachable shallowly
        const found = [];
        for (const k of keys) {
          try {
            const v = window[k];
            if (v && typeof v === "object") {
              for (const kk of Object.keys(v)) {
                if (/sendPrompt|sendMessage|sessionCreate|createSession/i.test(kk)) {
                  found.push(k + "." + kk + ":" + typeof v[kk]);
                }
              }
            }
          } catch {}
        }
        res.sendPromptLike = found.slice(0, 40);
      } catch (e) { res.err = String(e).slice(0, 120); }
      return res;
    });

    // ---- P2: probe DOM for chat input + send button ----
    out.p2 = await renderer.evaluate(() => {
      const res = {};
      const desc = (el) => el ? {
        tag: el.tagName, id: el.id || null,
        cls: (el.className && el.className.toString ? el.className.toString() : "").slice(0, 120),
        ph: el.getAttribute && el.getAttribute("placeholder"),
        testid: el.getAttribute && (el.getAttribute("data-testid") || el.getAttribute("data-test-id")),
        aria: el.getAttribute && el.getAttribute("aria-label"),
        role: el.getAttribute && el.getAttribute("role"),
        ce: el.getAttribute && el.getAttribute("contenteditable"),
      } : null;
      const textareas = Array.from(document.querySelectorAll("textarea")).map(desc);
      const editables = Array.from(document.querySelectorAll('[contenteditable="true"]')).map(desc);
      const buttons = Array.from(document.querySelectorAll("button")).map(desc)
        .filter(b => b && (/send|submit/i.test(JSON.stringify(b)) || b.testid));
      const testidEls = Array.from(document.querySelectorAll("[data-testid],[data-test-id]"))
        .map(el => el.getAttribute("data-testid") || el.getAttribute("data-test-id"))
        .filter(Boolean).slice(0, 60);
      res.textareas = textareas;
      res.editables = editables;
      res.sendButtons = buttons.slice(0, 20);
      res.testids = Array.from(new Set(testidEls));
      res.bodyText = (document.body.innerText || "").slice(0, 300);
      return res;
    });

    console.log(JSON.stringify(out, null, 2));
  } catch (e) {
    console.log("PROBE_ERR " + (e && e.stack ? e.stack : e));
  } finally {
    await browser.close();
  }
})();
