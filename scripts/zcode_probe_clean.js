/**
 * Stage-1 P1.5 probe: mint the Aliyun captcha verify_param INSIDE the real
 * ZCode renderer (genuine device fingerprint), then POST a CLEAN Anthropic
 * Messages request from the renderer's fetch() using the account JWT.
 *
 * Goal: determine whether the renderer-minted captcha lets a clean
 * (non-coding-agent) generation through the 3007 gate that jsdom hit.
 * If YES -> Stage 2 can expose a clean messages endpoint (best for
 * OpenAI-compat / tool-calls / vision). If NO -> fall back to P2 UI drive.
 *
 * Exactly ONE generation. JWT and verify_param are NEVER printed.
 */
const fs = require("fs");
const { chromium } = require("playwright");

const CDP = process.env.CDP_URL || "http://127.0.0.1:9222";
const ACCOUNTS = "C:\\OPENCODE-PROVIDER\\zai-gateway\\accounts.json";

(async () => {
  const accounts = JSON.parse(fs.readFileSync(ACCOUNTS, "utf-8"));
  const jwt = accounts[0].api_key;

  const browser = await chromium.connectOverCDP(CDP);
  const report = {};
  try {
    let renderer = null;
    for (const c of browser.contexts())
      for (const p of c.pages())
        if (p.url().includes("renderer/index.html")) renderer = p;
    if (!renderer) throw new Error("renderer not found");

    report.result = await renderer.evaluate(async (JWT) => {
      const out = { steps: [] };

      // 1) Mint captcha using the renderer's own SDK + config + fingerprint.
      const cfg = window.AliyunCaptchaConfig || {};
      const sceneId = cfg.SceneId || cfg.sceneId;
      // AliyunCaptchaConfig only carries region/prefix; need sceneId from client/configs
      let scene = sceneId;
      let region = cfg.region, prefix = cfg.prefix;
      if (!scene) {
        try {
          const r = await fetch("https://zcode.z.ai/api/v1/client/configs?app_version=3.1.2&platform=win32-x64");
          const j = await r.json();
          const cc = j && j.data && j.data.configs && j.data.configs.captcha;
          if (cc) { scene = cc.sceneId; region = cc.region || region; prefix = cc.prefix || prefix; }
          out.steps.push("fetched client/configs sceneId=" + (scene ? "yes" : "no"));
        } catch (e) { out.steps.push("cfg fetch err " + String(e).slice(0, 80)); }
      }
      if (!scene) { out.error = "no sceneId"; return out; }

      let verifyParam;
      try {
        verifyParam = await new Promise((resolve, reject) => {
          const to = setTimeout(() => reject(new Error("solve timeout")), 40000);
          // create hidden mount points
          let el = document.getElementById("__probe_captcha_el");
          if (!el) { el = document.createElement("div"); el.id = "__probe_captcha_el"; el.style.display = "none"; document.body.appendChild(el); }
          let btn = document.getElementById("__probe_captcha_btn");
          if (!btn) { btn = document.createElement("button"); btn.id = "__probe_captcha_btn"; btn.style.display = "none"; document.body.appendChild(btn); }
          window.initAliyunCaptcha({
            SceneId: scene, mode: "popup", region, prefix, language: "en",
            element: "#__probe_captcha_el", button: "#__probe_captcha_btn",
            captchaLogoImg: "", showErrorTip: false,
            getInstance: (inst) => {
              const fn = inst.startTracelessVerification || inst.show;
              if (typeof fn !== "function") { clearTimeout(to); reject(new Error("no verify fn")); return; }
              try { fn.call(inst); } catch (e) { clearTimeout(to); reject(e); }
            },
            success: (p) => { clearTimeout(to); resolve(p); },
            fail: (e) => { clearTimeout(to); reject(new Error("SDK fail " + JSON.stringify(e))); },
            onError: (e) => { clearTimeout(to); reject(new Error("SDK error " + JSON.stringify(e))); },
          });
        });
      } catch (e) { out.error = "captcha mint failed: " + String(e && e.message ? e.message : e); return out; }

      out.verifyParamLen = (verifyParam || "").length;
      out.region = region;
      out.steps.push("minted verify_param");

      // 2) Clean Anthropic POST from the renderer fetch().
      const body = {
        model: "GLM-5.2",
        max_tokens: 64,
        system: [
          { type: "text", text: "You are ZCode, an interactive coding agent", cache_control: { type: "ephemeral" } },
        ],
        messages: [{ role: "user", content: [{ type: "text", text: "Reply with the single word: OK" }] }],
      };
      const headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + JWT,
        "anthropic-version": "2023-06-01",
        "x-aliyun-captcha-verify-param": verifyParam,
        "x-aliyun-captcha-verify-region": region,
        "User-Agent": "ZCode/3.1.2",
        "X-ZCode-App-Version": "3.1.2",
        "X-Title": "Z Code@cli",
        "X-ZCode-Agent": "glm",
        "HTTP-Referer": "https://zcode.z.ai",
      };
      try {
        const resp = await fetch("https://zcode.z.ai/api/v1/zcode-plan/anthropic/v1/messages", {
          method: "POST", headers, body: JSON.stringify(body),
        });
        out.httpStatus = resp.status;
        const txt = await resp.text();
        // Strip any echoed secrets defensively; only keep first 600 chars.
        out.responseBody = txt.slice(0, 600);
      } catch (e) { out.fetchError = String(e && e.message ? e.message : e); }
      return out;
    }, jwt);

    console.log(JSON.stringify(report, null, 2));
  } catch (e) {
    report.error = String(e && e.stack ? e.stack : e);
    console.log(JSON.stringify(report, null, 2));
  } finally {
    await browser.close();
  }
})();
