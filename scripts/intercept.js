const { chromium } = require("playwright");
const CDP = "http://127.0.0.1:9222";
const TARGET = "zcode-plan";

(async () => {
  const b = await chromium.connectOverCDP(CDP);
  let renderer = null;
  for (const ctx of b.contexts())
    for (const pg of ctx.pages())
      if (pg.url().includes("renderer/index.html")) renderer = pg;
  if (!renderer) { console.log("no renderer"); process.exit(1); }
  
  const cdp = await renderer.context().newCDPSession(renderer);
  
  // Enable Fetch domain to intercept requests matching our target
  await cdp.send("Fetch.enable", {
    patterns: [{ urlPattern: "*zcode-plan*", requestStage: "Request" }]
  });
  
  console.log("Fetch interceptor armed. Waiting for generation request...");
  console.log("Now send a message in ZCode to trigger generation.");
  
  cdp.on("Fetch.requestPaused", (event) => {
    console.log("=== CAPTURED REQUEST ===");
    console.log("URL:", event.request.url);
    console.log("Method:", event.request.method);
    // Log ALL headers (masked)
    const headers = event.request.headers || {};
    for (const [k, v] of Object.entries(headers)) {
      const lk = k.toLowerCase();
      if (/authorization|captcha|token|jwt|secret|api-key/.test(lk)) {
        console.log(`  ${k}: <masked len=${String(v).length}>`);
      } else {
        console.log(`  ${k}: ${v}`);
      }
    }
    // Also check for headers not in the request object
    if (event.request.headers) {
      const allKeys = Object.keys(event.request.headers);
      console.log("ALL header keys:", allKeys.join(", "));
    }
    // Continue the request (don't block it)
    cdp.send("Fetch.continueRequest", { requestId: event.requestId }).catch(() => {});
  });
  
  // Keep alive for 120 seconds
  await new Promise(r => setTimeout(r, 120000));
  await b.close();
})();
