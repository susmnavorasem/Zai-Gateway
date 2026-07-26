const { chromium } = require("playwright");
const CDP = "http://127.0.0.1:9222";
(async () => {
  const b = await chromium.connectOverCDP(CDP);
  let renderer = null;
  for (const ctx of b.contexts())
    for (const pg of ctx.pages())
      if (pg.url().includes("renderer/index.html")) renderer = pg;
  if (!renderer) { console.log("no renderer"); process.exit(1); }
  const cdp = await renderer.context().newCDPSession(renderer);
  await cdp.send("Network.enable");
  console.log("Network interceptor armed — capturing ALL requests...");
  cdp.on("Network.requestWillBeSent", (e) => {
    const url = e.request.url;
    // Capture zcode-plan, billing, anthropic, balance, messages — anything to z.ai
    if (url.includes("zcode.z.ai") || url.includes("api.z.ai") || url.includes("zcode-plan") || url.includes("anthropic")) {
      const headers = e.request.headers || {};
      const keys = Object.keys(headers);
      console.log("=== REQUEST ===");
      console.log("URL: " + url.substring(0, 120));
      console.log("Method: " + e.request.method);
      console.log("Header keys: " + keys.join(", "));
      // Print each header (masked secrets)
      for (const [k, v] of Object.entries(headers)) {
        const lk = k.toLowerCase();
        if (/authorization|captcha|token|jwt|secret|api-key/.test(lk)) {
          console.log("  " + k + ": <masked len=" + String(v).length + ">");
        } else {
          console.log("  " + k + ": " + v);
        }
      }
    }
  });
  // Keep alive 120s
  await new Promise(r => setTimeout(r, 120000));
  await b.close();
})();
