/**
 * ZCode-Plan Aliyun captcha solver.
 *
 * Mints the single-use `x-aliyun-captcha-verify-param` header required by the
 * zcode-plan generation endpoint, by executing the Aliyun Captcha JS SDK in
 * jsdom (mirrors TriDefender/zcode-api src/proxy/captcha.ts).
 *
 * VERIFIED 2026-06: this solver successfully minted a 280-char verify_param
 * against the live account and got the upstream PAST the captcha gate
 * (HTTP 403 code 3007 "captcha verify failed" -> request accepted, advancing
 * to body-level validation).
 *
 * Runtime dependencies (NOT bundled with the pure-Python gateway):
 *   - Node.js (tested on v22)
 *   - npm package: jsdom@24
 *   - the Aliyun Captcha SDK text (AliyunCaptcha.js), fetched from
 *     TriDefender/zcode-api src/proxy/AliyunCaptcha.js.txt and placed alongside
 *     this script as AliyunCaptcha.js
 *
 * Two modes:
 *
 *   1. MACHINE mode (used by the gateway, zai/captcha.py):
 *        node scripts/zcode_captcha_solve.js --json
 *      Optionally accepts the captcha config on stdin as JSON
 *      ({sceneId,prefix,region,enabled}); if absent it fetches client/configs
 *      itself. It mints exactly ONE verify_param and prints a SINGLE line of
 *      JSON to stdout, then exits:
 *        success: {"ok":true,"verify_param":"<...>","region":"<...>"}
 *        failure: {"ok":false,"error":"<message>"}
 *      Exit code 0 on success, non-zero on failure. NB: the verify_param is a
 *      single-use secret; nothing else is printed to stdout in this mode.
 *
 *   2. MANUAL/PROBE mode (out-of-band evidence, default when --json absent):
 *        ZJWT=<zcode_jwt> node scripts/zcode_captcha_solve.js
 *      Solves a captcha AND fires one generation probe, logging the result.
 *
 * See config.ROUTE_GENERATION_VIA_ZCODE_PLAN and zai/zcode_plan.py for the
 * Python-side request builder this feeds.
 */
const fs = require("fs");
const { JSDOM, VirtualConsole } = require("jsdom");

const SDK = fs.readFileSync(__dirname + "/AliyunCaptcha.js", "utf-8");
const JWT = process.env.ZJWT;
const APP_VER = "3.1.2";
const FAKE_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

const JSON_MODE = process.argv.includes("--json");

function applyPolyfills(window) {
  window.matchMedia = () => ({ matches:false, media:"", onchange:null, addListener(){}, removeListener(){}, addEventListener(){}, removeEventListener(){}, dispatchEvent(){return false;} });
  const proto = window.HTMLCanvasElement.prototype;
  proto.getContext = function(type){
    if(/webgl/i.test(type)) return { canvas:this, getParameter:()=>"Intel Inc.", getExtension:()=>null, getSupportedExtensions:()=>["WEBGL_debug_renderer_info"], getContextAttributes:()=>({}), getShaderPrecisionFormat:()=>({precision:23,rangeMin:127,rangeMax:127}) };
    return { canvas:this, fillRect(){}, clearRect(){}, getImageData:(x,y,w=1,h=1)=>({data:new Uint8ClampedArray(w*h*4)}), putImageData(){}, createImageData:(w=1,h=1)=>({data:new Uint8ClampedArray(w*h*4)}), setTransform(){}, transform(){}, drawImage(){}, save(){}, restore(){}, beginPath(){}, moveTo(){}, lineTo(){}, bezierCurveTo(){}, quadraticCurveTo(){}, closePath(){}, clip(){}, stroke(){}, fill(){}, arc(){}, rect(){}, ellipse(){}, translate(){}, scale(){}, rotate(){}, fillText(){}, strokeText(){}, measureText:(t)=>({width:(""+t).length*8}), createLinearGradient:()=>({addColorStop(){}}), createRadialGradient:()=>({addColorStop(){}}), createPattern:()=>({}), isPointInPath:()=>false, font:"10px sans-serif", textBaseline:"alphabetic", textAlign:"start", fillStyle:"#000", strokeStyle:"#000", globalAlpha:1, lineWidth:1, shadowBlur:0, shadowColor:"" };
  };
  proto.toDataURL = () => "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
  proto.toBlob = (cb)=>cb&&cb(null);
  window.Worker = class { postMessage(){} terminate(){} addEventListener(){} removeEventListener(){} onmessage=null; onerror=null; };
  window.OffscreenCanvas = class { constructor(w,h){this.width=w;this.height=h;} getContext(){return proto.getContext.call(this);} };
  try { Object.defineProperty(window.document,"hidden",{value:false,configurable:true}); Object.defineProperty(window.document,"visibilityState",{value:"visible",configurable:true}); } catch {}
  const nav = window.navigator;
  for (const [k,v] of Object.entries({ userAgent:FAKE_UA, platform:"Win32", language:"en-US", languages:["en-US","en"], vendor:"Google Inc.", webdriver:false, hardwareConcurrency:8, deviceMemory:8, maxTouchPoints:0, cookieEnabled:true, plugins:{length:3,item:()=>null,namedItem:()=>null,refresh(){}}, mimeTypes:{length:0,item:()=>null,namedItem:()=>null} })) { try { Object.defineProperty(nav,k,{value:v,configurable:true}); } catch {} }
  window.screen = { width:1920, height:1080, availWidth:1920, availHeight:1040, colorDepth:24, pixelDepth:24 };
  window.chrome = { runtime:{} }; window.outerWidth=1920; window.outerHeight=1080; window.innerWidth=1280; window.innerHeight=720; window.devicePixelRatio=1;
}

function waitFor(cond, ms){ return new Promise((res,rej)=>{ const s=Date.now(); const id=setInterval(()=>{ let ok=false; try{ok=cond();}catch{} if(ok){clearInterval(id);res();} else if(Date.now()-s>ms){clearInterval(id);rej(new Error("SDK load timeout"));} },80); }); }

async function fetchCfg(){
  const r = await fetch(`https://zcode.z.ai/api/v1/client/configs?app_version=${APP_VER}&platform=win32-x64`);
  const j = await r.json();
  return j?.data?.configs?.captcha ?? null;
}

async function solve(cfg){
  const vc = new VirtualConsole();
  const sdkSafe = SDK.replace(/<\/script>/gi,"<\\/script>");
  const html = `<!DOCTYPE html><html><head></head><body><div id="captcha-element"></div><button id="captcha-button"></button><script>${sdkSafe}</script></body></html>`;
  const dom = new JSDOM(html, { url:"https://zcode.z.ai/", runScripts:"dangerously", resources:"usable", pretendToBeVisual:true, virtualConsole:vc,
    beforeParse(window){ applyPolyfills(window); window.AliyunCaptchaConfig={region:cfg.region,prefix:cfg.prefix}; } });
  const w = dom.window;
  await waitFor(()=>typeof w.initAliyunCaptcha==="function", 20000);
  return await new Promise((resolve,reject)=>{
    const to=setTimeout(()=>reject(new Error("solve timeout")),40000);
    w.initAliyunCaptcha({ SceneId:cfg.sceneId, mode:"popup", region:cfg.region, prefix:cfg.prefix, language:"en",
      element:"#captcha-element", button:"#captcha-button", captchaLogoImg:"", showErrorTip:false,
      getInstance:(inst)=>{ const fn=inst.startTracelessVerification||inst.show; if(typeof fn!=="function"){clearTimeout(to);reject(new Error("no verify fn"));return;} try{fn.call(inst);}catch(e){clearTimeout(to);reject(e);} },
      success:(p)=>{clearTimeout(to);resolve(p);},
      fail:(e)=>{clearTimeout(to);reject(new Error("SDK fail "+JSON.stringify(e)));},
      onError:(e)=>{clearTimeout(to);reject(new Error("SDK error "+JSON.stringify(e)));},
    });
  });
}

// Read JSON config passed by the gateway on stdin (optional). Resolves to the
// parsed object or null if stdin is empty / not valid JSON.
function readStdinConfig(){
  return new Promise((resolve)=>{
    if (process.stdin.isTTY) { resolve(null); return; }
    let buf = "";
    let settled = false;
    const done = () => { if(settled) return; settled = true;
      const t = buf.trim();
      if(!t){ resolve(null); return; }
      try { resolve(JSON.parse(t)); } catch { resolve(null); }
    };
    process.stdin.setEncoding("utf-8");
    process.stdin.on("data", (d)=>{ buf += d; });
    process.stdin.on("end", done);
    process.stdin.on("error", done);
    // Safety: if no stdin arrives quickly, proceed without it.
    setTimeout(done, 1500);
  });
}

// MACHINE mode: mint exactly one verify_param, print one JSON line, exit.
async function runJsonMode(){
  let out;
  try {
    let cfg = await readStdinConfig();
    if (!cfg || !cfg.sceneId) {
      cfg = await fetchCfg();
    }
    if (!cfg || !cfg.sceneId) {
      out = { ok:false, error:"no captcha config (missing sceneId)" };
    } else {
      const param = await solve(cfg);
      if (typeof param !== "string" || !param) {
        out = { ok:false, error:"solver returned empty verify_param" };
      } else {
        out = { ok:true, verify_param:param, region:cfg.region };
      }
    }
  } catch(e) {
    out = { ok:false, error:String(e && e.message ? e.message : e) };
  }
  // Exactly one line of JSON on stdout; nothing else.
  process.stdout.write(JSON.stringify(out) + "\n");
  process.exit(out.ok ? 0 : 2);
}

// MANUAL/PROBE mode: solve + one generation probe (out-of-band evidence).
async function runProbeMode(){
  const cfg = await fetchCfg();
  console.log("captcha cfg:", JSON.stringify(cfg));
  if(!cfg||!cfg.enabled){ console.log("captcha disabled?!"); }
  let param;
  try { param = await solve(cfg); }
  catch(e){ console.log("SOLVE FAILED:", e.message); process.exit(2); }
  console.log("verifyParam len:", param.length, "region:", cfg.region);

  const ident = { "User-Agent":`ZCode/${APP_VER}`, "X-ZCode-App-Version":APP_VER, "X-Title":"Z Code@cli", "X-ZCode-Agent":"glm", "HTTP-Referer":"https://zcode.z.ai" };
  const zsys = [
    {type:"text",text:"You are ZCode, an interactive coding agent",cache_control:{type:"ephemeral"}},
    {type:"text",text:"\nYou are an interactive ZCode agent that helps users with software engineering tasks.\n\n# Harness\n- Reference code as `file_path:line_number`.",cache_control:{type:"ephemeral"}},
  ];
  const body = { model:"glm-5.2", max_tokens:64, system:zsys, messages:[{role:"user",content:"Reply with the single word: OK"}] };
  const r = await fetch("https://zcode.z.ai/api/v1/zcode-plan/anthropic/v1/messages", {
    method:"POST",
    headers:{ "Content-Type":"application/json", "Authorization":`Bearer ${JWT}`, "anthropic-version":"2023-06-01",
              "x-aliyun-captcha-verify-param":param, "x-aliyun-captcha-verify-region":cfg.region, ...ident },
    body: JSON.stringify(body),
  });
  const txt = await r.text();
  console.log("GEN HTTP", r.status);
  console.log(txt.slice(0,800));
}

(async()=>{
  if (JSON_MODE) {
    await runJsonMode();
  } else {
    await runProbeMode();
  }
})().catch((e)=>{
  if (JSON_MODE) {
    process.stdout.write(JSON.stringify({ ok:false, error:String(e && e.message ? e.message : e) }) + "\n");
  } else {
    console.log("FATAL:", e && e.message ? e.message : e);
  }
  process.exit(2);
});
