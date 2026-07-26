/* ==========================================================================
   ZAI Gateway Dashboard - client logic
   - Session auth: key held in sessionStorage ("zai_key"), sent as a Bearer
     header on HTMX/fetch; a signed cookie authorizes top-level + SSE requests.
   - SSE live updates with an HTMX 30s poll fallback (poll is disabled while
     SSE is connected and re-enabled when it drops past a grace window).
   - Countdown timers for quota resets.
   - Theme toggle (persisted).
   - Force Switch / Refresh Quota / Refresh All / Add Account actions.
   No framework.
   ========================================================================== */
(function () {
  "use strict";

  var CFG = window.ZAI || {};
  var SESSION_KEY = "zai_key";

  function getKey() {
    try {
      return sessionStorage.getItem(SESSION_KEY) || "";
    } catch (e) {
      return "";
    }
  }
  function setKey(k) {
    try {
      if (k) sessionStorage.setItem(SESSION_KEY, k);
      else sessionStorage.removeItem(SESSION_KEY);
    } catch (e) {}
  }

  var authHeaders = function (extra) {
    var h = {};
    var k = getKey();
    if (k) h.Authorization = "Bearer " + k;
    if (extra) {
      for (var key in extra) h[key] = extra[key];
    }
    return h;
  };

  function isAuthError(status) {
    return status === 401 || status === 403;
  }

  // Central handler for an auth failure on any request: drop the stored key,
  // stop the live stream, and surface the login overlay to re-authenticate.
  function handleUnauthorized() {
    setKey("");
    stopSSE();
    showLogin();
  }

  // ---- helpers -------------------------------------------------------------

  function $(sel, root) {
    return (root || document).querySelector(sel);
  }
  function $all(sel, root) {
    return Array.prototype.slice.call((root || document).querySelectorAll(sel));
  }

  function toast(msg, kind) {
    var box = $("#toasts");
    if (!box) return;
    var el = document.createElement("div");
    el.className = "toast " + (kind || "");
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(function () {
      el.style.opacity = "0";
      el.style.transition = "opacity .3s";
      setTimeout(function () {
        if (el.parentNode) el.parentNode.removeChild(el);
      }, 300);
    }, 3500);
  }

  function setBusy(btn, on) {
    if (!btn) return;
    if (on) {
      btn.classList.add("is-busy");
      btn.disabled = true;
    } else {
      btn.classList.remove("is-busy");
      btn.disabled = false;
    }
  }

  // Format seconds -> "2h 14m" / "8m 03s" / "Expired".
  function fmtCountdown(secs) {
    if (secs === null || secs === undefined || isNaN(secs)) return "\u2014";
    secs = Math.max(0, Math.floor(secs));
    if (secs <= 0) return "due";
    var d = Math.floor(secs / 86400);
    var h = Math.floor((secs % 86400) / 3600);
    var m = Math.floor((secs % 3600) / 60);
    var s = secs % 60;
    if (d > 0) return d + "d " + h + "h";
    if (h > 0) return h + "h " + (m < 10 ? "0" + m : m) + "m";
    if (m > 0) return m + "m " + (s < 10 ? "0" + s : s) + "s";
    return s + "s";
  }

  // ---- countdown timers ----------------------------------------------------

  function tickCountdowns() {
    var now = Date.now() / 1000;
    $all(".countdown[data-reset-epoch]").forEach(function (el) {
      var epoch = parseFloat(el.getAttribute("data-reset-epoch"));
      if (isNaN(epoch) || epoch <= 0) {
        el.textContent = "\u2014";
        return;
      }
      var remaining = epoch - now;
      el.textContent = "resets in " + fmtCountdown(remaining);
      el.classList.toggle("soon", remaining > 0 && remaining < 600);
    });
  }
  setInterval(tickCountdowns, 1000);

  // ---- account card rendering (used by SSE) --------------------------------

  function pctClass(p) {
    if (p >= 90) return "crit";
    if (p >= 70) return "warn";
    return "ok";
  }

  function fmtNum(n) {
    if (n === null || n === undefined) return "\u2014";
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
    return String(n);
  }

  // Create a <b> with text set safely (never via innerHTML).
  function bold(text) {
    var b = document.createElement("b");
    b.textContent = text;
    return b;
  }

  // Remove all children of a node.
  function clearNode(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function statusOf(acc) {
    if (!acc.enabled) return ["disabled", "\u26AA DISABLED"];
    if (acc.circuit_state === "open") return ["circuit_open", "\uD83D\uDD34 CIRCUIT_OPEN"];
    if (acc.is_current && !acc.quota_exhausted) return ["active", "\uD83D\uDFE2 ACTIVE"];
    return ["standby", "\uD83D\uDFE1 STANDBY"];
  }

  // Update one quota block in-place from a window object.
  function applyWindow(card, key, win) {
    var block = $('[data-quota="' + key + '"]', card);
    if (!block) return;
    var bar = $(".bar > span", block);
    var pctEl = $(".pct", block);
    var nums = $(".nums", block);
    var cd = $(".countdown", block);

    if (!win) {
      block.classList.add("empty");
      if (pctEl) {
        pctEl.textContent = "\u2014";
        pctEl.className = "pct";
      }
      if (bar) bar.style.width = "0%";
      if (nums) nums.textContent = "no data";
      if (cd) {
        cd.removeAttribute("data-reset-epoch");
        cd.textContent = "\u2014";
      }
      return;
    }

    block.classList.remove("empty");
    // Floor to match the server-side template (round(0, 'floor')) so a value
    // never renders as e.g. 70% here and 69% after a server refresh.
    var p = Math.floor(win.percentage || 0);
    var cls = pctClass(p);
    if (bar) {
      bar.style.width = Math.min(100, p) + "%";
      bar.className = cls;
    }
    if (pctEl) {
      pctEl.textContent = p + "%";
      pctEl.className = "pct " + cls;
    }
    if (nums) {
      // Build with DOM nodes (textContent) so account-derived numbers can never
      // be interpreted as HTML. Mirrors the _account_card.html markup.
      clearNode(nums);
      if (key === "web") {
        nums.appendChild(document.createTextNode("Used "));
        nums.appendChild(bold(fmtNum(win.used)));
        nums.appendChild(document.createTextNode(" / "));
        nums.appendChild(bold(fmtNum(win.limit)));
      } else {
        nums.appendChild(document.createTextNode("Used "));
        nums.appendChild(bold(fmtNum(win.used)));
        nums.appendChild(document.createTextNode(" \u00B7 Left "));
        nums.appendChild(bold(fmtNum(win.remaining)));
        nums.appendChild(document.createTextNode(" \u00B7 Limit "));
        nums.appendChild(bold(fmtNum(win.limit)));
      }
    }
    if (cd) {
      if (win.seconds_until_reset !== null && win.seconds_until_reset !== undefined) {
        var epoch = Date.now() / 1000 + win.seconds_until_reset;
        cd.setAttribute("data-reset-epoch", epoch.toFixed(0));
      } else {
        cd.removeAttribute("data-reset-epoch");
        cd.textContent = "\u2014";
      }
    }
  }

  // Patch an existing card from a fresh account object (no full re-render).
  function patchCard(acc) {
    var card = $('[data-account-id="' + cssEscape(acc.id) + '"]');
    if (!card) return false;

    var st = statusOf(acc);
    var badge = $(".badge", card);
    if (badge) {
      badge.className = "badge " + st[0];
      badge.textContent = st[1];
    }
    card.classList.toggle("is-current", !!acc.is_current);

    var q = acc.quota || {};
    applyWindow(card, "session", q.session);
    applyWindow(card, "weekly", q.weekly);
    applyWindow(card, "web", q.time_limit);

    var planTag = $(".tag.plan", card);
    if (planTag && q.plan && q.plan !== "unknown") {
      planTag.textContent = prettyPlan(q.plan);
    }

    var exTag = $(".tag.exhausted", card);
    if (acc.quota_exhausted && !exTag) {
      var tags = $(".tags", card);
      if (tags) {
        exTag = document.createElement("span");
        exTag.className = "tag exhausted";
        exTag.textContent = "EXHAUSTED";
        tags.appendChild(exTag);
      }
    } else if (!acc.quota_exhausted && exTag) {
      exTag.parentNode.removeChild(exTag);
    }

    var errEl = $(".quota-error", card);
    if (q.ok === false && q.error) {
      if (!errEl) {
        errEl = document.createElement("div");
        errEl.className = "quota-error";
        var quotas = $(".quotas", card);
        if (quotas) card.insertBefore(errEl, quotas);
      }
      errEl.textContent = "Quota fetch failed: " + q.error;
    } else if (errEl) {
      errEl.parentNode.removeChild(errEl);
    }

    card.classList.remove("flash");
    void card.offsetWidth;
    card.classList.add("flash");
    tickCountdowns();
    return true;
  }

  function prettyPlan(p) {
    if (!p) return "\u2014";
    var s = String(p).toLowerCase();
    if (s === "pro") return "Pro";
    if (s === "lite") return "Lite";
    if (s === "standard" || s === "std") return "Standard";
    return p.charAt(0).toUpperCase() + p.slice(1);
  }

  function cssEscape(s) {
    if (window.CSS && CSS.escape) return CSS.escape(s);
    return String(s).replace(/["\\\]\[\.#:]/g, "\\$&");
  }

  // ---- SSE live stream -----------------------------------------------------

  var es = null;
  var sseEverConnected = false;
  var offlineTimer = null;
  var pollFallbackTimer = null;
  var OFFLINE_THRESHOLD_MS = 5000;

  var liveEl = function () {
    return $("#live-indicator");
  };

  // mode: "connecting" | "on" | "reconnecting" | "poll" | "offline"
  function setLive(mode) {
    var el = liveEl();
    if (!el) return;
    el.className = "live " + mode;
    el.textContent =
      mode === "on"
        ? "Live"
        : mode === "connecting"
        ? "Connecting\u2026"
        : mode === "reconnecting"
        ? "Reconnecting\u2026"
        : mode === "poll"
        ? "Polling"
        : "Offline";
  }

  // Update the header "Current" account value from an SSE / refresh frame.
  function setCurrentAccount(id) {
    var v = $("#current-account .v");
    if (v) v.textContent = id || "-";
  }

  // ---- HTMX poll control (avoid double-update churn vs SSE) ----------------

  function setPolling(on) {
    var grid = $("#account-grid");
    if (!grid || !window.htmx) return;
    if (on) {
      var trig = grid.getAttribute("data-poll-trigger") || "every 30s";
      if (grid.getAttribute("hx-trigger") !== trig) {
        grid.setAttribute("hx-trigger", trig);
        window.htmx.process(grid);
      }
    } else if (grid.getAttribute("hx-trigger") !== "none") {
      grid.setAttribute("hx-trigger", "none");
      window.htmx.process(grid);
    }
  }

  function startPollFallback() {
    if (pollFallbackTimer) return;
    pollFallbackTimer = setInterval(refreshGridPartial, 30000);
    refreshGridPartial();
  }
  function stopPollFallback() {
    if (pollFallbackTimer) {
      clearInterval(pollFallbackTimer);
      pollFallbackTimer = null;
    }
  }

  function refreshGridPartial() {
    var grid = $("#account-grid");
    if (!grid) return;
    fetch(CFG.gridUrl || "/dashboard/grid", { headers: authHeaders() })
      .then(function (r) {
        if (isAuthError(r.status)) {
          handleUnauthorized();
          throw new Error("unauthorized");
        }
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.text();
      })
      .then(function (html) {
        grid.innerHTML = html;
        tickCountdowns();
      })
      .catch(function () {});
  }

  function enterDegraded() {
    if (offlineTimer) return;
    setLive("reconnecting");
    offlineTimer = setTimeout(function () {
      offlineTimer = null;
      setLive(window.htmx ? "poll" : "offline");
      setPolling(true);
      if (!window.htmx) startPollFallback();
    }, OFFLINE_THRESHOLD_MS);
  }
  function exitDegraded() {
    if (offlineTimer) {
      clearTimeout(offlineTimer);
      offlineTimer = null;
    }
    stopPollFallback();
    setPolling(false);
  }

  function stopSSE() {
    if (es) {
      try {
        es.close();
      } catch (e) {}
      es = null;
    }
    exitDegraded();
  }

  function startSSE() {
    if (!window.EventSource) {
      setLive("poll");
      setPolling(true);
      return;
    }
    setLive(sseEverConnected ? "reconnecting" : "connecting");
    try {
      // Same-origin EventSource: the signed session cookie (path=/dashboard)
      // authorizes the stream; EventSource cannot send custom headers.
      es = new EventSource(CFG.streamUrl || "/dashboard/stream");
    } catch (e) {
      enterDegraded();
      return;
    }

    es.addEventListener("open", function () {
      sseEverConnected = true;
      setLive("on");
      exitDegraded();
    });

    es.addEventListener("accounts", function (ev) {
      try {
        var data = JSON.parse(ev.data);
        setCurrentAccount(data.current_account_id);
        var list = data.accounts || [];
        list.forEach(patchCard);
      } catch (e) {}
    });

    es.addEventListener("error", function () {
      // EventSource auto-reconnects. Reflect transient state immediately and
      // only escalate to Offline/Polling after the grace window.
      if (!es || es.readyState === EventSource.CLOSED) {
        enterDegraded();
      } else {
        if (!offlineTimer) setLive("reconnecting");
        enterDegraded();
      }
    });
  }

  // ---- admin write actions -------------------------------------------------

  function postAdmin(url, btn, okMsg) {
    setBusy(btn, true);
    return fetch(url, { method: "POST", headers: authHeaders() })
      .then(function (r) {
        if (isAuthError(r.status)) {
          handleUnauthorized();
          throw new Error("Session expired");
        }
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json().catch(function () {
          return {};
        });
      })
      .then(function (res) {
        toast(okMsg, "ok");
        return res;
      })
      .catch(function (err) {
        toast("Failed: " + err.message, "err");
        throw err;
      })
      .finally(function () {
        setBusy(btn, false);
      });
  }

  function refreshCardPartial(accountId) {
    var url = (CFG.partialUrl || "/dashboard/partial/account/") + encodeURIComponent(accountId);
    return fetch(url, { headers: authHeaders() })
      .then(function (r) {
        if (isAuthError(r.status)) {
          handleUnauthorized();
          throw new Error("Session expired");
        }
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.text();
      })
      .then(function (html) {
        var card = $('[data-account-id="' + cssEscape(accountId) + '"]');
        if (!card) return;
        var tmp = document.createElement("div");
        tmp.innerHTML = html.trim();
        var fresh = tmp.firstElementChild;
        if (fresh) {
          card.replaceWith(fresh);
          fresh.classList.add("flash");
          tickCountdowns();
        }
      });
  }

  function onClick(e) {
    var t = e.target.closest("[data-action]");
    if (!t) return;
    var action = t.getAttribute("data-action");
    var id = t.getAttribute("data-account-id");

    if (action === "switch") {
      e.preventDefault();
      postAdmin(CFG.adminBase + "/accounts/" + encodeURIComponent(id) + "/switch", t, "Switched to " + id)
        .then(function () {
          return refreshAll(null, true);
        })
        .catch(function () {});
    } else if (action === "refresh-one") {
      e.preventDefault();
      // Per-account refresh: hit the dedicated endpoint and patch just this
      // card from the returned snapshot (falls back to a partial fetch).
      postAdmin(
        CFG.adminBase + "/accounts/" + encodeURIComponent(id) + "/refresh",
        t,
        "Quota refreshed: " + id
      )
        .then(function (res) {
          if (res) setCurrentAccount(res.current_account_id);
          if (res && res.account) {
            if (!patchCard(res.account)) return refreshCardPartial(id);
          } else {
            return refreshCardPartial(id);
          }
        })
        .catch(function () {});
    } else if (action === "refresh-all") {
      e.preventDefault();
      refreshAll(t, false);
    } else if (action === "open-modal") {
      e.preventDefault();
      openModal();
    } else if (action === "close-modal") {
      e.preventDefault();
      closeModal();
    } else if (action === "toggle-theme") {
      e.preventDefault();
      toggleTheme();
    }
  }

  function refreshAll(btn, silent) {
    return postAdmin(CFG.adminBase + "/accounts/refresh", btn, "All quotas refreshed")
      .then(function (res) {
        if (res) setCurrentAccount(res.current_account_id);
        if (res && res.accounts) {
          res.accounts.forEach(patchCard);
        }
        if (silent) {}
      })
      .catch(function () {});
  }

  // ---- Add Account modal ---------------------------------------------------

  function openModal() {
    var m = $("#add-modal");
    if (m) {
      m.classList.add("open");
      var first = $("input", m);
      if (first) setTimeout(function () { first.focus(); }, 50);
    }
  }
  function closeModal() {
    var m = $("#add-modal");
    if (m) {
      m.classList.remove("open");
      var err = $(".modal-error", m);
      if (err) err.classList.remove("show");
      var form = $("form", m);
      if (form) form.reset();
    }
  }

  function submitAdd(e) {
    e.preventDefault();
    var form = e.target;
    var err = $(".modal-error", form.closest(".modal"));
    var submitBtn = $('button[type="submit"]', form);

    var payload = {
      name: (form.name.value || "").trim(),
      api_key: (form.api_key.value || "").trim(),
      priority: parseInt(form.priority.value, 10) || 0,
      text_model: (form.text_model.value || "").trim(),
      vision_model: (form.vision_model.value || "").trim(),
    };

    if (!payload.api_key) {
      if (err) {
        err.textContent = "API key is required.";
        err.classList.add("show");
      }
      return;
    }

    setBusy(submitBtn, true);
    if (err) err.classList.remove("show");

    fetch(CFG.adminBase + "/accounts", {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(payload),
    })
      .then(function (r) {
        return r.json().then(function (body) {
          return { ok: r.ok, status: r.status, body: body };
        });
      })
      .then(function (res) {
        if (isAuthError(res.status)) {
          handleUnauthorized();
          throw new Error("Session expired");
        }
        if (!res.ok) {
          throw new Error(
            (res.body && (res.body.detail || res.body.error)) || "HTTP " + res.status
          );
        }
        toast("Account added: " + (res.body.id || payload.name), "ok");
        closeModal();
        setTimeout(function () {
          window.location.reload();
        }, 600);
      })
      .catch(function (e2) {
        if (err) {
          err.textContent = "Could not add account: " + e2.message;
          err.classList.add("show");
        }
      })
      .finally(function () {
        setBusy(submitBtn, false);
      });
  }

  // ---- theme ---------------------------------------------------------------

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("zai-theme", theme);
    } catch (e) {}
    var btn = $("[data-action='toggle-theme']");
    if (btn) btn.textContent = theme === "dark" ? "\u2600\uFE0F" : "\uD83C\uDF19";
  }
  function toggleTheme() {
    var cur = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(cur === "dark" ? "light" : "dark");
  }
  function initTheme() {
    var saved;
    try {
      saved = localStorage.getItem("zai-theme");
    } catch (e) {}
    if (saved !== "dark" && saved !== "light") {
      saved =
        window.matchMedia &&
        window.matchMedia("(prefers-color-scheme: dark)").matches
          ? "dark"
          : "light";
    }
    applyTheme(saved);
  }

  // ---- login / logout ------------------------------------------------------

  function showLogin() {
    var ov = $("#login-overlay");
    if (ov) {
      ov.classList.add("open");
      var f = $("#f-login-key", ov);
      if (f) setTimeout(function () { f.focus(); }, 50);
    }
  }
  function hideLogin() {
    var ov = $("#login-overlay");
    if (ov) ov.classList.remove("open");
  }

  function submitLogin(e) {
    e.preventDefault();
    var form = e.target;
    var err = $(".modal-error", form.closest(".modal"));
    var key = (form.api_key.value || "").trim();
    if (!key) return;
    if (err) err.classList.remove("show");

    fetch(CFG.loginUrl || "/dashboard/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ api_key: key }),
    })
      .then(function (r) {
        if (!r.ok) throw new Error("Invalid API key");
        setKey(key);
        hideLogin();
        window.location.reload();
      })
      .catch(function (e2) {
        if (err) {
          err.textContent = e2.message || "Login failed";
          err.classList.add("show");
        }
      });
  }

  function logout() {
    fetch(CFG.logoutUrl || "/dashboard/logout", {
      method: "POST",
      headers: authHeaders(),
    }).finally(function () {
      setKey("");
      window.location.reload();
    });
  }

  // Inject the Bearer header into every HTMX request from sessionStorage, and
  // surface the login overlay if HTMX hits an auth error.
  function wireHtmxAuth() {
    document.body.addEventListener("htmx:configRequest", function (evt) {
      var k = getKey();
      if (k) evt.detail.headers["Authorization"] = "Bearer " + k;
    });
    document.body.addEventListener("htmx:responseError", function (evt) {
      var xhr = evt.detail && evt.detail.xhr;
      if (xhr && isAuthError(xhr.status)) handleUnauthorized();
    });
  }

  // ---- boot ----------------------------------------------------------------

  document.addEventListener("click", function (e) {
    var t = e.target.closest("[data-action]");
    if (t && t.getAttribute("data-action") === "logout") {
      e.preventDefault();
      logout();
      return;
    }
    onClick(e);
  });
  document.addEventListener("submit", function (e) {
    if (e.target && e.target.id === "add-form") submitAdd(e);
    else if (e.target && e.target.id === "login-form") submitLogin(e);
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape") closeModal();
  });
  document.addEventListener("mousedown", function (e) {
    if (
      e.target &&
      e.target.classList.contains("modal-backdrop") &&
      e.target.id !== "login-overlay"
    ) {
      closeModal();
    }
  });

  initTheme();
  wireHtmxAuth();
  if (!getKey()) {
    showLogin();
  } else {
    tickCountdowns();
    // SSE is the live source; silence the HTMX 30s poll until SSE drops.
    setPolling(false);
    startSSE();
  }
})();
