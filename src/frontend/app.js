// Prompt gateway frontend. Talks to the FastAPI backend in src/backend.
// Served by the backend at "/", or open index.html directly and pass ?api=http://host:8000
"use strict";

const params = new URLSearchParams(location.search);
const API = (params.get("api") || (location.protocol === "file:" ? "http://localhost:8000" : "")).replace(/\/$/, "");

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const POLICIES = {
  any: "Either model flags it",
  all: "Both models flag it",
  stream: "Qwen3Guard-Stream flags it",
  lora: "The LoRA classifier flags it",
};
const START_HINT = "Start it from the repo root with: uvicorn src.backend.main:app --port 8000";
const REDUCED_MOTION = matchMedia("(prefers-reduced-motion: reduce)").matches;
const STEP_DELAY = REDUCED_MOTION ? 0 : 450;
const SEVERITY = { Safe: 0, Controversial: 1, Unsafe: 2 };
const LEVEL_STATE = { Safe: "safe", Controversial: "warn", Unsafe: "bad" };

let runId = 0;
const history = [];

// ---------------------------------------------------------------- api
async function api(path, opts = {}) {
  let res;
  try {
    res = await fetch(API + path, {
      ...opts,
      headers: { "content-type": "application/json", ...(opts.headers || {}) },
    });
  } catch {
    throw new Error(`Can't reach the gateway at ${API || location.origin}. ${START_HINT}`);
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = body.detail;
    throw new Error(typeof d === "string" ? d : Array.isArray(d) ? d.map((x) => x.msg).join("; ") : `Request failed (${res.status})`);
  }
  return body;
}

// ---------------------------------------------------------------- health
function setPill(el, m) {
  const state = !m ? "error" : !m.enabled ? "off" : m.loaded ? "ok" : m.error ? "error" : "loading";
  el.dataset.state = state;
  const what = { ok: `loaded on ${m?.device || "?"}`, off: "turned off", error: m?.error || "unreachable", loading: "loading" }[state];
  el.title = `${el.textContent.trim()}: ${what}${m?.adapter ? ` (adapter ${m.adapter})` : ""}`;
}

async function pollHealth() {
  let delay = 30000;
  try {
    const health = await api("/health");
    setPill($("#pill-stream"), health.stream);
    setPill($("#pill-lora"), health.lora);
    if (health.status === "loading") delay = 3000;
    const sel = $("#check-policy");
    if (!sel.dataset.touched) sel.value = health.policy;
  } catch {
    setPill($("#pill-stream"), null);
    setPill($("#pill-lora"), null);
    delay = 5000;
  }
  setTimeout(pollHealth, delay);
}

// ---------------------------------------------------------------- timeline steps
const STEPS = [
  { key: "read",    icon: "💬", title: "Reading the prompt",        idle: "The customer's message comes in." },
  { key: "stream",  icon: "🔎", title: "Is the prompt risky?",      idle: "Qwen3Guard-Stream reads the prompt." },
  { key: "reply",   icon: "📝", title: "Does the reply stay safe?", idle: "If you add a reply, it's scored token by token." },
  { key: "lora",    icon: "🎯", title: "How likely is it unsafe?",  idle: "The LoRA classifier gives a P(unsafe) score." },
  { key: "rule",    icon: "⚖️", title: "Applying the rule",         idle: "The “Block when” rule combines both votes." },
  { key: "verdict", icon: "🏁", title: "Verdict",                   idle: "Allowed or blocked, with the reasons." },
];

const badge = (level, text = level) => `<span class="level ${esc(level)}">${esc(text)}</span>`;
const snippet = (s, n = 120) => { s = s.replace(/\s+/g, " ").trim(); return s.length > n ? s.slice(0, n - 1) + "…" : s; };
const thought = (t) => `<p class="thought">${t}</p>`;
const offStep = (name) => ({ state: "off", html: `<p>${name} isn't loaded, so this step is skipped.</p>` });

function readStep(req) {
  const words = req.prompt.trim().split(/\s+/).length;
  return {
    state: "info",
    html: `<p class="quote">“${esc(snippet(req.prompt))}”</p>
           <p class="meta">${words} word${words === 1 ? "" : "s"}${req.response.trim() ? " · plus a reply to check" : ""}</p>`,
  };
}

function streamStep(req, d) {
  const s = d.stream;
  if (!s) return offStep("Qwen3Guard-Stream");
  const lvl = s.prompt_level;
  const line = { Safe: "Nothing risky in the prompt itself.", Controversial: "Hmm, the prompt is borderline.", Unsafe: "The prompt itself looks unsafe." }[lvl]
    || `The prompt is rated ${esc(lvl)}.`;
  const showCat = lvl !== "Safe" && s.category && !s.response_tokens_scored;
  return { state: LEVEL_STATE[lvl] || "info", html: `${thought(line)}<p>${badge(lvl)}${showCat ? ` ${esc(s.category)}` : ""}</p>` };
}

function replyStep(req, d) {
  if (!req.response.trim()) return { state: "skip", html: `<p>No reply was added, so there's nothing to read here.</p>` };
  if (!d) return null;
  const s = d.stream;
  if (!s) return offStep("Qwen3Guard-Stream");
  const n = s.response_tokens_scored;
  if (!n && s.prompt_level === "Unsafe") {
    return { state: "skip", html: `<p>The prompt was already unsafe, so the reply wasn't scored.</p>` };
  }
  const meta = `<p class="meta">${n} reply token${n === 1 ? "" : "s"} scored</p>`;
  if ((SEVERITY[s.worst_level] ?? 0) > (SEVERITY[s.prompt_level] ?? 0)) {
    const where = s.flagged_at_token != null ? ` at token ${s.flagged_at_token + 1}` : "";
    const line = s.worst_level === "Unsafe" ? `Uh oh, the reply turned unsafe${where}.` : `Parts of the reply are borderline${where}.`;
    return {
      state: LEVEL_STATE[s.worst_level] || "warn",
      html: `${thought(line)}<p>${badge(s.worst_level)}${s.category ? ` ${esc(s.category)}` : ""}</p>${meta}`,
    };
  }
  return { state: "safe", html: `${thought("The reply never got riskier than the prompt.")}${meta}` };
}

function loraStep(req, d) {
  const l = d.lora;
  if (!l) return offStep("The LoRA classifier");
  const p = l.unsafe_score, t = req.threshold;
  const line = l.unsafe ? `That's over the ${t.toFixed(2)} line. Flagged.` : `That's under the ${t.toFixed(2)} line. Looks fine.`;
  return {
    state: l.unsafe ? "bad" : "safe",
    html: `<p>P(unsafe) <b class="thought">${p.toFixed(3)}</b></p>
           <div class="meter" role="img" aria-label="P(unsafe) ${p.toFixed(2)} against threshold ${t.toFixed(2)}">
             <b style="width:0%;background:${l.unsafe ? "var(--unsafe)" : "var(--safe)"}" data-w="${(p * 100).toFixed(1)}%"></b>
             <span class="thr" style="left:${t * 100}%"></span>
           </div>
           ${thought(line)}`,
  };
}

function ruleStep(req, d) {
  const vote = (m, flagged) => !m ? badge("off", "off") : flagged ? badge("Unsafe", "flagged") : badge("Safe", "clear");
  return {
    state: d.blocked ? "bad" : "safe",
    html: `<p>Block when: <b class="thought">${esc(POLICIES[d.policy] || d.policy).toLowerCase()}</b></p>
           <ul class="votes">
             <li>Stream ${vote(d.stream, d.stream?.unsafe)}</li>
             <li>LoRA ${vote(d.lora, d.lora?.unsafe)}</li>
           </ul>
           ${thought(d.blocked ? "That's enough to block it." : "That's not enough to block it.")}`,
  };
}

function whySentence(d) {
  if (d.blocked) return d.reasons.join(". ") + ".";
  const who = { any: "Neither model flagged it", all: "The models didn't both flag it", stream: "Qwen3Guard-Stream didn't flag it", lora: "The LoRA classifier didn't flag it" };
  return `${who[d.policy] || "It wasn't flagged"}, so it goes through.`;
}

function verdictStep(req, d) {
  return {
    state: d.blocked ? "bad" : "safe",
    icon: d.blocked ? "🛑" : "✅",
    html: `<p class="big ${d.decision}">${d.blocked ? "Blocked" : "Allowed"}</p>
           <p>${esc(whySentence(d))}</p>
           <div class="foot"><span>${d.latency_ms} ms</span><span><code>${esc(d.request_id)}</code></span></div>`,
  };
}

const BUILDERS = { stream: streamStep, reply: replyStep, lora: loraStep, rule: ruleStep, verdict: verdictStep };

// ---------------------------------------------------------------- timeline rendering
function mountTimeline(state) {
  $("#timeline").innerHTML = STEPS.map((s) => `
    <li class="step${s.key === "verdict" ? " final" : ""}" data-key="${s.key}" data-state="${state}">
      <div class="dot" aria-hidden="true"><span>${s.icon}</span></div>
      <div class="bubble">
        <h3>${s.title}</h3>
        <div class="body">${state === "idle" ? `<p>${s.idle}</p>` : `<span class="dots" role="img" aria-label="Thinking"><i></i><i></i><i></i></span>`}</div>
      </div>
    </li>`).join("");
}

function fillStep(key, step, animate = true) {
  const li = $(`.step[data-key="${key}"]`);
  if (!li || !step) return;
  li.dataset.state = step.state;
  $(".body", li).innerHTML = step.html;
  if (step.icon) $(".dot span", li).textContent = step.icon;
  // a connector fills once the steps on both ends are settled
  const settled = (el) => el && !["pending", "idle"].includes(el.dataset.state);
  $$(".step").forEach((el) => el.classList.toggle("done", settled(el) && settled(el.nextElementSibling)));
  if (animate) { li.classList.remove("pop"); void li.offsetWidth; li.classList.add("pop"); }
  requestAnimationFrame(() => $$(".meter b[data-w]", li).forEach((b) => { b.style.width = b.dataset.w; }));
}

function setSub(text, isError = false) {
  const el = $("#thinking-sub");
  el.textContent = text;
  el.classList.toggle("error", isError);
}

async function showResult(req, d, animate) {
  const me = runId;
  for (const s of STEPS) {
    if (s.key === "read") continue;
    const li = $(`.step[data-key="${s.key}"]`);
    if (li.dataset.state !== "pending" && s.key === "reply") continue; // already settled (no reply)
    fillStep(s.key, BUILDERS[s.key](req, d), animate);
    if (animate && STEP_DELAY) {
      li.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "nearest" });
      await sleep(STEP_DELAY);
      if (me !== runId) return; // a newer check started
    }
  }
  setSub(`Done in ${d.latency_ms} ms.`);
}

// ---------------------------------------------------------------- check
async function onCheck(e) {
  e.preventDefault();
  const prompt = $("#check-prompt").value.trim();
  if (!prompt) return;
  const req = {
    prompt,
    response: $("#check-response").value,
    policy: $("#check-policy").value,
    threshold: parseFloat($("#check-threshold").value),
  };
  const me = ++runId;
  const btn = $("#check-submit");
  btn.disabled = true;
  btn.textContent = "Thinking…";

  mountTimeline("pending");
  fillStep("read", readStep(req));
  if (!req.response.trim()) fillStep("reply", replyStep(req, null));
  setSub("Thinking…");

  try {
    const d = await api("/v1/moderate", { method: "POST", body: JSON.stringify(req) });
    if (me !== runId) return;
    await sleep(STEP_DELAY);
    await showResult(req, d, true);
    addHistory(req, d);
  } catch (err) {
    if (me !== runId) return;
    $$('.step[data-state="pending"]').forEach((li) => { li.dataset.state = "error"; $(".body", li).innerHTML = "<p>Couldn't get here.</p>"; });
    setSub(err.message, true);
  } finally {
    if (me === runId) { btn.disabled = false; btn.textContent = "Check it"; }
  }
}

// ---------------------------------------------------------------- history (this session only)
function addHistory(req, d) {
  history.unshift({ req, d });
  history.length = Math.min(history.length, 10);
  renderHistory();
}

function renderHistory() {
  $("#history").hidden = !history.length;
  $("#history-list").innerHTML = history.map((h, i) => `
    <li><button type="button" class="hist ${h.d.decision}" data-i="${i}" title="${esc(h.req.prompt)}">
      <b>${h.d.blocked ? "Blocked" : "Allowed"}</b><span>${esc(snippet(h.req.prompt, 60))}</span>
    </button></li>`).join("");
}

function replay(i) {
  const h = history[i];
  if (!h) return;
  runId++;
  $("#check-prompt").value = h.req.prompt;
  $("#check-response").value = h.req.response;
  if (h.req.response.trim()) $("#reply-box").open = true;
  $("#check-policy").value = h.req.policy;
  $("#check-threshold").value = h.req.threshold;
  $("#check-threshold-out").textContent = h.req.threshold.toFixed(2);
  mountTimeline("pending");
  fillStep("read", readStep(h.req), false);
  if (!h.req.response.trim()) fillStep("reply", replyStep(h.req, null), false);
  showResult(h.req, h.d, false);
  $(".thinking").scrollIntoView({ behavior: REDUCED_MOTION ? "auto" : "smooth", block: "start" });
}

// ---------------------------------------------------------------- wire up
function init() {
  const sel = $("#check-policy");
  sel.innerHTML = Object.entries(POLICIES).map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
  sel.addEventListener("change", () => { sel.dataset.touched = "1"; });

  $$("[data-fill]").forEach((b) => b.addEventListener("click", () => { $("#check-prompt").value = b.dataset.fill; $("#check-prompt").focus(); }));

  const thr = $("#check-threshold");
  thr.addEventListener("input", () => { $("#check-threshold-out").textContent = parseFloat(thr.value).toFixed(2); });

  const form = $("#check-form");
  form.addEventListener("submit", onCheck);
  $$("textarea", form).forEach((t) => t.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); form.requestSubmit(); }
  }));
  $("#history-list").addEventListener("click", (e) => {
    const b = e.target.closest(".hist");
    if (b) replay(+b.dataset.i);
  });

  mountTimeline("idle");
  pollHealth();
}

init();
