// Prompt gateway frontend. Talks to the FastAPI backend in src/backend.
// Served by the backend at "/", or open index.html directly and pass ?api=http://host:8000
"use strict";

const params = new URLSearchParams(location.search);
const API = (params.get("api") || (location.protocol === "file:" ? "http://localhost:8000" : "")).replace(/\/$/, "");

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const START_HINT = "Start it from the repo root with: uvicorn src.backend.main:app --port 8000";
const REDUCED_MOTION = matchMedia("(prefers-reduced-motion: reduce)").matches;
const snippet = (s, n = 120) => { s = s.replace(/\s+/g, " ").trim(); return s.length > n ? s.slice(0, n - 1) + "…" : s; };
const visibleReasons = (d) => d.reasons
  .map((reason) => reason
    .replace(/^LoRA classifier P\(unsafe\)/i, "Safety risk score")
    .replace(/^Qwen3Guard-Stream/i, "Safety check"))
  .join(". ");

function showDecision(state, label, detail) {
  const panel = $("#check-result");
  const labelElement = $("#decision-label");
  const detailElement = $("#decision-detail");
  if (!panel || !labelElement || !detailElement) {
    const fallback = $("#check-status");
    if (fallback) fallback.textContent = `${label}. ${detail}`.trim();
    return;
  }
  panel.dataset.state = state;
  panel.hidden = false;
  labelElement.textContent = label;
  detailElement.textContent = detail;
}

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
    if (res.status === 405 && path === "/v1/respond") {
      throw new Error("This gateway process does not have the cache endpoint yet. Restart it from the updated project folder, then reload this page.");
    }
    const d = body.detail;
    throw new Error(typeof d === "string" ? d : Array.isArray(d) ? d.map((x) => x.msg).join("; ") : `Request failed (${res.status})`);
  }
  return body;
}

// ---------------------------------------------------------------- history (this session only)
async function onCheck(e) {
  e.preventDefault();
  const promptField = $("#check-prompt");
  const thresholdField = $("#check-threshold");
  if (!promptField || !thresholdField) return;
  const prompt = promptField.value.trim();
  if (!prompt) return;
  const req = {
    prompt,
    policy: "lora",
    threshold: parseFloat(thresholdField.value),
  };
  const me = ++runId;
  const btn = $("#check-submit");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Checking…";
  }
  showDecision("checking", "Checking safety…", "If the semantic cache is slow, this check will continue without it.");
  try {
    const result = await api("/v1/respond", { method: "POST", body: JSON.stringify(req) });
    if (me !== runId) return;
    const d = result.decision;
    const reasons = visibleReasons(d);
    const label = d.blocked ? "⛔ BLOCKED" : "✓ UNBLOCKED";
    if (result.cache_hit) {
      showDecision(d.blocked ? "blocked" : "allowed", label,
        `Reused a cached safety decision (similarity ${result.similarity.toFixed(3)}). ${reasons}`.trim());
    } else {
      showDecision(d.blocked ? "blocked" : "allowed", label,
        `${result.cache_message || (result.cache_stored ? "This moderation result was cached for future similar prompts." : "This result could not be cached.")} ${reasons}`.trim());
    }
    addHistory(req, d);
  } catch (err) {
    if (me !== runId) return;
    showDecision("error", "CHECK FAILED", err.message);
  } finally {
    if (me === runId && btn) { btn.disabled = false; btn.textContent = "Check it"; }
  }
}

function addHistory(req, d) {
  history.unshift({ req, d });
  renderHistory();
}

function renderHistory() {
  const historySection = $("#history");
  const historyCount = $("#history-count");
  const historyList = $("#history-list");
  if (!historySection || !historyList) return;
  historySection.hidden = !history.length;
  const unblocked = history.filter((h) => !h.d.blocked).length;
  const blocked = history.length - unblocked;
  if (historyCount) historyCount.textContent = `${history.length} checks · ${unblocked} unblocked · ${blocked} blocked`;
  historyList.innerHTML = history.map((h, i) => `
    <li><button type="button" class="hist ${h.d.decision}" data-i="${i}" title="${esc(h.req.prompt)}">
      <b>${h.d.blocked ? "⛔ BLOCKED" : "✓ UNBLOCKED"}</b><span>${esc(snippet(h.req.prompt, 60))}</span>
    </button></li>`).join("");
}

function replay(i) {
  const h = history[i];
  if (!h) return;
  const promptField = $("#check-prompt");
  const thresholdField = $("#check-threshold");
  if (!promptField || !thresholdField) return;
  runId++;
  promptField.value = h.req.prompt;
  thresholdField.value = h.req.threshold;
  const thresholdOutput = $("#check-threshold-out");
  if (thresholdOutput) thresholdOutput.textContent = h.req.threshold.toFixed(2);
  showDecision(h.d.blocked ? "blocked" : "allowed", h.d.blocked ? "⛔ BLOCKED" : "✓ UNBLOCKED",
    visibleReasons(h.d) || "No risk flags.");
  $("#check-result")?.scrollIntoView({ behavior: REDUCED_MOTION ? "auto" : "smooth", block: "nearest" });
}

// ---------------------------------------------------------------- wire up
function init() {
  $$("[data-fill]").forEach((b) => b.addEventListener("click", () => { $("#check-prompt").value = b.dataset.fill; $("#check-prompt").focus(); }));

  const thr = $("#check-threshold");
  if (thr) thr.addEventListener("input", () => {
    const output = $("#check-threshold-out");
    if (output) output.textContent = parseFloat(thr.value).toFixed(2);
  });

  const form = $("#check-form");
  if (form) form.addEventListener("submit", onCheck);
  $$("textarea", form || document).forEach((t) => t.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && form) { e.preventDefault(); form.requestSubmit(); }
  }));
  $("#history-list")?.addEventListener("click", (e) => {
    const b = e.target.closest(".hist");
    if (b) replay(+b.dataset.i);
  });
}

init();
