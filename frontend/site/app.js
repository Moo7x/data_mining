// MOT Advisor page. Talks to the backend only through its REST API.
const API = (window.MOT_CONFIG && window.MOT_CONFIG.apiUrl) || "http://localhost:8000";
const SCALE_MAX = 70;                       // right end of the dial; very few cars are estimated above it
const BAND_TEXT = { low: "Low risk: under 15 in 100", medium: "Medium risk: 15 to 39 in 100", high: "High risk: 40 in 100 or more" };
const AREA_NAMES = { lamps: "Lamps and electrics", suspension: "Suspension", tyres: "Tyres", brakes: "Brakes",
  visibility: "Windscreen, wipers, washers", body: "Body and structure", emissions: "Emissions and leaks", steering: "Steering" };
const CHECKS = { citations_valid: "Every citation points to a passage that was retrieved",
  numbers_match_model: "Every risk figure matches the model's output",
  no_pass_promise: "No promise that the car will pass or fail",
  answer_verified: "The wording was checked against the cited passages" };
const SUGGESTIONS = [
  { title: "Estimate a 2016 diesel Golf", note: "Risk and what to look at",
    text: "I have a 2016 Volkswagen Golf diesel, first registered in May 2016, with 95,000 miles. How likely is it to fail and what should I look at?" },
  { title: "Checklist and reminder for a Yaris", note: "With a printable PDF",
    text: "Toyota Yaris petrol, first registered June 2016, 61,000 miles, MOT on 10 February 2027. Make me a printable checklist and remind me a week before." },
  { title: "Is the retest free?", note: "A question about the rules",
    text: "Is the retest free if I leave the car at the garage to be repaired?" },
];
const UNAVAILABLE = "The service is not answering. Start it with docker compose up -d, wait half a minute and reload.";

const $ = (selector, root = document) => root.querySelector(selector);
const el = (tag, className, html) => { const node = document.createElement(tag); if (className) node.className = className; if (html !== undefined) node.innerHTML = html; return node; };
const escapeHtml = (text) => String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const in100 = (share) => Math.round(share * 100);
const state = { sessionId: null, busy: false, lastPrompt: null, retentionDays: null };

// ---------------------------------------------------------------- API
// A random id kept in this browser. The API lists saved cases for the browser that created them.
const CLIENT = (() => {
  let id = null;
  try { id = localStorage.getItem("mot-client"); } catch (_) { /* storage can be blocked */ }
  if (!id) {
    id = Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("");
    try { localStorage.setItem("mot-client", id); } catch (_) { /* the id then lasts until the page is closed */ }
  }
  return id;
})();
const HEADERS = { "Content-Type": "application/json", "X-Client-Id": CLIENT };
async function api(path, options = {}) {
  const response = await fetch(API + path, { headers: HEADERS, ...options });
  if (!response.ok) throw new Error(await failureMessage(response));
  return response.status === 204 ? null : response.json();
}
async function failureMessage(response) {
  try {
    const detail = (await response.json()).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail.length) {
      const field = (detail[0].loc || []).slice(1).join(".");
      return `That was not accepted (${field}): ${String(detail[0].msg || "").replace(/^Value error, /, "")}`;
    }
  } catch (_) { /* not JSON */ }
  return `The request could not be completed (HTTP ${response.status}).`;
}

// ---------------------------------------------------------------- stage: dial, car, areas
const polar = (value) => { const angle = Math.PI * (1 - Math.min(value, SCALE_MAX) / SCALE_MAX); return [120 + 96 * Math.cos(angle), 120 - 96 * Math.sin(angle)]; };
const arc = (from, to) => { const [x1, y1] = polar(from), [x2, y2] = polar(to); return `M${x1.toFixed(1)} ${y1.toFixed(1)}A96 96 0 0 1 ${x2.toFixed(1)} ${y2.toFixed(1)}`; };
$("#arc-low").setAttribute("d", arc(0, 15));
$("#arc-medium").setAttribute("d", arc(15, 40));
$("#arc-high").setAttribute("d", arc(40, SCALE_MAX));

function countUp(node, target, duration = 900) {
  const start = performance.now();
  const frame = (now) => { const t = Math.min(1, (now - start) / duration); node.textContent = Math.round(target * (1 - Math.pow(1 - t, 3))); if (t < 1) requestAnimationFrame(frame); };
  requestAnimationFrame(frame);
}
const level = (area) => (area.probability >= area.typical * 1.2 ? "above" : area.probability <= area.typical * 0.8 ? "below" : "about");

function showEstimate(prediction, vehicle) {
  const stage = $("#stage"), count = in100(prediction.fail_probability), typical = in100(prediction.average_fail_rate);
  stage.classList.add("has-result"); stage.scrollTop = 0;
  $("#stage-eyebrow").textContent = "Estimate";
  $("#stage-title").textContent = vehicle ? `${titleCase(vehicle.make)} ${titleCase(vehicle.model)}` : "Your car";
  $("#stage-sub").textContent = vehicle ? carLine(vehicle) : "";
  $("#edit-car").hidden = false;
  $("#car-form").hidden = true;

  $("#dial-wrap").hidden = false; $("#dial-meta").hidden = false;
  const value = $("#arc-value"), length = Math.PI * 96;
  value.setAttribute("d", arc(0, SCALE_MAX));
  value.style.strokeDasharray = length;
  value.style.strokeDashoffset = length;
  value.style.stroke = { low: "var(--below)", medium: "var(--about)", high: "var(--above)" }[prediction.risk_band];
  requestAnimationFrame(() => { value.style.strokeDashoffset = length * (1 - Math.min(count, SCALE_MAX) / SCALE_MAX); });
  countUp($("#dial-number"), count);
  const [tx, ty] = polar(typical), angle = Math.PI * (1 - typical / SCALE_MAX);
  const tick = $("#typical-tick");
  tick.querySelector("line").setAttribute("x1", tx - 9 * Math.cos(angle)); tick.querySelector("line").setAttribute("y1", ty + 9 * Math.sin(angle));
  tick.querySelector("line").setAttribute("x2", tx + 9 * Math.cos(angle)); tick.querySelector("line").setAttribute("y2", ty - 9 * Math.sin(angle));
  const label = tick.querySelector("text");
  label.setAttribute("x", tx + 24 * Math.cos(angle)); label.setAttribute("y", ty - 20 * Math.sin(angle)); label.textContent = "typical";
  const band = $("#band-chip"); band.className = `band ${prediction.risk_band}`; band.textContent = BAND_TEXT[prediction.risk_band];
  $("#typical-text").textContent = `A typical car: ${typical} in 100`;

  const areas = [...prediction.problem_areas].sort((a, b) => b.probability - a.probability);
  const top = Math.max(...areas.map((a) => Math.max(a.probability, a.typical))) * 1.15;
  const list = $("#areas"); list.innerHTML = ""; list.hidden = false;
  document.querySelectorAll(".zone").forEach((zone) => zone.classList.remove("lv-above", "lv-about", "lv-below", "pulse"));
  areas.forEach((area, index) => {
    const lv = level(area), zone = $(`.zone[data-area="${area.area}"]`);
    if (index < 3 && zone) { zone.classList.add(`lv-${lv}`, "pulse"); }
    const row = el("li", `lv-${lv}${index < 3 ? " top" : ""}`,
      `<span class="name">${escapeHtml(AREA_NAMES[area.area] || area.label)}</span>` +
      `<span class="track"><i class="fill"></i><i class="tick" style="left:${(area.typical / top * 100).toFixed(1)}%"></i></span>` +
      `<span class="val">${in100(area.probability)} <small>/ ${in100(area.typical)}</small></span>`);
    row.style.animationDelay = `${index * 45}ms`;
    row.title = `${in100(area.probability)} in 100 for this car, ${in100(area.typical)} in 100 for a typical car`;
    row.addEventListener("mouseenter", () => focusArea(area.area, true));
    row.addEventListener("mouseleave", () => focusArea(area.area, false));
    list.append(row);
    requestAnimationFrame(() => { row.querySelector(".fill").style.width = `${(area.probability / top * 100).toFixed(1)}%`; });
  });
  $("#car-legend").hidden = false;
  const factors = $("#factors");
  const parts = (prediction.factors || []).map((f) => `${escapeHtml(f.description)} (${escapeHtml(f.effect)} it)`);
  const notes = (prediction.notes || []).map(escapeHtml);
  factors.hidden = !parts.length && !notes.length;
  factors.innerHTML = (parts.length ? `<b>What moved the estimate most:</b> ${parts.join("; ")}.` : "") + (notes.length ? ` ${notes.join(" ")}` : "");
}
function focusArea(area, on) {
  const zone = $(`.zone[data-area="${area}"]`); if (zone) zone.classList.toggle("focus", on);
}
document.querySelectorAll(".zone").forEach((zone) => {
  const name = AREA_NAMES[zone.dataset.area];
  const title = document.createElementNS("http://www.w3.org/2000/svg", "title"); title.textContent = name; zone.prepend(title);
  zone.addEventListener("mouseenter", () => document.querySelectorAll("#areas li").forEach((row) => row.classList.toggle("focus", row.querySelector(".name").textContent === name)));
  zone.addEventListener("mouseleave", () => document.querySelectorAll("#areas li").forEach((row) => row.classList.remove("focus")));
});
function resetStage() {
  $("#stage").classList.remove("has-result"); $("#stage").scrollTop = 0;
  $("#stage-eyebrow").textContent = "Your car"; $("#stage-title").textContent = "Tell me what you drive";
  $("#stage-sub").textContent = "The estimate uses past MOT results of cars like yours.";
  ["#dial-wrap", "#dial-meta", "#areas", "#factors", "#car-legend", "#edit-car"].forEach((s) => { $(s).hidden = true; });
  document.querySelectorAll(".zone").forEach((zone) => zone.classList.remove("lv-above", "lv-about", "lv-below", "pulse"));
  $("#car-form").hidden = false;
}
$("#edit-car").addEventListener("click", resetStage);
const titleCase = (text) => String(text || "").toLowerCase().replace(/(^|[\s-])\S/g, (c) => c.toUpperCase());
const carLine = (v) => [String(v.fuel || "").toLowerCase(), v.first_use_date ? `first registered ${String(v.first_use_date).slice(0, 4)}` : "", v.mileage ? `${Number(v.mileage).toLocaleString("en-GB")} miles` : ""].filter(Boolean).join(" · ");

// ---------------------------------------------------------------- the car form
document.querySelectorAll(".segmented").forEach((group) => group.addEventListener("click", (event) => {
  if (event.target.tagName !== "BUTTON") return;
  group.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b === event.target));
}));
const segmentValue = (name) => $(`.segmented[data-name="${name}"] .on`).textContent;
$("#car-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.target, data = Object.fromEntries(new FormData(form)), error = $("#form-error");
  error.hidden = true;
  if (!form.checkValidity()) { error.textContent = "Fill in the make, the model, the date of first registration and the mileage. Engine size is 500 to 8,000 cc and the garage postcode is its first one or two letters."; error.hidden = false; form.querySelector(".more").open = true; return; }
  const engine = data.engine_cc ? Number(data.engine_cc) : null, area = (data.postcode_area || "").trim().toUpperCase(), advisories = data.advisories === "" ? null : Number(data.advisories);
  const fuel = segmentValue("fuel"), previous = segmentValue("previous");
  if (event.submitter && event.submitter.dataset.mode === "estimate") {
    const body = { vehicle: { make: data.make.trim(), model: data.model.trim(), fuel, first_use_date: data.first_use_date, mileage: Number(data.mileage) } };
    if (data.test_date) body.vehicle.test_date = data.test_date;
    if (engine && fuel !== "Electric") body.vehicle.engine_cc = engine;
    if (area) body.vehicle.postcode_area = area;
    if (previous !== "Not known") body.previous_test = { result: previous === "Passed" ? "pass" : "fail", ...(advisories !== null ? { advisories } : {}) };
    event.submitter.disabled = true;
    try { showEstimate(await api("/predict", { method: "POST", body: JSON.stringify(body) }), body.vehicle); }
    catch (problem) { error.textContent = problem.message === "Failed to fetch" ? UNAVAILABLE : problem.message; error.hidden = false; }
    finally { event.submitter.disabled = false; }
    return;
  }
  const registered = new Date(data.first_use_date).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
  const parts = [`My car is a ${data.make.trim()} ${data.model.trim()}, ${fuel.toLowerCase()}, first registered on ${registered}, with ${Number(data.mileage).toLocaleString("en-GB")} miles.`];
  if (data.test_date) parts.push(`The MOT is on ${new Date(data.test_date).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" })}.`);
  if (engine && fuel !== "Electric") parts.push(`The engine size is ${engine} cc.`);
  if (area) parts.push(`The test centre's postcode starts with ${area}.`);
  if (previous !== "Not known") parts.push(`At its last MOT it ${previous.toLowerCase()} at the first attempt${advisories !== null ? `, with ${advisories} advisory note${advisories === 1 ? "" : "s"}` : ""}.`);
  parts.push("How likely is it to fail and what should I check? Please make a checklist PDF.");
  send(parts.join(" "));
});

// ---------------------------------------------------------------- conversation
const thread = $("#thread");
const scrollDown = () => { thread.scrollTo({ top: thread.scrollHeight, behavior: "smooth" }); };

// A pointer that shows when part of the conversation, usually the checklist, is below the visible area.
const jump = $("#jump");
const checklistBelow = () => {
  const list = [...thread.querySelectorAll(".checklist")].pop();
  return list && list.getBoundingClientRect().top > thread.getBoundingClientRect().bottom - 60 ? list : null;
};
function updateJump() {
  jump.hidden = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 80;
  jump.firstElementChild.textContent = checklistBelow() ? "Checklist below" : "More below";
}
thread.addEventListener("scroll", updateJump, { passive: true });
new MutationObserver(updateJump).observe(thread, { childList: true, subtree: true });
window.addEventListener("resize", updateJump);
jump.addEventListener("click", () => { const list = checklistBelow(); if (list) list.scrollIntoView({ behavior: "smooth", block: "start" }); else scrollDown(); });

SUGGESTIONS.forEach((item) => {
  const button = el("button", "suggestion", `<b>${escapeHtml(item.title)}</b><span>${escapeHtml(item.note)}</span>`);
  button.type = "button"; button.addEventListener("click", () => send(item.text));
  $("#suggestions").append(button);
});

function markdown(text, sources) {
  const byId = Object.fromEntries((sources || []).map((s) => [String(s.id || s.number), s]));
  const inline = (line) => escapeHtml(line)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(S?\d+)\]/g, (_, id) => {
      const source = byId[id];
      return source ? `<a class="cite" href="${escapeHtml(source.url)}" target="_blank" rel="noopener" title="${escapeHtml(source.section)}">${id}</a>` : `<span class="cite">${id}</span>`;
    });
  const html = []; let list = null;
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    const bullet = line.match(/^[-*•]\s+(.*)$/);
    if (bullet) { if (!list) { list = []; } list.push(`<li>${inline(bullet[1])}</li>`); continue; }
    if (list) { html.push(`<ul>${list.join("")}</ul>`); list = null; }
    if (line) html.push(`<p>${inline(line)}</p>`);
  }
  if (list) html.push(`<ul>${list.join("")}</ul>`);
  return html.join("");
}

async function send(text) {
  if (state.busy || !text.trim()) return;
  state.busy = true; state.lastPrompt = text;
  $("#welcome")?.remove();
  thread.append(el("div", "msg user", escapeHtml(text)));
  const bot = el("div", "msg bot");
  const working = el("div", "card", `<div class="typing" aria-label="Working"><i></i><i></i><i></i></div><ul class="steps"></ul>`);
  bot.append(working); thread.append(bot); scrollDown();
  const steps = working.querySelector(".steps"), labels = [], started = performance.now();
  let reply = null, failure = null;
  try {
    const response = await fetch(API + "/agent/stream", { method: "POST", headers: HEADERS,
      body: JSON.stringify({ message: text, session_id: state.sessionId }) });
    if (!response.ok) throw new Error(await failureMessage(response));
    const reader = response.body.getReader(), decoder = new TextDecoder(); let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n"); buffer = lines.pop();
      for (const line of lines.filter(Boolean)) {
        const event = JSON.parse(line);
        if (event.type === "step") {
          working.querySelector(".typing")?.remove();
          steps.querySelector(".live")?.classList.replace("live", "done");
          steps.append(el("li", "live", escapeHtml(event.label))); labels.push(event.label); scrollDown();
        } else if (event.type === "result") { reply = event.data; } else { failure = event.detail; }
      }
    }
    if (!reply && !failure) failure = "The answer did not arrive. Send the message again.";
  } catch (problem) { failure = problem.message === "Failed to fetch" ? UNAVAILABLE : problem.message; }
  const seconds = Math.round((performance.now() - started) / 1000);
  bot.innerHTML = "";
  if (failure) { renderFailure(bot, failure); } else { state.sessionId = reply.session_id; await renderReply(bot, reply, labels, seconds); }
  state.busy = false; refreshCases();
  // show the reply from its beginning, with the question still in view above it
  bot.previousElementSibling?.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderFailure(bot, message) {
  const card = el("div", "card error-card", `<p>${escapeHtml(message)}</p>`);
  const retry = el("button", "btn line", "Try again"); retry.type = "button";
  retry.addEventListener("click", () => { bot.previousElementSibling?.remove(); bot.remove(); send(state.lastPrompt); });
  card.append(retry); bot.append(card);
}

async function renderReply(bot, reply, labels, seconds) {
  const checks = reply.checks || {};
  if (labels.length || reply.blocked) {
    const card = el("div", "card");
    const summary = el("button", "steps-summary", `<span class="tick">&#10003;</span>${reply.blocked ? "Stopped by the input checks" : `Worked for ${seconds} seconds, ${labels.length} step${labels.length === 1 ? "" : "s"}`}`);
    summary.type = "button"; summary.setAttribute("aria-expanded", "false");
    const detail = el("div", "steps-detail"); detail.hidden = true;
    detail.append(el("ul", "steps", labels.map((label) => `<li class="done">${escapeHtml(label)}</li>`).join("")));
    const lines = Object.entries(CHECKS).filter(([key]) => key in checks).map(([key, label]) => `<li class="${checks[key] ? "" : "warn"}">${label}</li>`);
    if (checks.fallback_used) lines.push('<li class="warn">The wording failed a check, so a standard summary is shown</li>');
    if (reply.blocked) lines.push('<li class="warn">The message was stopped before it reached the language model</li>');
    if (lines.length) detail.append(el("ul", "checks", lines.join("")));
    summary.addEventListener("click", () => { detail.hidden = !detail.hidden; summary.setAttribute("aria-expanded", String(!detail.hidden)); });
    card.append(summary, detail); bot.append(card);
  }
  const answer = el("div", "card answer", markdown(reply.answer, reply.sources));
  bot.append(answer);
  if (reply.prediction) showEstimate(reply.prediction, reply.vehicle);

  const saved = (reply.actions || []).find((a) => a.type === "case_saved");
  if (saved) {
    try { bot.append(checklistCard(await api(`/cases/${saved.case_id}`))); } catch (_) { /* the checklist stays available under Saved cases */ }
  }
  const files = (reply.actions || []).filter((a) => a.url), row = el("div", "actions");
  files.forEach((action) => row.append(fileButton(action)));
  if ((reply.sources || []).length) {
    const button = el("button", "btn line", `Sources (${reply.sources.length})`); button.type = "button";
    button.addEventListener("click", () => openSources(reply.sources)); row.append(button);
  }
  if (saved) row.append(el("span", "saved", `Saved as case ${escapeHtml(saved.case_id)}`));
  if (row.children.length) bot.append(row);
}

function fileButton(action) {
  const pdf = action.type === "checklist_pdf";
  let label = pdf ? "Download checklist" : "Add reminder to calendar";
  if (!pdf && action.remind_on) label = `Add reminder for ${new Date(action.remind_on).toLocaleDateString("en-GB", { day: "numeric", month: "long" })}`;
  const icon = pdf ? '<svg viewBox="0 0 24 24"><path d="M12 4v11M7 11l5 5 5-5M5 20h14"/></svg>' : '<svg viewBox="0 0 24 24"><rect x="4" y="6" width="16" height="14" rx="3"/><path d="M8 3v5M16 3v5M4 11h16"/></svg>';
  const link = el("a", `btn ${pdf ? "solid" : "line"}`, `${icon}${label}`);
  link.href = API + action.url; link.setAttribute("download", "");
  link.addEventListener("click", () => toast(pdf ? "Checklist downloading" : "Calendar file downloading"));
  return link;
}

function checklistCard(detail) {
  const key = `mot-checks-${detail.case_id}`, ticked = new Set(JSON.parse(localStorage.getItem(key) || "[]"));
  const sources = Object.fromEntries((detail.sources || []).map((s) => [s.id, s]));
  const card = el("div", "card checklist", `<div class="checklist-head"><h3>Your checklist</h3><span class="progress-text"></span></div><div class="progress"><i></i></div>`);
  const update = () => {
    card.querySelector(".progress-text").textContent = `${ticked.size} of ${detail.checklist.length} checked`;
    card.querySelector(".progress i").style.width = `${detail.checklist.length ? ticked.size / detail.checklist.length * 100 : 0}%`;
    localStorage.setItem(key, JSON.stringify([...ticked]));
  };
  detail.checklist.forEach((item, index) => {
    const source = sources[item.source];
    const cite = item.source ? (source ? ` <a class="cite" href="${escapeHtml(source.url)}" target="_blank" rel="noopener" title="${escapeHtml(source.section)}">${escapeHtml(item.source)}</a>` : ` <span class="cite">${escapeHtml(item.source)}</span>`) : "";
    const row = el("label", "check", `<input type="checkbox"${ticked.has(index) ? " checked" : ""}><span>${escapeHtml(item.text)}${cite}</span>`);
    row.querySelector("input").addEventListener("change", (event) => { event.target.checked ? ticked.add(index) : ticked.delete(index); update(); });
    card.append(row);
  });
  update();
  return card;
}

// ---------------------------------------------------------------- composer
const promptBox = $("#prompt");
promptBox.addEventListener("input", () => { promptBox.style.height = "auto"; promptBox.style.height = `${Math.min(promptBox.scrollHeight, 140)}px`; });
promptBox.addEventListener("keydown", (event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); $("#composer").requestSubmit(); } });
$("#composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = promptBox.value; if (!text.trim() || state.busy) return;
  promptBox.value = ""; promptBox.style.height = "auto"; send(text);
});

// ---------------------------------------------------------------- drawers, modal, toasts
const scrim = $("#scrim");
function open(panel) { closeAll(); panel.hidden = false; scrim.hidden = false; panel.querySelector("[data-close]")?.focus(); }
function closeAll() { document.querySelectorAll(".drawer, .modal").forEach((panel) => { panel.hidden = true; }); scrim.hidden = true; }
scrim.addEventListener("click", closeAll);
document.addEventListener("keydown", (event) => { if (event.key === "Escape") closeAll(); });
document.querySelectorAll("[data-close]").forEach((button) => button.addEventListener("click", closeAll));
function toast(message) { const node = el("div", "toast", escapeHtml(message)); $("#toasts").append(node); setTimeout(() => node.remove(), 2600); }

function openSources(sources) {
  $("#sources-list").innerHTML = sources.map((s) => `<a class="source" href="${escapeHtml(s.url)}" target="_blank" rel="noopener"><span class="cite">${escapeHtml(s.id || s.number)}</span><b>${escapeHtml(s.section)}</b><small>${escapeHtml(s.title)}</small></a>`).join("");
  open($("#sources-drawer"));
}

async function refreshCases() {
  try {
    const cases = await api("/cases?limit=30"), badge = $("#cases-count");
    badge.hidden = !cases.length; badge.textContent = cases.length;
    const list = $("#cases-list"); list.innerHTML = "";
    if (!cases.length) { list.append(el("p", "empty", "Nothing saved yet. Ask about a car and its checklist appears here.")); return; }
    cases.forEach((item) => {
      const when = new Date(item.created_at).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
      const button = el("button", "case", `<b>${escapeHtml(titleCase(item.vehicle.make))} ${escapeHtml(titleCase(item.vehicle.model))}</b>` +
        `<span class="num">${in100(item.prediction.fail_probability)}<small>in 100</small></span><small>${when} · ${escapeHtml(item.prediction.risk_band)} risk${item.report ? " · PDF" : ""}</small>`);
      button.type = "button"; button.addEventListener("click", () => openCase(item.case_id));
      // deleting takes two clicks: the first asks, the second deletes
      const remove = el("button", "case-delete", "Delete"); remove.type = "button";
      remove.addEventListener("click", async () => {
        if (!remove.classList.contains("sure")) { remove.classList.add("sure"); remove.textContent = "Delete for good?"; setTimeout(() => { remove.classList.remove("sure"); remove.textContent = "Delete"; }, 4000); return; }
        try { await api(`/cases/${item.case_id}`, { method: "DELETE" }); toast("Case deleted"); refreshCases(); } catch (problem) { toast(problem.message); }
      });
      const row = el("div", "case-row"); row.append(button, remove);
      list.append(row);
    });
  } catch (_) { /* the status pill already shows the service is down */ }
}
async function openCase(caseId) {
  try {
    const detail = await api(`/cases/${caseId}`);
    closeAll(); $("#welcome")?.remove();
    showEstimate(detail.prediction, detail.vehicle);
    const bot = el("div", "msg bot");
    bot.append(el("div", "card answer", `<p><strong>Case ${escapeHtml(caseId)}</strong>, saved ${new Date(detail.created_at).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" })}.</p>`));
    bot.append(checklistCard(detail));
    const row = el("div", "actions");
    if (detail.report) row.append(fileButton({ type: "checklist_pdf", url: detail.report }));
    if (detail.reminder) row.append(fileButton({ type: "calendar_reminder", url: detail.reminder.url, remind_on: detail.reminder.remind_on }));
    if ((detail.sources || []).length) { const b = el("button", "btn line", `Sources (${detail.sources.length})`); b.type = "button"; b.addEventListener("click", () => openSources(detail.sources)); row.append(b); }
    if (row.children.length) bot.append(row);
    thread.append(bot); bot.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (problem) { toast(problem.message); }
}
$("#open-cases").addEventListener("click", () => { refreshCases(); open($("#cases-drawer")); });

// A new conversation forgets the car and the messages; saved cases stay.
const welcome = $("#welcome");
$("#new-chat").addEventListener("click", () => {
  if (state.busy) { toast("Wait for the current answer to finish."); return; }
  state.sessionId = null; state.lastPrompt = null;
  thread.innerHTML = ""; thread.append(welcome); thread.scrollTop = 0;
  resetStage(); $("#prompt").value = ""; $("#prompt").focus();
});

$("#open-about").addEventListener("click", async () => {
  const body = $("#about-body");
  let stats = "";
  try {
    const info = await api("/model-info"), m = info.test_metrics;
    stats = `<p>The estimate comes from a model trained on ${info.training_rows.toLocaleString("en-GB")} MOT tests from April 2025 and checked on ${info.test_rows.toLocaleString("en-GB")} tests from October 2025.</p>` +
      `<div class="stats"><div class="stat"><b>${m.roc_auc.toFixed(2)}</b><span>ROC AUC on the later tests (0.5 is guessing, 1 is perfect)</span></div>` +
      `<div class="stat"><b>10 in 100</b><span>cars in the low band failed</span></div><div class="stat"><b>49 in 100</b><span>cars in the high band failed</span></div></div>`;
  } catch (_) { stats = `<p>${UNAVAILABLE}</p>`; }
  body.innerHTML = stats +
    `<p>The model knows the kind of car, its age and mileage, and the last MOT if you give it. It does not know the condition of your car today, so read the figure as how cars like yours have done.</p>` +
    `<h3>The rules</h3><p>What the tester checks is quoted from the MOT inspection manual, the Getting an MOT guide and Car parts checked at an MOT, as published on GOV.UK. Each statement names its section, and the wording is checked against that section before it is shown. When the documents do not cover a question, the advisor says so.</p>` +
    `<h3>Your information</h3><p>Messages and saved cases are stored so that checklists can be opened again. Registration numbers in the current format, email addresses and mobile phone numbers are removed before a message is stored or sent to the language model. Other personal details, such as a name or an address, are not recognised, so leave them out. Saved cases are listed only in the browser that created them, and each can be deleted in the Saved cases panel.${state.retentionDays ? ` Messages and conversation history are deleted after ${state.retentionDays} days.` : ""}</p>` +
    `<h3>Data</h3><p>DVSA anonymised MOT test data and GOV.UK documents, Open Government Licence v3.0. A student project, not an official DVSA service.</p>`;
  open($("#about-modal"));
});

// ---------------------------------------------------------------- start
(async () => {
  const status = $("#status");
  try {
    const health = await api("/health");
    status.className = "status up"; status.querySelector("span").textContent = "Online";
    status.title = `${health.knowledge_base_chunks} manual sections indexed, database ${health.database}`;
    state.retentionDays = health.retention_days || null;
  } catch (_) { status.className = "status down"; status.querySelector("span").textContent = "Offline"; status.title = UNAVAILABLE; }
  refreshCases();
  // makes and models the model knows, offered as suggestions so that names are spelled as in the data
  try {
    const names = await api("/vehicle-names"), form = $("#car-form");
    const fill = (list, values) => { list.innerHTML = values.slice(0, 400).map((value) => `<option value="${escapeHtml(value)}">`).join(""); };
    fill($("#makes"), Object.keys(names));
    const models = () => fill($("#models"), names[form.elements.make.value.trim().toUpperCase()] || []);
    form.elements.make.addEventListener("input", models); models();
  } catch (_) { /* the form works without suggestions */ }
})();
