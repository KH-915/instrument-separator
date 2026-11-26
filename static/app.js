"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const store = {
  get(k, d) { try { return localStorage.getItem(k) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
};
const KINDS = ["original", "instrumental", "vocals"];
const HINTS = { direct: "direct = sum of non-vocal stems", residual: "residual = mix − estimated vocals (keeps more of the original)" };

/* ---------- theme ---------- */
function applyTheme(t) {
  if (t) document.documentElement.dataset.theme = t; else delete document.documentElement.dataset.theme;
  const dark = t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  $("#t-light").setAttribute("aria-pressed", String(!dark));
  $("#t-dark").setAttribute("aria-pressed", String(dark));
  redraw();
}
$("#t-light").onclick = () => { store.set("theme", "light"); applyTheme("light"); };
$("#t-dark").onclick = () => { store.set("theme", "dark"); applyTheme("dark"); };

/* ---------- views / options ---------- */
function show(view) {
  $$("nav button").forEach(b => b.toggleAttribute("aria-current", b.dataset.view === view) || b.removeAttribute("aria-current"));
  $$("nav button").forEach(b => b.dataset.view === view ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current"));
  ["separate", "tuner", "history", "settings"].forEach(v => $("#v-" + v).hidden = v !== view);
  if (view === "history") loadHistory();
  document.dispatchEvent(new CustomEvent("viewchange", { detail: view }));
}
$$("nav button").forEach(b => b.onclick = () => show(b.dataset.view));
const method = $("#method"), model = $("#model");
method.value = store.get("method", "direct"); model.value = store.get("model", "htdemucs");
const refreshOpts = () => {
  $("#method-hint").textContent = HINTS[method.value];
  $("#model-note").textContent = `Pretrained model: ${model.value}`;
};
method.onchange = () => { store.set("method", method.value); refreshOpts(); };
model.onchange = () => { store.set("model", model.value); refreshOpts(); };
refreshOpts();

/* ---------- player: three <audio> elements kept in sync ---------- */
const audio = {}, peaks = {};
let duration = 0, jobId = null;
KINDS.forEach(k => { audio[k] = new Audio(); audio[k].preload = "auto"; });
const rows = Object.fromEntries(KINDS.map(k => [k, $(`.track[data-k="${k}"]`)]));

function applyVolume(k) {
  const r = rows[k], mute = $(".mute", r);
  audio[k].volume = +$("input[type=range]", r).value;
  audio[k].muted = mute.getAttribute("aria-pressed") === "true";
  mute.textContent = audio[k].muted ? "Muted" : "Mute";
}
KINDS.forEach(k => {
  $("input[type=range]", rows[k]).oninput = () => applyVolume(k);
  $(".mute", rows[k]).onclick = e => { e.currentTarget.setAttribute("aria-pressed", String(e.currentTarget.getAttribute("aria-pressed") !== "true")); applyVolume(k); };
  applyVolume(k);
});
const master = () => audio.instrumental;
function setPlaying(on) {
  KINDS.forEach(k => on ? audio[k].play().catch(() => {}) : audio[k].pause());
  $("#play").setAttribute("aria-label", on ? "Pause" : "Play");
  $("#play").innerHTML = on ? '<svg><path d="M6 4h4v16H6zM14 4h4v16h-4z"/></svg>' : '<svg><path d="M6 4l14 8-14 8z"/></svg>';
}
function seek(t) { KINDS.forEach(k => { audio[k].currentTime = t; }); movePlayhead(); }
$("#play").onclick = () => setPlaying(master().paused);
master().onended = () => setPlaying(false);
master().ontimeupdate = movePlayhead;  // fallback when rAF is throttled (background tab)
addEventListener("keydown", e => {
  if (e.code === "Space" && !$("#play").disabled && !/INPUT|SELECT|BUTTON|A|TEXTAREA/.test(document.activeElement.tagName)) { e.preventDefault(); $("#play").click(); }
});
$$(".lane").forEach(l => l.onclick = e => {
  if (!duration) return;
  const c = $(".clip", l).getBoundingClientRect();
  seek(Math.min(1, Math.max(0, (e.clientX - c.left) / c.width)) * duration);
});
function movePlayhead() {
  if (!duration) return;
  const c = $(".clip", rows.instrumental.querySelector(".lane")).getBoundingClientRect(), t = $("#tracks").getBoundingClientRect();
  $("#playhead").style.left = (c.left - t.left + (master().currentTime / duration) * c.width - 1) + "px";
}
(function tick() {
  if (!master().paused) {
    movePlayhead();
    KINDS.forEach(k => { if (k !== "instrumental" && Math.abs(audio[k].currentTime - master().currentTime) > 0.15) audio[k].currentTime = master().currentTime; });
  }
  requestAnimationFrame(tick);
})();
addEventListener("resize", () => { redraw(); movePlayhead(); });

/* ---------- waveform / ruler drawing (from server-side peaks; no audio decoding in the browser) ---------- */
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function drawWave(k) {
  const cv = $("canvas", rows[k]), p = peaks[k]; if (!p) return;
  const w = cv.width = cv.clientWidth * devicePixelRatio, h = cv.height = cv.clientHeight * devicePixelRatio;
  const g = cv.getContext("2d"); g.clearRect(0, 0, w, h);
  g.fillStyle = css(k === "original" ? "--orig" : k === "instrumental" ? "--inst" : "--voc");
  const bw = Math.max(2, 3 * devicePixelRatio), gap = bw, n = Math.floor(w / (bw + gap));
  for (let i = 0; i < n; i++) {
    const a = Math.floor(i * p.peaks.length / n), b = Math.max(a + 1, Math.floor((i + 1) * p.peaks.length / n));
    const v = Math.max(...p.peaks.slice(a, b)), bh = Math.max(2 * devicePixelRatio, v * h * 0.9);
    g.globalAlpha = v < 0.02 ? 0.5 : 1;
    g.fillRect(i * (bw + gap), (h - bh) / 2, bw, bh);
  }
}
function drawRuler() {
  const t = $("#ticks"), lane = $(".clip", rows.instrumental.querySelector(".lane")), r = t.getBoundingClientRect(), c = lane.getBoundingClientRect();
  t.textContent = ""; if (!duration) return;
  const step = [15, 30, 60, 120, 300].find(s => duration / s <= 8) || 600, off = c.left - r.left;
  for (let s = 0; s <= duration; s += step) {
    const sp = document.createElement("span");
    sp.style.left = (off + s / duration * c.width) + "px";
    sp.textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
    t.appendChild(sp);
  }
}
function redraw() { KINDS.forEach(drawWave); drawRuler(); movePlayhead(); }

/* ---------- jobs ---------- */
const status = (msg, err = false) => { const s = $("#status"); s.textContent = msg; s.classList.toggle("err", err); };
const fmt = s => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`;
let file = null;
function pick(f) { file = f; $("#fname").textContent = f ? f.name : "No file selected"; $("#go").disabled = !f; }
$("#file").onchange = e => pick(e.target.files[0] || null);
const drop = $("#drop");
["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => pick(e.dataTransfer.files[0] || null));

/* ---------- key / tempo (estimated server-side from the original upload) ---------- */
let analysisFor = null, keyInfo = null;
const PITCHES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
const keyAt = n => keyInfo ? `${PITCHES[(((keyInfo.tonic + n) % 12) + 12) % 12]} ${keyInfo.mode}` : "";
function renderKey(n) {  // label the detected key and, while transposed, the target key
  if (!keyInfo) return;
  if (analysisFor !== jobId) { $("#k-key").textContent = keyInfo.key; return; }  // new upload still separating
  $("#k-key").textContent = n ? `${keyInfo.key} → ${keyAt(n)}` : keyInfo.key;
  $("#semi-val").textContent = semiLabel(n) + (n ? ` · ${keyAt(n)}` : "");
}
async function showAnalysis(id) {
  if (analysisFor === id) return;
  analysisFor = id; keyInfo = null;
  const box = $("#keybpm"); box.hidden = false;
  $("#k-key").textContent = "…"; $("#k-bpm").textContent = "…"; $("#k-alt").textContent = "Detecting key and tempo…";
  try {
    const r = await fetch(`/api/jobs/${id}/analysis`);
    const a = await r.json();
    if (analysisFor !== id) return;  // another song was loaded meanwhile
    if (!r.ok) throw new Error(a.detail || r.statusText);
    keyInfo = a; renderKey(+$("#semi").value);
    $("#k-bpm").textContent = `${Math.round(a.bpm)} BPM`;
    $("#k-alt").textContent = `Estimates. Could also be ${a.alt_key}, or ${Math.round(a.bpm_half)} / ${Math.round(a.bpm_double)} BPM.`;
  } catch (e) {
    if (analysisFor !== id) return;
    $("#k-key").textContent = "–"; $("#k-bpm").textContent = "–"; $("#k-alt").textContent = "Key/tempo unavailable: " + e.message;
  }
}

$("#go").onclick = async () => {
  if (!file) return;
  setPlaying(false); $("#go").disabled = true; $("#bar").hidden = false; status("Uploading…");
  const fd = new FormData(); fd.append("file", file);
  try {
    const job_id = await startJob("/api/jobs?" + new URLSearchParams({ model: model.value, method: method.value }), { method: "POST", body: fd });
    showAnalysis(job_id);  // runs alongside separation
    await load(job_id, await waitJob(job_id), file.name);
  } catch (e) { status("Error: " + e.message, true); }
  $("#bar").hidden = true; $("#go").disabled = !file;
};

async function startJob(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return (await r.json()).job_id;
}
function showProgress(pct) {  // determinate bar while a % is known, the sliding bar otherwise
  $("#bar").classList.toggle("det", pct != null);
  $("#bar i").style.width = pct != null ? pct + "%" : "";
}
async function waitJob(id) {
  const t0 = Date.now();
  let j, misses = 0;
  do {
    await new Promise(res => setTimeout(res, 1500));
    try { j = await (await fetch(`/api/jobs/${id}`)).json(); misses = 0; }
    catch (e) { if (++misses > 5) throw e; j = { status: "processing" }; continue; }  // ride out a dropped poll
    const secs = `${Math.round((Date.now() - t0) / 1000)}s`, pct = j.progress;
    status(j.status !== "downloading" ? `Processing… ${secs}`
      : pct == null ? "Downloading…" : pct < 100 ? `Downloading… ${pct}%` : "Converting to MP3…");
    showProgress(j.status === "downloading" && pct != null && pct < 100 ? pct : null);
  } while (["downloading", "queued", "processing"].includes(j.status));
  showProgress(null);
  if (j.status === "error") throw new Error(j.error);
  return j;
}

/* ---------- YouTube link: download as MP3, or download + separate ---------- */
const linkBtns = [$("#link-mp3"), $("#link-go")];
$("#link").oninput = e => linkBtns.forEach(b => { b.disabled = !e.target.value.trim(); });
async function fromLink(separate) {
  const url = $("#link").value.trim();
  if (!url) return;
  if (separate) setPlaying(false);
  linkBtns.forEach(b => { b.disabled = true; }); $("#bar").hidden = false; status("Downloading…");
  try {
    const q = new URLSearchParams({ url, separate, model: model.value, method: method.value });
    const job_id = await startJob("/api/link?" + q, { method: "POST" });
    const j = await waitJob(job_id);
    if (separate) await load(job_id, j, j.filename);
    else { location.href = `/api/jobs/${job_id}/original?download=true`; status(`Downloaded ${j.filename}.`); }
  } catch (e) { status("Error: " + e.message, true); }
  $("#bar").hidden = true; linkBtns.forEach(b => { b.disabled = !$("#link").value.trim(); });
}
$("#link-mp3").onclick = () => fromLink(false);
$("#link-go").onclick = () => fromLink(true);
$("#link").onkeydown = e => { if (e.key === "Enter") fromLink(true); };

/* ---------- transpose: the server pitch-shifts every track (tempo unchanged); preview + downloads follow ---------- */
let semis = 0, trackName = "original", xposeSeq = 0, xposeTimer = 0;
const semiLabel = n => (n > 0 ? "+" : n < 0 ? "−" : "") + Math.abs(n) + " st";
const stemName = n => n.replace(/\.[^.]+$/, "");
const SEMI_IDLE = "Tempo stays the same. Applies to every track and download.";
function setSources(id, n) {
  const base = `/api/jobs/${id}`, q = n ? `semitones=${n}&` : "";
  KINDS.forEach(k => { audio[k].src = `${base}/${k}${n ? "?semitones=" + n : ""}`; $(`#dl-${k}`).href = `${base}/${k}?${q}download=true`; });
  const sfx = n ? ` (${n > 0 ? "+" : ""}${n} st)` : "", tag = n ? ` · ${semiLabel(n)}` : "";
  $("#dl-original").download = n ? `${stemName(trackName)}${sfx}.wav` : trackName;
  $("#dl-instrumental").download = `Instrumental${sfx}.wav`; $("#dl-vocals").download = `vocals${sfx}.wav`;
  $(".nm", rows.original).textContent = trackName + tag;
  $(".nm", rows.instrumental).textContent = "Instrumental.wav" + tag;
  $(".nm", rows.vocals).textContent = "vocals.wav" + tag;
}
function showSemi(n) {
  const r = $("#semi"); r.value = n; r.setAttribute("aria-valuetext", `${n} semitones`);
  $("#semi-val").textContent = semiLabel(n); $("#semi-reset").disabled = n === 0;
  renderKey(n);
}
const semiNote = (msg, busy = false) => { $("#semi-note").textContent = msg; $(".xpose").classList.toggle("busy", busy); };
async function applyTranspose(n) {
  if (!jobId) return;
  const seq = ++xposeSeq, id = jobId;
  semiNote(n ? `Transposing ${semiLabel(n)}…` : "Restoring original pitch…", true);
  try {
    if (n) {
      const r = await fetch(`/api/jobs/${id}/transpose?semitones=${n}`, { method: "POST" });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    }
    if (seq !== xposeSeq || id !== jobId) return;  // superseded by a newer choice
    const t = master().currentTime, wasPlaying = !master().paused;
    setPlaying(false);
    const ready = KINDS.map(k => new Promise(res => audio[k].addEventListener("loadedmetadata", res, { once: true })));
    setSources(id, n); semis = n;
    await Promise.all(ready);
    if (seq !== xposeSeq) return;
    seek(t); if (wasPlaying) setPlaying(true);
    semiNote(n ? `Transposed ${semiLabel(n)}. Tempo unchanged.` : SEMI_IDLE);
  } catch (e) {
    if (seq !== xposeSeq) return;
    semiNote("Transpose failed: " + e.message); showSemi(semis);
  }
}
function chooseSemi(n, delay = 450) {
  n = Math.max(-12, Math.min(12, n)); showSemi(n);
  clearTimeout(xposeTimer);
  if (n === semis && !$(".xpose").classList.contains("busy")) return;
  xposeTimer = setTimeout(() => applyTranspose(n), delay);
}
$("#semi").oninput = e => chooseSemi(+e.target.value);
$("#semi-down").onclick = () => chooseSemi(+$("#semi").value - 1);
$("#semi-up").onclick = () => chooseSemi(+$("#semi").value + 1);
$("#semi-reset").onclick = () => chooseSemi(0, 0);

async function load(id, j, name) {
  jobId = id; const base = `/api/jobs/${id}`;
  showAnalysis(id);
  j = j || await (await fetch(base)).json();
  name = name || j.filename || "original";
  trackName = name; semis = 0; xposeSeq++; clearTimeout(xposeTimer); showSemi(0); semiNote(SEMI_IDLE);
  setSources(id, 0); $("#xpose").hidden = false;
  $$(".th a").forEach(a => a.removeAttribute("aria-disabled"));
  const res = await Promise.all(KINDS.map(k => fetch(`${base}/peaks/${k}`).then(r => r.json())));
  KINDS.forEach((k, i) => { peaks[k] = res[i]; });
  duration = res[1].duration_s;
  $("#tracks").classList.remove("idle"); $("#empty").hidden = true; $("#playhead").hidden = false; $("#play").disabled = false;
  redraw();
  const i = j.info;
  status(i ? `Done in ${i.inference_s.toFixed(1)}s (real-time factor ${i.rtf.toFixed(2)}, ${i.device}). Duration ${fmt(duration)}.` + (j.clipped ? " Peak exceeded full scale; WAV is limited to ±1.0." : "") : `Loaded ${name}.`);
}

async function loadHistory() {
  const box = $("#hist"); box.textContent = "";
  const rows_ = await (await fetch("/api/history")).json();
  if (!rows_.length) { box.innerHTML = '<div class="empty">Nothing processed yet.</div>'; return; }
  rows_.forEach(r => {
    const d = document.createElement("div"); d.className = "item";
    const l = document.createElement("div"); l.textContent = r.filename || r.job_id;
    const sp = document.createElement("span"); sp.textContent = ` ${r.duration_s ? fmt(r.duration_s) : ""} · ${r.model || ""} · ${new Date(r.finished * 1000).toLocaleString()}`;
    l.appendChild(sp);
    const b = document.createElement("button"); b.textContent = "Open";
    b.onclick = async () => { show("separate"); setPlaying(false); try { await load(r.job_id, null, r.filename); } catch (e) { status("Error: " + e.message, true); } };
    d.append(l, b); box.appendChild(d);
  });
}

applyTheme(store.get("theme", null));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => !store.get("theme", null) && applyTheme(null));

/* dev only: the server exposes /api/dev/stamp when started with scripts/dev.py; reload the page when static files change */
fetch("/api/dev/stamp").then(r => r.ok ? r.json() : null).then(first => {
  if (!first) return;
  setInterval(async () => {
    try { const n = await (await fetch("/api/dev/stamp")).json(); if (n.stamp !== first.stamp) location.reload(); } catch { /* server restarting */ }
  }, 1000);
}).catch(() => {});
