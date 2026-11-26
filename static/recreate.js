"use strict";
/* Recreate view: upload -> transcribe each part to notes -> re-synthesised lines + MIDI.
   Self-contained: shows/hides itself on the app's "viewchange" event and uses its own <audio> elements. */
(function () {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const view = $("#v-recreate");
  if (!view) return;
  document.addEventListener("viewchange", e => {
    view.hidden = e.detail !== "recreate";
    if (e.detail === "recreate") { checkReady(); loadRecent(); } else setPlaying(false);
  });

  const PARTS = ["drums", "bass", "other", "vocals"];
  const DRUM_ROWS = { 36: 0, 38: 1, 42: 2 };
  const fmt = s => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`;
  const status = (msg, err = false) => { const s = $("#rc-status"); s.textContent = msg; s.classList.toggle("err", err); };
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

  /* ---------- availability ---------- */
  let ready = false;
  async function checkReady() {
    try {
      const r = await (await fetch("/api/recreate/status")).json();
      ready = r.ready;
      $("#rc-missing").hidden = r.ready;
      $("#rc-missing-list").textContent = (r.missing || []).join(", ");
    } catch { ready = false; }
    $("#rc-go").disabled = !(ready && file);
  }

  /* ---------- upload ---------- */
  let file = null;
  function pick(f) { file = f; $("#rc-fname").textContent = f ? f.name : "No file selected"; $("#rc-go").disabled = !(ready && f); }
  $("#rc-file").onchange = e => pick(e.target.files[0] || null);
  const drop = $("#rc-drop");
  ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", e => pick(e.dataTransfer.files[0] || null));

  $("#rc-go").onclick = async () => {
    const parts = $$("#rc-parts input:checked").map(i => i.value);
    if (!file || !parts.length) { status(parts.length ? "Choose a file first." : "Pick at least one part.", true); return; }
    setPlaying(false); $("#rc-go").disabled = true; $("#rc-bar").hidden = false; status("Uploading…");
    const fd = new FormData(); fd.append("file", file);
    const model = $("#model") ? $("#model").value : "htdemucs";
    try {
      const r = await fetch("/api/recreate?" + new URLSearchParams({ parts: parts.join(","), model }), { method: "POST", body: fd });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
      const { job_id } = await r.json(), t0 = Date.now();
      let j;
      do {
        await new Promise(res => setTimeout(res, 1200));
        j = await (await fetch(`/api/recreate/${job_id}`)).json();
        status(`${j.stage || "Working…"} ${Math.round((Date.now() - t0) / 1000)}s`);
      } while (j.status === "queued" || j.status === "processing");
      if (j.status === "error") throw new Error(j.error);
      await load(job_id, j);
      loadRecent();
    } catch (e) { status("Error: " + e.message, true); }
    $("#rc-bar").hidden = true; $("#rc-go").disabled = !(ready && file);
  };

  /* ---------- result: rows with piano-roll lanes and synced audio ---------- */
  let audio = {}, keys = [], duration = 0, notes = null;
  const master = () => audio[keys[1]] || audio.original;

  function row(k, label, sub, href) {
    const r = document.createElement("div");
    r.className = "rc-row"; r.dataset.k = k;
    r.innerHTML = `<div class="rc-th"><div class="rc-top"><b></b>${href ? `<a aria-label="Download"><svg><use href="#i-down"/></svg></a>` : ""}</div>
      <small></small><div class="rc-ctl"><input type="range" min="0" max="1" step="0.01" value="0.8"><button class="rc-mute" aria-pressed="false">Mute</button></div></div>
      <div class="rc-lane"><canvas></canvas></div>`;
    $("b", r).textContent = label; $("small", r).textContent = sub;
    $("input", r).setAttribute("aria-label", label + " volume");
    if (href) { const a = $("a", r); a.href = href; }
    return r;
  }
  function applyVolume(k) {
    const r = $(`.rc-row[data-k="${k}"]`), m = $(".rc-mute", r);
    audio[k].volume = +$("input", r).value;
    audio[k].muted = m.getAttribute("aria-pressed") === "true";
    m.textContent = audio[k].muted ? "Muted" : "Mute";
  }

  async function load(id, j) {
    setPlaying(false);
    Object.values(audio).forEach(a => { a.pause(); a.removeAttribute("src"); });
    const base = `/api/recreate/${id}`;
    j = j || await (await fetch(base)).json();
    notes = await (await fetch(`${base}/notes`)).json();
    duration = notes.duration_s;
    keys = ["original", ...Object.keys(notes.parts)];
    const box = $("#rc-rows"); box.textContent = "";
    audio = {};
    keys.forEach(k => {
      const a = new Audio(); a.preload = "auto"; a.src = `${base}/${k}`; audio[k] = a;
      const p = notes.parts[k];
      const r = k === "original"
        ? row(k, "Original", j.filename || "original", null)
        : row(k, p.label, `${p.notes.length} ${p.is_drum ? "hits" : "notes"}`, `${base}/${k}?download=true`);
      box.appendChild(r);
      $("input", r).oninput = () => applyVolume(k);
      $(".rc-mute", r).onclick = e => { e.currentTarget.setAttribute("aria-pressed", String(e.currentTarget.getAttribute("aria-pressed") !== "true")); applyVolume(k); };
      if (k === "original") $(".rc-mute", r).setAttribute("aria-pressed", "true");
      $(".rc-lane", r).onclick = e => { const c = e.currentTarget.getBoundingClientRect(); seek(Math.min(1, Math.max(0, (e.clientX - c.left) / c.width)) * duration); };
      applyVolume(k);
    });
    master().onended = () => setPlaying(false);
    $("#rc-midi").href = `${base}/midi?download=true`; $("#rc-mix").href = `${base}/mix?download=true`;
    $("#rc-result").hidden = false; $("#rc-play").disabled = false;
    const t = j.timings || {}, total = Object.values(t).reduce((a, b) => a + b, 0);
    status(`Done${total ? ` in ${total.toFixed(1)}s` : ""}. ${fmt(duration)}, tempo ≈ ${Math.round(notes.tempo)} BPM. The original is muted; unmute it to compare.`);
    redraw();
  }

  function drawRoll(k) {
    const r = $(`.rc-row[data-k="${k}"]`); if (!r) return;
    const cv = $("canvas", r), dpr = devicePixelRatio;
    const w = cv.width = cv.clientWidth * dpr, h = cv.height = cv.clientHeight * dpr, g = cv.getContext("2d");
    g.clearRect(0, 0, w, h);
    if (k === "original" || !notes) {
      g.fillStyle = css("--rc-orig"); g.globalAlpha = 0.35;
      g.font = `${11 * dpr}px system-ui`; g.fillText("Reference (unmute to compare)", 8 * dpr, h / 2 + 4 * dpr);
      return;
    }
    const p = notes.parts[k], ns = p.notes; if (!ns.length) return;
    let lo, hi, y;
    if (p.is_drum) { lo = 0; hi = 2; y = n => DRUM_ROWS[n[2]] ?? 1; }
    else { lo = Math.min(...ns.map(n => n[2])); hi = Math.max(...ns.map(n => n[2])); if (hi - lo < 12) { lo -= 6; hi += 6; } y = n => n[2] - lo; }
    const rows = hi - lo + 1, rh = (h - 8 * dpr) / rows;
    g.fillStyle = css("--rc-" + k);
    for (const n of ns) {
      const x0 = n[0] / duration * w, x1 = p.is_drum ? x0 + 2 * dpr : Math.max(x0 + 2 * dpr, n[1] / duration * w);
      g.globalAlpha = 0.35 + 0.65 * n[3] / 127;
      g.fillRect(x0, h - 4 * dpr - (y(n) + 1) * rh, x1 - x0, Math.max(dpr * 1.5, rh - dpr * 0.5));
    }
    g.globalAlpha = 1;
  }
  function drawRuler() {
    const t = $("#rc-ticks"); t.textContent = ""; if (!duration) return;
    const lane = $(".rc-lane"); if (!lane) return;
    const r = t.getBoundingClientRect(), c = lane.getBoundingClientRect();
    const step = [5, 10, 15, 30, 60, 120, 300].find(s => duration / s <= 8) || 600;
    for (let s = 0; s <= duration; s += step) {
      const sp = document.createElement("span");
      sp.style.left = (c.left - r.left + s / duration * c.width) + "px";
      sp.textContent = fmt(s); t.appendChild(sp);
    }
  }
  function movePlayhead() {
    const lane = $(".rc-lane"); if (!duration || !lane || !master()) return;
    const c = lane.getBoundingClientRect(), t = $("#rc-tracks").getBoundingClientRect();
    $("#rc-playhead").style.left = (c.left - t.left + (master().currentTime / duration) * c.width - 1) + "px";
  }
  function redraw() { if (view.hidden) return; keys.forEach(drawRoll); drawRuler(); movePlayhead(); }
  addEventListener("resize", redraw);
  document.addEventListener("viewchange", () => setTimeout(redraw, 0));
  new MutationObserver(() => setTimeout(redraw, 0)).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  function setPlaying(on) {
    Object.values(audio).forEach(a => on ? a.play().catch(() => {}) : a.pause());
    const b = $("#rc-play"); if (!b) return;
    b.setAttribute("aria-label", on ? "Pause" : "Play");
    b.innerHTML = on ? '<svg viewBox="0 0 24 24"><path d="M6 4h4v16H6zM14 4h4v16h-4z"/></svg>' : '<svg viewBox="0 0 24 24"><path d="M6 4l14 8-14 8z"/></svg>';
  }
  function seek(t) { Object.values(audio).forEach(a => { a.currentTime = t; }); movePlayhead(); }
  $("#rc-play").onclick = () => master() && setPlaying(master().paused);
  (function tick() {
    const m = master();
    if (m && !m.paused) {
      movePlayhead();
      Object.values(audio).forEach(a => { if (a !== m && Math.abs(a.currentTime - m.currentTime) > 0.15) a.currentTime = m.currentTime; });
    }
    requestAnimationFrame(tick);
  })();

  /* ---------- recent ---------- */
  async function loadRecent() {
    const box = $("#rc-recent"); box.textContent = "";
    let list = [];
    try { list = await (await fetch("/api/recreate")).json(); } catch { /* server down */ }
    $("#rc-recent-wrap").hidden = !list.length;
    list.slice(0, 8).forEach(r => {
      const d = document.createElement("div"); d.className = "item";
      const l = document.createElement("div"); l.textContent = r.filename || r.job_id;
      const sp = document.createElement("span");
      sp.textContent = ` ${r.duration_s ? fmt(r.duration_s) : ""} · ${(r.parts || []).join(", ")} · ${new Date(r.finished * 1000).toLocaleString()}`;
      l.appendChild(sp);
      const b = document.createElement("button"); b.textContent = "Open";
      b.onclick = async () => { try { await load(r.job_id, null); scrollTo({ top: 0, behavior: "smooth" }); } catch (e) { status("Error: " + e.message, true); } };
      d.append(l, b); box.appendChild(d);
    });
  }
})();
