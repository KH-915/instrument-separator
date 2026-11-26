"use strict";
/* Tuner: live microphone pitch detection (YIN) -> note, octave, cents off.
   Pure helpers (yin, noteOf) are exposed on window.Tuner so they can be tested outside the page. */
(function () {
  const NAMES = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];
  const FMIN = 30, FMAX = 1500;   // low B on a 5-string bass .. well above any open string
  const GATE_DB = -55;            // below this input level the tuner shows "listening"
  const IN_TUNE = 5;              // ± cents counted as in tune

  /* YIN (de Cheveigné & Kawahara 2002): difference function, cumulative-mean normalisation,
     absolute threshold, parabolic interpolation. Returns {freq, clarity} or null. */
  function yin(buf, sr, threshold = 0.12) {
    const tauMin = Math.max(2, Math.floor(sr / FMAX)), tauMax = Math.min(Math.floor(buf.length / 2), Math.ceil(sr / FMIN));
    const W = buf.length - tauMax, d = new Float32Array(tauMax + 1);
    for (let tau = 1; tau <= tauMax; tau++) {
      let s = 0;
      for (let i = 0; i < W; i++) { const x = buf[i] - buf[i + tau]; s += x * x; }
      d[tau] = s;
    }
    let run = 0; d[0] = 1;
    for (let tau = 1; tau <= tauMax; tau++) { run += d[tau]; d[tau] = run ? d[tau] * tau / run : 1; }
    let tau = -1;
    for (let t = tauMin; t <= tauMax; t++) {
      if (d[t] < threshold) { while (t + 1 <= tauMax && d[t + 1] < d[t]) t++; tau = t; break; }
    }
    if (tau < 0) return null;
    const a = d[tau - 1], b = d[tau], c = tau + 1 <= tauMax ? d[tau + 1] : b, den = a - 2 * b + c;
    const t = den ? tau + (a - c) / (2 * den) : tau;
    return { freq: sr / t, clarity: 1 - b };
  }

  /* Nearest equal-tempered note relative to the A4 reference. */
  function noteOf(freq, a4 = 440) {
    const midi = 69 + 12 * Math.log2(freq / a4), n = Math.round(midi);
    return { midi: n, name: NAMES[((n % 12) + 12) % 12], octave: Math.floor(n / 12) - 1, cents: (midi - n) * 100,
             target: a4 * 2 ** ((n - 69) / 12) };
  }
  const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

  window.Tuner = { yin, noteOf, median, IN_TUNE };
  if (typeof document === "undefined" || !document.getElementById("v-tuner")) return;

  /* ---------- page ---------- */
  const $ = s => document.querySelector(s);
  const el = { start: $("#tu-start"), a4: $("#tu-a4"), ref: $("#tu-ref"), note: $("#tu-note"), oct: $("#tu-oct"),
               hz: $("#tu-hz"), cents: $("#tu-cents"), needle: $("#tu-needle"), meter: $("#tu-meter"),
               status: $("#tu-status"), level: $(".tu-level i"), box: $("#tu-read") };
  const store = { get(k, d) { try { return localStorage.getItem(k) ?? d; } catch { return d; } },
                  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } } };
  el.a4.value = store.get("a4", "440");
  const a4 = () => { const v = +el.a4.value; return v >= 400 && v <= 480 ? v : 440; };
  el.a4.onchange = () => { el.a4.value = a4(); store.set("a4", el.a4.value); if (osc) osc.frequency.value = a4(); };

  let ctx = null, stream = null, analyser = null, buf = null, raf = 0, osc = null, frame = 0;
  let hist = [], shownCents = 0, lastNote = null, lastHeard = 0;

  const status = (m, err = false) => { el.status.textContent = m; el.status.classList.toggle("err", err); };
  function audioCtx() { ctx = ctx || new (window.AudioContext || window.webkitAudioContext)(); ctx.resume(); return ctx; }

  async function start() {
    if (!navigator.mediaDevices?.getUserMedia) { status("This browser can't access the microphone here (it needs localhost or https).", true); return; }
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    } catch (e) {
      status(e.name === "NotAllowedError" ? "Microphone permission was denied. Allow it in the address bar and press Start again." : "Microphone unavailable: " + e.message, true);
      return;
    }
    const c = audioCtx();
    analyser = c.createAnalyser(); analyser.fftSize = 4096;   // ≈85 ms at 48 kHz: enough periods for a low E on bass
    c.createMediaStreamSource(stream).connect(analyser);
    buf = new Float32Array(analyser.fftSize);
    el.start.textContent = "Stop"; el.start.setAttribute("aria-pressed", "true");
    status("Listening… play a single note."); hist = []; lastNote = null;
    loop();
  }
  function stop() {
    cancelAnimationFrame(raf); raf = 0;
    stream?.getTracks().forEach(t => t.stop()); stream = null; analyser = null;
    el.start.textContent = "Start tuner"; el.start.setAttribute("aria-pressed", "false");
    status("Tuner is off. The microphone is only used while it runs.");
    el.level.style.width = "0"; idle();
  }
  function idle() {
    el.note.textContent = "–"; el.oct.textContent = ""; el.hz.textContent = "— Hz"; el.cents.textContent = "";
    el.box.className = "tu-read dim"; el.needle.style.setProperty("--c", 0); el.meter.setAttribute("aria-valuenow", "0");
    el.meter.setAttribute("aria-valuetext", "no note");
  }

  function loop() {
    raf = requestAnimationFrame(loop);
    if (frame++ % 2) return;          // ~30 analyses per second is plenty and keeps CPU low
    analyser.getFloatTimeDomainData(buf);
    let rms = 0; for (let i = 0; i < buf.length; i++) rms += buf[i] * buf[i];
    const db = 10 * Math.log10(rms / buf.length + 1e-12);
    el.level.style.width = Math.max(0, Math.min(100, (db + 70) * 1.6)) + "%";
    const r = db > GATE_DB ? yin(buf, ctx.sampleRate) : null;
    const now = performance.now();
    if (!r || r.clarity < 0.85) {
      if (now - lastHeard > 1200) { hist = []; lastNote = null; idle(); el.box.classList.add("dim"); }
      return;
    }
    lastHeard = now;
    hist.push(r.freq); if (hist.length > 7) hist.shift();
    // drop an outlier window (octave jumps / attack transients) instead of averaging through it
    const f = median(hist), n = noteOf(f, a4());
    if (lastNote !== null && n.midi !== lastNote) { hist = [r.freq]; shownCents = noteOf(r.freq, a4()).cents; }
    lastNote = n.midi;
    shownCents += (n.cents - shownCents) * 0.35;
    render(f, n);
  }
  function render(f, n) {
    const c = Math.round(shownCents), ok = Math.abs(shownCents) <= IN_TUNE;
    el.note.textContent = n.name; el.oct.textContent = n.octave;
    el.hz.textContent = `${f.toFixed(1)} Hz`;
    el.cents.textContent = ok ? "In tune" : `${c > 0 ? "+" : "−"}${Math.abs(c)} cents · ${c > 0 ? "sharp, tune down" : "flat, tune up"}`;
    el.box.className = "tu-read " + (ok ? "ok" : "off");
    el.needle.style.setProperty("--c", Math.max(-50, Math.min(50, shownCents)) / 50);
    el.meter.setAttribute("aria-valuenow", String(c));
    el.meter.setAttribute("aria-valuetext", `${n.name}${n.octave}, ${c} cents`);
  }

  /* reference tone at A4 so you can tune by ear or check the speakers/mic chain */
  el.ref.onclick = () => {
    if (osc) { osc.stop(); osc = null; el.ref.setAttribute("aria-pressed", "false"); return; }
    const c = audioCtx(), g = c.createGain();
    g.gain.value = 0; g.gain.setTargetAtTime(0.15, c.currentTime, 0.02);
    osc = c.createOscillator(); osc.type = "sine"; osc.frequency.value = a4();
    osc.connect(g).connect(c.destination); osc.start();
    el.ref.setAttribute("aria-pressed", "true");
  };
  el.start.onclick = () => stream ? stop() : start();
  document.addEventListener("viewchange", e => {
    if (e.detail === "tuner") return;
    if (stream) stop();
    if (osc) el.ref.click();
  });
  idle();
})();
