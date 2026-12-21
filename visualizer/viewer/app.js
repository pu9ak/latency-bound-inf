// Frameglass viewer. Served by visualizer/serve.py (/api/...), or opened from a static
// export (visualizer/export.py), where window.FRAMEGLASS_DATA holds the same answers.

// Which serving stack a capture ran: the engine, and the policy for in-process engines.
// Captures from before the [serving] table ran llama.cpp.
function stackText(meta) {
  const engine = (meta.serving && meta.serving.engine) || "llama";
  const policy = meta.worker && meta.worker.engine && meta.worker.engine.policy;
  return policy ? `${engine} ${policy}` : engine;
}

const FAMILIES = ["attention", "matmul", "normalization", "copy / convert", "quantize", "elementwise", "other"];
const FAMILY_VAR = {
  "attention": "--f-attention", "matmul": "--f-matmul", "normalization": "--f-normalization",
  "copy / convert": "--f-copy", "quantize": "--f-quantize", "elementwise": "--f-elementwise",
  "other": "--f-other",
};
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const familyColor = (family) => css(FAMILY_VAR[family] || "--f-other");
const $ = (selector) => document.querySelector(selector);
const fmt = (x, digits = 0) => (x == null || Number.isNaN(x) ? "unknown" : x.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits }));
const signed = (x, digits = 1) => (x == null ? "unknown" : `${x > 0 ? "+" : x < 0 ? "−" : "±"}${fmt(Math.abs(x), digits)}`);
const median = (xs) => {
  const s = xs.filter((x) => x != null).sort((a, b) => a - b);
  if (!s.length) return null;
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const el = (tag, props = {}, children = []) => {
  const { dataset, ...rest } = props; // dataset is read-only on an element: copy its entries
  const e = Object.assign(document.createElement(tag), rest);
  if (dataset) Object.assign(e.dataset, dataset);
  e.append(...children);
  return e;
};
// Tooltip text as nodes: only <br> and <b>...</b> are markup. Everything else is text, never
// HTML, because kernel and process names come from the trace.
const tipNodes = (markup) => markup.split(/(<br>|<b>.*?<\/b>)/).filter(Boolean).map((part) =>
  part === "<br>" ? el("br") : part.startsWith("<b>") && part.endsWith("</b>") ? el("b", { textContent: part.slice(3, -4) }) : part);

// ---- data: the local server, or a static export --------------------------------------
const STATIC = window.FRAMEGLASS_DATA || null;
const api = {
  list: async () => (STATIC ? STATIC.library : (await fetch("api/bundles")).json()),
  bundle: async (id) => (STATIC ? STATIC.bundles[id] : (await fetch(`api/bundles/${encodeURIComponent(id)}`)).json()),
  compare: async (a, b) => {
    if (STATIC) return STATIC.compares[`${a}|${b}`];
    const res = await fetch(`api/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
    return res.ok ? res.json() : null;
  },
};

// SMs the measured tenant could use (MPS-verified partition size, or the whole GPU).
const assigned = (b) => b.sms_assigned || { sms: b.gpu.sms, of: b.gpu.sms, source: "whole GPU" };
const smsText = (a) => `${a.sms ?? "?"} of ${a.of ?? "?"} SMs (${a.source})`;
const steadyOf = (b) => (b.frames.length > 1 ? b.frames.slice(1) : b.frames);

let library = [];
let bundle = null; // the single-capture view
let bundleId = null;
let cmp = null; // {a, b, ids, result, kernel}

// ---- library ---------------------------------------------------------------------------
async function loadLibrary() {
  library = await api.list();
  const ul = $("#bundle-list");
  ul.replaceChildren(...library.map((b) => {
    const tick = el("input", { type: "checkbox", className: "tick", title: "compare" });
    tick.dataset.id = b.id;
    tick.onclick = (e) => { e.stopPropagation(); updateCompareButton(); };
    const li = el("li", {}, [
      el("div", { className: "name" }, [tick, " ", b.meta.name || b.id]),
      el("div", { className: "line", textContent: `${b.id.slice(0, 15)} · ${stackText(b.meta)} · ${b.meta.tenants || 1} tenant(s) · ${b.meta.sharing || "timeslice"}${b.sms_assigned && b.sms_assigned.sms != null ? ` · ${b.sms_assigned.sms} SMs` : ""}` }),
      el("div", { className: "line", textContent: `frame ${fmt(b.client_latency_ms)} ms · GPU ${fmt(b.gpu_span_ms)} ms · idle ${fmt(b.idle_ms, 1)} ms${b.notes ? " · notes" : ""}` }),
    ]);
    li.dataset.id = b.id;
    li.onclick = () => openBundle(b.id);
    return li;
  }));
  if (!library.length) ul.replaceChildren(el("li", { className: "line", textContent: "No bundles yet: run python -m visualizer.capture" }));
}

function ticked() { return [...document.querySelectorAll("#bundle-list .tick:checked")].map((t) => t.dataset.id); }
function updateCompareButton() { $("#compare-button").disabled = ticked().length !== 2; }
function markSelected(ids) { document.querySelectorAll("#bundle-list li").forEach((li) => li.classList.toggle("selected", ids.includes(li.dataset.id))); }

function show(section) {
  $("#empty").hidden = true;
  $("#bundle").hidden = section !== "bundle";
  $("#compare").hidden = section !== "compare";
}

// ---- deep links: #<id>&frame=<i>  or  #compare=<a>,<b>&kernel=<key>&frame=<i> --------------
function parseHash() {
  const parts = decodeURIComponent(location.hash.slice(1)).split("&").filter(Boolean);
  const out = {};
  for (const p of parts) {
    const i = p.indexOf("=");
    if (i < 0) out.id = p; else out[p.slice(0, i)] = p.slice(i + 1);
  }
  return out;
}
function setHash(fields) {
  const parts = Object.entries(fields).filter(([, v]) => v != null && v !== "").map(([k, v]) => (k === "id" ? v : `${k}=${v}`));
  history.replaceState(null, "", `#${parts.map(encodeURIComponent).join("&").replaceAll("%3D", "=").replaceAll("%2C", ",").replaceAll("%7C", "|")}`);
}

// ---- timeline (shared by the single and the compare views) -------------------------------
function frameKernels(b, frame) {
  const k = b.kernels, rows = [];
  for (let i = 0; i < k.frame.length; i++) {
    if (k.frame[i] !== frame) continue;
    rows.push({ start: k.start_us[i], dur: k.dur_us[i], name: b.names[k.name[i]], stream: k.stream[i], blocks: k.blocks[i], threads: k.threads[i], bps: k.blocks_per_sm[i], corr: k.corr ? k.corr[i] : null, clock: k.gpu_clock_mhz ? k.gpu_clock_mhz[i] : null });
  }
  return rows;
}
// GPU time slices (nsys --gpuctxsw, system-wide): whose context held the GPU, and when
function frameSlices(b, frame) {
  const s = b.gpu_slices;
  if (!s) return [];
  return s.rows.filter((r) => r[0] === frame).map((r) => ({ start: r[1], dur: r[2], owner: s.owners[r[3]] }));
}

// ---- Nsight Compute repeats (#19 Step 3) ----------------------------------------------
const repeatChoice = new Map(); // bundle name -> repeat id chosen in the table
function ncuRepeat(b) {
  const reps = b.ncu_repeats || [];
  if (!reps.length) return null;
  const chosen = reps.find((r) => r.repeat === repeatChoice.get(b.meta.name));
  return chosen || reps.find((r) => r.cell === b.meta.cell) || reps[0];
}
const groupKey = (r) => `${r.name.short}|${r.blocks}|${r.threads}`;
function hex(c) { const m = c.replace("#", ""); return [0, 2, 4].map((i) => parseInt(m.slice(i, i + 2), 16)); }
function hitColor(pct) { // one hue, light (0% hits) to dark (100%); dark mode swaps the ends
  const lo = hex(css("--hit-lo")), hi = hex(css("--hit-hi")), f = Math.max(0, Math.min(1, pct / 100));
  return `rgb(${lo.map((v, i) => Math.round(v + (hi[i] - v) * f)).join(",")})`;
}
function ncuText(g, rep) {
  const stalls = Object.entries(g.stalls_pct || {}).map(([k, v]) => `${k.replaceAll("_", " ")} ${fmt(v)}%`).join(", ");
  const expected = g.expected_ms == null ? `expected memory time n/a: ${g.expected_why}` : `expected memory time ${fmt(g.expected_ms, 3)} ms (${g.bound}-bound model, lower bound)`;
  return `L2 hit ${fmt(g.l2_hit_pct, 1)}%, L1 hit ${fmt(g.l1_hit_pct, 1)}%<br>ncu: ${fmt(g.time_ms, 3)} ms on ${g.sms} SMs at ${g.clock_mhz} MHz; ${expected}<br>memory stalls ${fmt(g.memory_stall_pct, 1)}% (upper bound on memory's share); ${stalls}<br>repeat ${rep.repeat}: ${rep.mode} cache, cell ${rep.cell}; ${rep.counter_scope}`;
}

function makeTimeline(canvas, opts = {}) {
  const t = { canvas, tip: canvas.parentElement.querySelector(".tooltip"), b: null, rows: [], slices: [], t0: 0, t1: 1, end: 1, highlight: null, onZoom: null, ...opts };
  const modelSms = () => assigned(t.b).sms || t.b.gpu.sms;
  t.set = (b, frame, end) => {
    t.b = b; t.frame = frame; t.rows = frameKernels(b, frame); t.slices = frameSlices(b, frame);
    t.end = end ?? Math.max(...t.rows.map((r) => r.start + r.dur));
    t.t0 = 0; t.t1 = t.end; t.draw();
  };
  t.draw = () => {
    if (!t.b) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const streams = Object.keys(t.b.streams).map(Number).sort((a, b) => a - b);
    const recorded = t.b.gpu_slices != null;
    const dram = t.b.soc_dram ? (t.b.soc_dram.bins.gpu_read || {})[String(t.frame)] : null;
    const left = 150, right = 10, top = 8, laneH = 30, dramH = 44;
    const lanes = streams.length + (recorded ? 2 : 1);
    const dramTop = top + lanes * laneH;
    const rep = ncuRepeat(t.b);
    const clock = t.b.gpu_clock ? t.b.gpu_clock.frames[String(t.frame)] : null;
    const clockTop = dramTop + (dram ? dramH : 0), clockH = 34;
    const cmem = t.b.cuda_memory ? t.b.cuda_memory.frames[String(t.frame)] : null;
    const memTop = clockTop + (clock ? clockH : 0), memH = 34;
    const smTop = memTop + (cmem ? memH : 0), smH = 34;
    const sched = t.b.os_scheduler ? t.b.os_scheduler.frames[String(t.frame)] : null;
    const cpuTop = smTop + smH;
    // harness device samples (#17 import): drawn only when run identity and clock were verified
    const powerKey = t.b.telemetry ? Object.keys(t.b.telemetry.overlaid).find((k) => k.endsWith("|gpu_w")) : null;
    const power = powerKey ? t.b.telemetry.overlaid[powerKey].frames[String(t.frame)] : null;
    const powerTop = cpuTop + (sched ? laneH : 0), powerH = 34;
    const hitTop = powerTop + (power && power.length ? powerH : 0);
    const h = hitTop + (rep ? laneH : 0) + 26;
    canvas.style.height = `${h}px`;
    canvas.width = w * dpr; canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);
    const x = (v) => left + ((v - t.t0) / (t.t1 - t.t0)) * (w - left - right);
    ctx.font = "12px system-ui"; ctx.textBaseline = "middle";
    const plotW = w - left - right;
    // marks are clipped to the plot, so an interval that starts before the view never covers a label
    const clipped = (draw) => { ctx.save(); ctx.beginPath(); ctx.rect(left, 0, plotW, h); ctx.clip(); draw(); ctx.restore(); };

    // idle "bubbles": times inside the frame when no stream had a kernel running
    const sorted = [...t.rows].sort((a, b) => a.start - b.start);
    let busyUntil = sorted.length ? sorted[0].start : 0;
    clipped(() => {
      ctx.fillStyle = css("--idle"); ctx.globalAlpha = 0.16;
      for (const r of sorted) {
        if (r.start > busyUntil) ctx.fillRect(x(busyUntil), top, Math.max(1, x(r.start) - x(busyUntil)), streams.length * laneH);
        busyUntil = Math.max(busyUntil, r.start + r.dur);
      }
      ctx.globalAlpha = 1;
    });

    streams.forEach((s, lane) => {
      const y = top + lane * laneH;
      ctx.fillStyle = css("--ink");
      ctx.fillText(t.b.streams[s], 6, y + laneH / 2);
      ctx.strokeStyle = css("--grid"); ctx.beginPath(); ctx.moveTo(left, y + laneH); ctx.lineTo(w - right, y + laneH); ctx.stroke();
      clipped(() => {
        for (const r of t.rows) {
          if (r.stream !== s || r.start + r.dur < t.t0 || r.start > t.t1) continue;
          ctx.fillStyle = familyColor(r.name.family);
          ctx.fillRect(x(r.start), y + 5, Math.max(1, x(r.start + r.dur) - x(r.start) - 0.5), laneH - 10);
        }
      });
      if (t.highlight) clipped(() => {
        ctx.strokeStyle = css("--ink"); ctx.lineWidth = 2;
        for (const r of t.rows) {
          if (r.stream !== s || `${r.name.short}|${r.blocks}|${r.threads}` !== t.highlight) continue;
          ctx.strokeRect(x(r.start) - 1, y + 3, Math.max(2, x(r.start + r.dur) - x(r.start)) + 2, laneH - 6);
        }
        ctx.lineWidth = 1;
      });
    });

    // GPU time slices (nsys --gpuctxsw): tenant 0's contexts, and every other process's
    const y = top + streams.length * laneH;
    ctx.fillStyle = css("--ink");
    if (!recorded) ctx.fillText("time slices not recorded", 6, y + laneH / 2);
    else {
      [["tenant 0 on the GPU", true], ["other processes on GPU", false]].forEach(([label, own], i) => {
        const ly = y + i * laneH;
        ctx.fillStyle = css("--ink");
        ctx.fillText(label, 6, ly + laneH / 2);
        clipped(() => {
          ctx.fillStyle = css(own ? "--slice-own" : "--switched");
          for (const s of t.slices) {
            if (s.owner.tenant0 !== own || s.start + s.dur < t.t0 || s.start > t.t1) continue;
            ctx.fillRect(x(s.start), ly + 7, Math.max(1, x(s.start + s.dur) - x(s.start) - 0.5), laneH - 14);
          }
        });
      });
    }

    // GPU DRAM read throughput, device-wide, 1 ms means (nsys --soc-metrics)
    if (dram && !dram.some((v) => v != null)) {
      ctx.fillStyle = css("--muted");
      ctx.fillText("GPU DRAM read: no SoC samples in this frame (sampling started later)", left + 6, dramTop + dramH / 2);
    } else if (dram) {
      const peak = 100; // one fixed scale, so two captures' lanes compare directly
      ctx.fillStyle = css("--ink");
      ctx.fillText("GPU DRAM read,", 6, dramTop + 14);
      ctx.fillText("device, % of peak", 6, dramTop + 30);
      ctx.strokeStyle = css("--grid"); ctx.beginPath(); ctx.moveTo(left, dramTop + dramH - 4); ctx.lineTo(w - right, dramTop + dramH - 4); ctx.stroke();
      clipped(() => {
        ctx.fillStyle = css("--dram");
        dram.forEach((v, i) => {
          if (v == null) return;
          const a = i * 1000, b = a + 1000;
          if (b < t.t0 || a > t.t1) return;
          const hgt = (v / peak) * (dramH - 8);
          ctx.fillRect(x(a), dramTop + dramH - 4 - hgt, Math.max(1, x(b) - x(a)), hgt);
        });
      });
    }
    t.dram = dram; t.dramTop = dramTop; t.dramH = dramH;

    // GPU clock (capture's 20 ms samples, aligned by nsys session start): a step line on a
    // fixed 0-1,386 MHz scale, so a governor drop at the start of a frame is visible
    t.clock = clock; t.clockTop = clockTop; t.clockH = clockH;
    if (clock) {
      const top = 1386, base = clockTop + clockH - 4, yv = (m) => base - (Math.min(m, top) / top) * (clockH - 10);
      ctx.fillStyle = css("--ink");
      ctx.fillText("GPU clock, MHz", 6, clockTop + 12);
      ctx.fillStyle = css("--muted");
      ctx.fillText(`(0–${fmt(top)})`, 6, clockTop + 26);
      ctx.strokeStyle = css("--grid"); ctx.beginPath(); ctx.moveTo(left, base); ctx.lineTo(w - right, base); ctx.stroke();
      clipped(() => {
        ctx.strokeStyle = css("--ink"); ctx.lineWidth = 2; ctx.beginPath();
        clock.forEach(([tus, m], i) => {
          const next = i + 1 < clock.length ? clock[i + 1][0] : t.end;
          if (i === 0) ctx.moveTo(x(tus), yv(m)); else ctx.lineTo(x(tus), yv(m));
          ctx.lineTo(x(next), yv(m));
        });
        ctx.stroke(); ctx.lineWidth = 1;
      });
    }

    // CUDA memory held (nsys --cuda-memory-usage): a step line on this frame's own range
    t.cmem = cmem; t.memTop = memTop; t.memH = memH;
    if (cmem) {
      const MiBv = 1024 * 1024, vals = cmem.map(([, device]) => device);
      const lo = Math.min(...vals), hi = Math.max(...vals), span = Math.max(1, hi - lo);
      const base = memTop + memH - 4, yv = (b) => base - ((b - lo) / span) * (memH - 10);
      ctx.fillStyle = css("--ink");
      ctx.fillText("CUDA device memory", 6, memTop + 12);
      ctx.fillStyle = css("--muted");
      ctx.fillText(`${fmt(lo / MiBv, 1)}–${fmt(hi / MiBv, 1)} MiB`, 6, memTop + 26);
      clipped(() => {
        ctx.strokeStyle = css("--mem-block"); ctx.lineWidth = 2; ctx.beginPath();
        cmem.forEach(([tus, b], i) => {
          const next = i + 1 < cmem.length ? cmem[i + 1][0] : t.end;
          if (i === 0) ctx.moveTo(x(tus), yv(b)); else ctx.lineTo(x(tus), yv(b));
          ctx.lineTo(x(next), yv(b));
        });
        ctx.stroke(); ctx.lineWidth = 1;
      });
    }

    // SMs busy, an ESTIMATE: each running launch occupies min(blocks, SMs) SMs (blocks spread
    // over the SMs first); the sum over overlapping launches is capped at the assigned SMs.
    // Not a measurement: no per-SM counter is recorded.
    const smsN = modelSms();
    t.smTop = smTop; t.smH = smH;
    {
      const edges = [];
      for (const r of t.rows) { const n = Math.min(r.blocks, smsN); edges.push([r.start, n], [r.start + r.dur, -n]); }
      edges.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const base = smTop + smH - 4, yv = (n) => base - (Math.min(n, smsN) / smsN) * (smH - 10);
      ctx.fillStyle = css("--ink"); ctx.fillText("SMs busy (estimate)", 6, smTop + 12);
      ctx.fillStyle = css("--muted"); ctx.fillText(`0–${smsN}, occupancy model`, 6, smTop + 26);
      ctx.strokeStyle = css("--grid"); ctx.beginPath(); ctx.moveTo(left, base); ctx.lineTo(w - right, base); ctx.stroke();
      clipped(() => {
        ctx.fillStyle = css("--muted"); ctx.globalAlpha = 0.55;
        let n = 0, prev = 0;
        for (const [tus, d] of edges) {
          if (n > 0 && tus > prev) ctx.fillRect(x(prev), yv(n), Math.max(0.5, x(tus) - x(prev)), base - yv(n));
          n += d; prev = tus;
        }
        ctx.globalAlpha = 1;
      });
    }

    // OS thread scheduling of tenant 0 (nsys --cpuctxsw): threads on a CPU, separate from GPU slices
    t.sched = sched; t.cpuTop = cpuTop;
    if (sched) {
      const nThreads = t.b.os_scheduler.threads.length;
      ctx.fillStyle = css("--ink"); ctx.fillText("tenant 0 CPU threads", 6, cpuTop + 10);
      ctx.fillStyle = css("--muted"); ctx.fillText(`${nThreads} threads, OS scheduler`, 6, cpuTop + 24);
      clipped(() => {
        ctx.fillStyle = css("--slice-own");
        for (const [tus, dur, th] of sched) {
          if (tus + dur < t.t0 || tus > t.t1) continue;
          const yy = cpuTop + 4 + (th % 6) * ((laneH - 8) / 6);
          ctx.fillRect(x(tus), yy, Math.max(0.5, x(tus + dur) - x(tus)), (laneH - 8) / 6 - 0.5);
        }
      });
    }

    t.power = power && power.length ? power : null; t.powerTop = powerTop; t.powerH = powerH;
    if (t.power) {
      const vals = t.power.map(([, v]) => v), hi = Math.max(...vals, 1);
      const base = powerTop + powerH - 4, yv = (v) => base - (v / hi) * (powerH - 10);
      ctx.fillStyle = css("--ink"); ctx.fillText("GPU rail power, W", 6, powerTop + 12);
      ctx.fillStyle = css("--muted"); ctx.fillText(`(0–${fmt(hi, 1)}), harness sampler`, 6, powerTop + 26);
      clipped(() => {
        ctx.strokeStyle = css("--ink"); ctx.lineWidth = 1.5; ctx.beginPath();
        t.power.forEach(([tus, v], i) => { if (i === 0) ctx.moveTo(x(tus), yv(v)); else ctx.lineTo(x(tus), yv(v)); });
        ctx.stroke(); ctx.lineWidth = 1;
      });
    }

    // L2 hit rate per kernel group, from an Nsight Compute repeat (a separate run): each launch
    // of a profiled group takes its group's value; launches of unprofiled groups stay blank
    t.rep = rep; t.hitTop = hitTop;
    if (rep) {
      const profiled = t.rows.filter((r) => rep.groups[groupKey(r)] && rep.groups[groupKey(r)].l2_hit_pct != null);
      ctx.fillStyle = css("--ink");
      ctx.fillText("group L2 hit, ncu repeat", 6, hitTop + 10);
      ctx.fillStyle = css("--muted");
      ctx.fillText(`${profiled.length} of ${t.rows.length} launches`, 6, hitTop + 24);
      clipped(() => {
        for (const r of profiled) {
          if (r.start + r.dur < t.t0 || r.start > t.t1) continue;
          ctx.fillStyle = hitColor(rep.groups[groupKey(r)].l2_hit_pct);
          ctx.fillRect(x(r.start), hitTop + 5, Math.max(1, x(r.start + r.dur) - x(r.start) - 0.5), laneH - 10);
        }
      });
    }

    // time axis in ms
    const axisY = hitTop + (rep ? laneH : 0) + 12;
    ctx.fillStyle = css("--muted"); ctx.strokeStyle = css("--grid");
    // a 1, 2 or 5 step that gives at most one tick per ~90 px
    const span = (t.t1 - t.t0) / 1000, most = Math.max(2, Math.floor(plotW / 90));
    const decade = Math.pow(10, Math.floor(Math.log10(span / most)));
    const nice = [1, 2, 5, 10].map((m) => m * decade).find((v) => span / v <= most);
    for (let v = Math.ceil(t.t0 / 1000 / nice) * nice; v <= t.t1 / 1000; v += nice) {
      const px = x(v * 1000);
      ctx.beginPath(); ctx.moveTo(px, top); ctx.lineTo(px, axisY - 6); ctx.stroke();
      ctx.fillText(`${fmt(v, nice < 1 ? 2 : 0)} ms`, px - 14, axisY + 2);
    }
    t.geometry = { left, right, top, laneH, streams, w };
  };
  const timeAt = (px) => { const g = t.geometry; return t.t0 + ((px - g.left) / (g.w - g.left - g.right)) * (t.t1 - t.t0); };
  let dragFrom = null;
  canvas.addEventListener("mousemove", (e) => {
    if (!t.b || !t.geometry) return;
    const g = t.geometry, v = timeAt(e.offsetX);
    const lane = Math.floor((e.offsetY - g.top) / g.laneH);
    const slack = (2 * (t.t1 - t.t0)) / (g.w - g.left - g.right);
    let html = null;
    if (lane >= 0 && lane < g.streams.length) {
      const hit = t.rows.find((r) => r.stream === g.streams[lane] && v >= r.start - slack && v <= r.start + r.dur + slack);
      if (hit) {
        const waves = hit.blocks / (modelSms() * hit.bps);
        html = `<b>${hit.name.short}</b> · ${hit.name.family}<br>${fmt(hit.dur / 1000, 3)} ms at ${fmt(hit.start / 1000, 2)} ms${hit.clock != null ? `, GPU clock ${fmt(hit.clock)} MHz` : ""}<br>L2 hit of this launch: unknown (no counter on this run)<br>grid ${hit.blocks} × block ${hit.threads}, ${fmt(waves, 2)} waves on ${modelSms()} SMs (estimate)${hit.corr != null ? `<br>CUDA correlation ${hit.corr} (profile.sqlite)` : ""}`;
      }
    } else if (lane === g.streams.length || lane === g.streams.length + 1) {
      const own = lane === g.streams.length;
      const hit = t.slices.find((s) => s.owner.tenant0 === own && v >= s.start - slack && v <= s.start + s.dur + slack);
      if (hit) html = `time slice of ${own ? "tenant 0" : "another process"}: ${hit.owner.name} (pid ${hit.owner.pid})<br>${fmt(hit.dur / 1000, 3)} ms at ${fmt(hit.start / 1000, 2)} ms<br>nsys --gpuctxsw: context restore to save`;
    }
    if (!html && t.clock && e.offsetY >= t.clockTop && e.offsetY < t.clockTop + t.clockH) {
      const v = timeAt(e.offsetX), sample = [...t.clock].reverse().find(([tus]) => tus <= v);
      if (sample) html = `GPU clock ${fmt(sample[1])} MHz at ${fmt(v / 1000, 0)} ms<br>${t.b.gpu_clock.source}`;
    }
    if (!html && e.offsetY >= t.smTop && e.offsetY < t.smTop + t.smH) {
      const v = timeAt(e.offsetX), n = t.rows.filter((r) => r.start <= v && v <= r.start + r.dur).reduce((a, r) => a + Math.min(r.blocks, modelSms()), 0);
      html = `SMs busy at ${fmt(v / 1000, 1)} ms: about ${fmt(Math.min(n, modelSms()))} of ${modelSms()} (estimate)<br>each running launch counted as min(blocks, SMs); no per-SM counter was recorded`;
    }
    if (!html && t.sched && e.offsetY >= t.cpuTop && e.offsetY < t.cpuTop + g.laneH) {
      const v = timeAt(e.offsetX), on = t.sched.filter(([tus, dur]) => tus <= v && v <= tus + dur);
      html = `${on.length} tenant 0 thread(s) on a CPU at ${fmt(v / 1000, 1)} ms${on.length ? ` (CPUs ${on.map((r) => r[3]).join(", ")})` : ""}<br>${t.b.os_scheduler.source}`;
    }
    if (!html && t.power && e.offsetY >= t.powerTop && e.offsetY < t.powerTop + t.powerH) {
      const v = timeAt(e.offsetX), s = [...t.power].reverse().find(([tus]) => tus <= v);
      if (s) html = `GPU rail power ${fmt(s[1], 2)} W at ${fmt(v / 1000, 0)} ms<br>harness device sampler (same run, CLOCK_MONOTONIC aligned by nsys session start); device scope`;
    }
    if (!html && t.cmem && e.offsetY >= t.memTop && e.offsetY < t.memTop + t.memH) {
      const v = timeAt(e.offsetX), s = [...t.cmem].reverse().find(([tus]) => tus <= v);
      if (s) html = `CUDA device memory held ${fmt(s[1] / (1024 * 1024), 1)} MiB, pinned host memory ${fmt((s[2] ?? 0) / (1024 * 1024), 1)} MiB at ${fmt(v / 1000, 0)} ms<br>${t.b.cuda_memory.scope}; ${t.b.cuda_memory.source}`;
    }
    if (!html && t.rep && e.offsetY >= t.hitTop && e.offsetY < t.hitTop + g.laneH) {
      const hit = t.rows.find((r) => t.rep.groups[groupKey(r)] && t.rep.groups[groupKey(r)].l2_hit_pct != null && v >= r.start - slack && v <= r.start + r.dur + slack);
      if (hit) html = `<b>${hit.name.short}</b> ${hit.blocks} × ${hit.threads}<br>this launch: L2 hit unknown (no counter recorded on this run)<br>its kernel group in a separate run: ${ncuText(t.rep.groups[groupKey(hit)], t.rep)}`;
    }
    if (!html && t.dram && e.offsetY >= t.dramTop && e.offsetY < t.dramTop + t.dramH) {
      const v = t.dram[Math.floor(timeAt(e.offsetX) / 1000)];
      html = `GPU DRAM read ${v == null ? "unknown" : `${fmt(v, 1)}% of peak`} at ${fmt(timeAt(e.offsetX) / 1000, 0)} ms<br>device-wide, every process; 1 ms mean of nsys SoC samples`;
    }
    if (!html) { t.tip.hidden = true; return; }
    t.tip.replaceChildren(...tipNodes(html));
    t.tip.hidden = false;
    t.tip.style.left = `${Math.min(e.offsetX + 12, canvas.clientWidth - 300)}px`;
    t.tip.style.top = `${e.offsetY + 12}px`;
  });
  canvas.addEventListener("mouseleave", () => { t.tip.hidden = true; });
  canvas.addEventListener("mousedown", (e) => { dragFrom = timeAt(e.offsetX); });
  canvas.addEventListener("mouseup", (e) => {
    if (dragFrom == null) return;
    const to = timeAt(e.offsetX);
    if (Math.abs(to - dragFrom) > (t.t1 - t.t0) / 200) { t.zoom(Math.min(dragFrom, to), Math.max(dragFrom, to)); }
    dragFrom = null;
  });
  canvas.addEventListener("dblclick", () => t.zoom(0, t.end));
  t.zoom = (a, b) => { t.t0 = a; t.t1 = b; t.draw(); if (t.onZoom) t.onZoom(a, b); };
  return t;
}

function legendItems(target, extra = []) {
  target.replaceChildren(...[...FAMILIES.map((f) => [f, familyColor(f)]), ["GPU idle (bubble)", css("--idle")], ["tenant 0 time slice", css("--slice-own")], ["other process's time slice", css("--switched")], ["GPU DRAM read (device)", css("--dram")], ...extra].map(([label, color]) => {
    const s = el("span", { textContent: label }); s.style.setProperty("--swatch", color); return s;
  }));
}

// ---- single capture ------------------------------------------------------------------
const single = makeTimeline($("#timeline"));

async function openBundle(id, frame) {
  bundle = await api.bundle(id);
  bundleId = id;
  markSelected([id]);
  show("bundle");
  renderHeader();
  if (bundle.frames.length) {
    renderTiles();
    renderBreakdown();
    const frames = bundle.frames.map((f) => f.index);
    $("#frame-select").replaceChildren(...frames.map((i) => el("option", { value: i, textContent: i })));
    $("#frame-select").value = frame != null && frames.includes(Number(frame)) ? Number(frame) : frames.length > 1 ? 1 : 0;
    single.set(bundle, Number($("#frame-select").value));
    legendItems($("#legend"), ncuRepeat(bundle) ? [["L2 hit 0% (ncu)", hitColor(0)], ["L2 hit 50%", hitColor(50)], ["L2 hit 100%", hitColor(100)]] : []);
    renderKernels();
    renderNcuMemory();
    renderMemoryPlan();
    $("#waves-note").textContent = `(waves = blocks / (SMs × blocks per SM) on the ${assigned(bundle).sms || bundle.gpu.sms} assigned SMs: an estimate from an occupancy model, not a measurement)`;
  } else {
    clearCharts(); // a trace with no kernels: the warnings above say so
  }
  const entry = library.find((b) => b.id === id);
  $("#notes").value = entry ? entry.notes : "";
  $("#notes").readOnly = !!STATIC;
  $("#save-notes").hidden = !!STATIC;
  $("#notes-status").textContent = STATIC ? "read-only in an exported report" : "";
  setHash({ id, frame: $("#frame-select").value });
}

// Empties every chart: for a bundle with no frames to draw.
function clearCharts() {
  single.b = null;
  for (const target of ["#tiles", "#breakdown", "#frame-select", "#kernels tbody", "#legend"]) $(target).replaceChildren();
  $("#waves-note").textContent = "";
  $("#ncumem").hidden = true;
  $("#memplan").hidden = true;
  const canvas = $("#timeline");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
}

// #19 block map: the ggml allocator's plan of each graph (visualizer.memory_plan), from a
// separate run of the same model, tile and prompt. x is plan order (graph nodes), not time.
const MIB = 1024 * 1024;
const memplan = { plan: null, buffer: null, geometry: null };

function renderMemoryPlan() {
  const mp = bundle.memory_plan;
  $("#memplan").hidden = !mp;
  if (!mp) return;
  $("#memplan-source").textContent = `(from the allocator's own log, in a separate run of the same model, tile and prompt: ${mp.run}. x is ${mp.time_axis}, not time)`;
  const plans = mp.plans;
  const last = Math.max(...plans.map((p) => (p.task == null ? -1 : p.task)));
  // default: the last request's largest language-model graph: the most it ever needs of the
  // reservation (E7); else that request's largest graph
  const peak0 = (p) => (p.buffers[0] ? p.buffers[0].peak : 0);
  const mine = plans.filter((p) => p.task === last).sort((a, b) => peak0(b) - peak0(a));
  const fallback = mine.find((p) => p.graph === "language model") || mine[0] || plans[0];
  $("#memplan-plan").replaceChildren(...plans.map((p) => el("option", { value: p.id, textContent: `${p.id}: ${p.graph} · ${p.context}` })));
  $("#memplan-plan").value = fallback.id;
  const pick = () => {
    memplan.plan = plans[Number($("#memplan-plan").value)];
    const buffers = memplan.plan.buffers;
    const keep = $("#memplan-buffer").value;
    $("#memplan-buffer").replaceChildren(...buffers.map((b, i) => el("option", { value: i, textContent: `${b.type} (reserved ${fmt(b.reserved / MIB, 2)} MiB)` })));
    $("#memplan-buffer").value = keep !== "" && Number(keep) < buffers.length ? keep : 0;
    drawMemoryPlan();
  };
  $("#memplan-plan").onchange = () => { $("#memplan-buffer").value = ""; pick(); };
  $("#memplan-buffer").onchange = drawMemoryPlan;
  $("#memplan-buffer").value = "";
  pick();
}

function heldCurve(blocks, steps) {
  const delta = new Float64Array(steps + 2);
  for (const [, , bytes, t0, t1] of blocks) { delta[t0] += bytes; delta[t1 == null ? steps + 1 : t1] -= bytes; }
  const held = []; let cur = 0;
  for (let t = 0; t <= steps; t++) { cur += delta[t]; held.push(cur); }
  return held;
}

function drawMemoryPlan() {
  const p = memplan.plan, b = p.buffers[Number($("#memplan-buffer").value)];
  memplan.buffer = b;
  const held = heldCurve(b.blocks, p.steps);
  const most = Math.max(0, ...held);
  const kept = b.blocks.filter((x) => x[4] == null);
  const tiles = [
    ["reserved for this buffer", b.reserved / MIB, "MiB", 2, "largest plan so far: what llama.cpp keeps allocated"],
    ["this graph's plan needs", b.peak / MIB, `MiB (${fmt((100 * b.peak) / b.reserved, 0)}% of reserved)`, 2, "the allocator's high-water mark: highest address used"],
    ["held at once, most", most / MIB, "MiB", 2, "sum of live blocks; the gap to the plan's need is fragmentation"],
    ["blocks", b.blocks.length, "", 0, `${kept.length} kept to the end of the graph (inputs, outputs)`],
  ];
  $("#memplan-tiles").replaceChildren(...tiles.map(([label, value, unit, digits, source]) =>
    el("div", { className: "tile", title: source || "" }, [el("div", { className: "label", textContent: label }), el("div", { className: "value", textContent: `${fmt(value, digits)} ${unit}` }), ...(source ? [el("div", { className: "line muted small", textContent: source })] : [])])));

  const canvas = $("#memplan-map"), dpr = window.devicePixelRatio || 1, w = canvas.clientWidth;
  const left = 70, right = 10, top = 8, mapH = 240, gap = 28, heldH = 80, bottom = 26;
  const h = top + mapH + gap + heldH + bottom;
  canvas.style.height = `${h}px`; canvas.width = w * dpr; canvas.height = h * dpr;
  const ctx = canvas.getContext("2d"); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, w, h);
  ctx.font = "12px system-ui"; ctx.textBaseline = "middle";
  const plotW = w - left - right, steps = Math.max(1, p.steps);
  const x = (t) => left + (t / steps) * plotW;
  const yMap = (bytes) => top + mapH - (bytes / b.reserved) * mapH;
  const heldTop = top + mapH + gap;
  const yHeld = (bytes) => heldTop + heldH - (bytes / b.reserved) * heldH;
  // reserved but not used by this graph: everything above the plan's need
  ctx.fillStyle = css("--mem-reserved"); ctx.fillRect(left, yMap(b.reserved), plotW, yMap(b.peak) - yMap(b.reserved));
  // blocks: address range against their lifetime, 1 px surface gap between neighbours
  for (const blk of b.blocks) {
    const [, off, bytes, t0, t1] = blk;
    const x0 = x(t0), x1 = x(t1 == null ? steps : t1);
    const y0 = yMap(off + bytes), y1 = yMap(off);
    ctx.fillStyle = css(t1 == null ? "--mem-kept" : "--mem-block");
    ctx.fillRect(x0, y0, Math.max(1, x1 - x0), Math.max(1, y1 - y0));
    if (x1 - x0 > 3 && y1 - y0 > 3) { ctx.strokeStyle = css("--surface"); ctx.lineWidth = 1; ctx.strokeRect(x0, y0, x1 - x0, y1 - y0); }
  }
  // bytes held, with the plan's need and the reservation as reference lines
  ctx.strokeStyle = css("--grid"); ctx.lineWidth = 1;
  ctx.strokeRect(left, heldTop, plotW, heldH);
  ctx.strokeStyle = css("--ink"); ctx.lineWidth = 2; ctx.beginPath();
  held.forEach((v, t) => { const px = x(t), py = yHeld(v); if (t === 0) ctx.moveTo(px, py); else { ctx.lineTo(px, yHeld(held[t - 1])); ctx.lineTo(px, py); } });
  ctx.stroke();
  ctx.setLineDash([4, 3]); ctx.strokeStyle = css("--muted"); ctx.lineWidth = 1;
  for (const yy of [yMap(b.peak), yHeld(b.peak)]) { ctx.beginPath(); ctx.moveTo(left, yy); ctx.lineTo(left + plotW, yy); ctx.stroke(); }
  ctx.setLineDash([]);
  ctx.fillStyle = css("--muted");
  ctx.fillText(`${fmt(b.reserved / MIB, 1)} MiB`, 4, yMap(b.reserved) + 6);
  ctx.fillText("0", left - 14, yMap(0));
  if (yMap(b.peak) - yMap(b.reserved) > 14) ctx.fillText(`${fmt(b.peak / MIB, 1)} MiB`, 4, yMap(b.peak));
  ctx.fillText("address", 4, top + mapH / 2);
  ctx.fillText("held", 4, heldTop + heldH / 2);
  ctx.fillText(`plan step (graph node order), 0 – ${p.steps}`, left, heldTop + heldH + 14);
  memplan.geometry = { left, plotW, top, mapH, heldTop, heldH, steps, x, held };
  $("#memplan-legend").replaceChildren(...[["--mem-block", "block freed during the graph"], ["--mem-kept", "block kept to the end (inputs, outputs)"], ["--mem-reserved", "reserved, not used by this graph"], ["--ink", "bytes held (lower panel)"]].map(([v, label]) => {
    const item = el("span", { textContent: label }); item.style.setProperty("--swatch", css(v)); return item;
  }));
  const largest = [...b.blocks].sort((a, c) => c[2] - a[2]).slice(0, 12);
  $("#memplan-blocks tbody").replaceChildren(...largest.map(([name, off, bytes, t0, t1]) => el("tr", {}, [
    el("td", { textContent: name }), el("td", { className: "num", textContent: fmt(bytes / MIB, 2) }),
    el("td", { className: "num", textContent: fmt(off / MIB, 2) }), el("td", { className: "num", textContent: t0 }),
    el("td", { className: "num", textContent: t1 == null ? "kept" : t1 })])));
}

$("#memplan-map").addEventListener("mousemove", (e) => {
  const g = memplan.geometry, b = memplan.buffer, tip = $("#memplan-map").parentElement.querySelector(".tooltip");
  if (!g || !b) return;
  const t = ((e.offsetX - g.left) / g.plotW) * g.steps;
  let html = null;
  if (e.offsetY >= g.top && e.offsetY <= g.top + g.mapH && t >= 0) {
    const addr = ((g.top + g.mapH - e.offsetY) / g.mapH) * b.reserved;
    const hit = b.blocks.find(([, off, bytes, t0, t1]) => addr >= off && addr <= off + bytes && t >= t0 - 0.5 && t <= (t1 == null ? g.steps : t1) + 0.5);
    if (hit) html = `<b>${hit[0]}</b><br>${fmt(hit[2] / MIB, 3)} MiB at offset ${fmt(hit[1] / MIB, 2)} MiB<br>allocated at step ${hit[3]}, ${hit[4] == null ? "kept to the end of the graph" : `freed at step ${hit[4]}`}`;
    else if (addr > b.peak) html = `reserved, not used by this graph: ${fmt((b.reserved - b.peak) / MIB, 2)} MiB`;
  } else if (e.offsetY >= g.heldTop && e.offsetY <= g.heldTop + g.heldH && t >= 0) {
    const v = g.held[Math.min(g.held.length - 1, Math.max(0, Math.round(t)))];
    html = `step ${Math.round(t)}: ${fmt(v / MIB, 2)} MiB held (${fmt((100 * v) / b.reserved, 0)}% of reserved)`;
  }
  if (!html) { tip.hidden = true; return; }
  tip.replaceChildren(...tipNodes(html)); tip.hidden = false;
  tip.style.left = `${Math.min(e.offsetX + 12, $("#memplan-map").clientWidth - 300)}px`;
  tip.style.top = `${e.offsetY + 12}px`;
});
$("#memplan-map").addEventListener("mouseleave", () => { $("#memplan-map").parentElement.querySelector(".tooltip").hidden = true; });

function renderHeader() {
  const m = bundle.meta;
  $("#title").textContent = m.name || bundleId;
  const extra = (m.server_args || []).join(" ");
  const d = bundle.deadline;
  $("#subtitle").textContent = `${bundleId} · ${stackText(m)} · ${bundle.gpu.name} · ${smsText(assigned(bundle))} · ${m.tenants || 1} tenant(s), ${m.load || "none"} neighbours, ${m.sharing || "timeslice"} · CUDA trace ${m.cuda_trace || "unknown"} · frames matched by ${(bundle.frame_match || { method: "order" }).method}${d ? ` · D = ${fmt(d.ms)} ms from ${d.origin}` : ""}${extra ? " · " + extra : ""}${m.notes ? " · " + m.notes : ""}`;
  $("#warnings").replaceChildren(...(bundle.warnings || []).map((w) => el("li", { textContent: w })));
}

function renderTiles() {
  const f = steadyOf(bundle), d = bundle.deadline;
  const misses = d ? f.filter((x) => x.client_latency_ms == null || x.client_latency_ms > d.ms).length : null;
  const tiles = [
    ["frame, client side", median(f.map((x) => x.client_latency_ms)), "ms"],
    ["deadline misses", misses, d ? `of ${f.length} at D = ${fmt(d.ms)} ms` : "no deadline recorded", 0],
    ["GPU span", median(f.map((x) => x.gpu_span_ms)), "ms"],
    ["GPU idle inside the frame", median(f.map((x) => x.idle_ms)), "ms", 1],
    ["outside the GPU", median(f.map((x) => x.client_latency_ms - x.gpu_span_ms)), "ms"],
    ["other processes on the GPU", median(f.map((x) => x.others_on_gpu_ms)), bundle.gpu_slices == null ? "(not recorded)" : "ms", 1, "nsys --gpuctxsw, union of other processes' time slices inside the frame"],
    ["kernels per frame", median(f.map((x) => x.kernels)), ""],
    ["SMs assigned", assigned(bundle).sms, `of ${assigned(bundle).of ?? "?"}`, 0, assigned(bundle).source],
  ];
  $("#tiles").replaceChildren(...tiles.map(([label, value, unit, digits, source]) =>
    el("div", { className: "tile", title: source || "" }, [el("div", { className: "label", textContent: label }), el("div", { className: "value", textContent: `${fmt(value, digits || 0)} ${unit}` }), ...(source ? [el("div", { className: "line muted small", textContent: source })] : [])])));
}

function stackedBar(label, parts) {
  const total = parts.reduce((s, p) => s + p.ms, 0);
  const bar = el("div", { className: "bar" }, parts.filter((p) => p.ms > 0).map((p) => {
    const d = el("div", { title: `${p.label}: ${fmt(p.ms, 1)} ms (${fmt((100 * p.ms) / total, 1)}%)` });
    d.style.flex = String(p.ms);
    d.style.background = p.color;
    return d;
  }));
  const legend = el("div", { className: "legend" }, parts.filter((p) => p.ms > 0).map((p) => {
    const s = el("span", { textContent: `${p.label} ${fmt(p.ms)} ms (${fmt((100 * p.ms) / total)}%)` });
    s.style.setProperty("--swatch", p.color);
    return s;
  }));
  return [el("div", { className: "bar-label", textContent: label }), bar, legend];
}

function renderBreakdown() {
  const f = steadyOf(bundle);
  const avg = (get) => f.reduce((s, x) => s + (get(x) || 0), 0) / f.length;
  const streams = Object.keys(f[0].by_stream_ms);
  const streamColors = ["--f-attention", "--f-matmul", "--f-normalization"];
  const byStream = streams.map((s, i) => ({ label: s, ms: avg((x) => x.by_stream_ms[s]), color: css(streamColors[i % 3]) }));
  byStream.push({ label: "GPU idle", ms: avg((x) => x.idle_ms), color: css("--idle") });
  byStream.push({ label: "outside the GPU", ms: avg((x) => x.client_latency_ms - x.gpu_span_ms), color: css("--f-other") });
  const byFamily = FAMILIES.map((fam) => ({ label: fam, ms: avg((x) => x.by_family_ms[fam]), color: familyColor(fam) }));
  $("#breakdown").replaceChildren(
    ...stackedBar("By stream (streams can overlap, so this can exceed the GPU span)", byStream),
    ...stackedBar("By kernel family (kernel time)", byFamily));
}

function renderKernels() {
  const frames = steadyOf(bundle).map((f) => f.index);
  const sms = assigned(bundle).sms || bundle.gpu.sms;
  const k = bundle.kernels, agg = new Map();
  for (let i = 0; i < k.frame.length; i++) {
    if (!frames.includes(k.frame[i])) continue;
    const key = `${k.name[i]}|${k.stream[i]}`;
    const a = agg.get(key) || { name: bundle.names[k.name[i]], stream: k.stream[i], calls: 0, us: 0, blocks: 0, waves: 0 };
    a.calls += 1; a.us += k.dur_us[i]; a.blocks += k.blocks[i]; a.waves += k.blocks[i] / (sms * k.blocks_per_sm[i]);
    agg.set(key, a);
  }
  const frameMs = median(steadyOf(bundle).map((f) => f.gpu_span_ms));
  const rows = [...agg.values()].sort((a, b) => b.us - a.us).slice(0, 20);
  const n = frames.length;
  $("#kernels tbody").replaceChildren(...rows.map((a) => el("tr", {}, [
    el("td", { className: "name", textContent: a.name.short, title: a.name.full }),
    el("td", { textContent: a.name.family }),
    el("td", { textContent: bundle.streams[a.stream] }),
    el("td", { className: "num", textContent: fmt(a.calls / n) }),
    el("td", { className: "num", textContent: fmt(a.us / n / 1000, 1) }),
    el("td", { className: "num", textContent: fmt((100 * a.us) / n / 1000 / frameMs, 1) }),
    el("td", { className: "num", textContent: fmt(a.us / a.calls / 1000, 3) }),
    el("td", { className: "num", textContent: fmt(a.blocks / a.calls) }),
    el("td", { className: "num", textContent: fmt(a.waves / a.calls, 1) }),
    ...ncuCells(a.name.short),
  ])));
}

// Memory per kernel group from the bundle's Nsight Compute repeats, with this capture's time.
function renderNcuMemory() {
  const reps = bundle.ncu_repeats || [];
  $("#ncumem").hidden = !reps.length;
  if (!reps.length) return;
  const rep = ncuRepeat(bundle);
  $("#ncumem-repeat").replaceChildren(...reps.map((r) => el("option", { value: r.repeat, textContent: `${r.repeat} (${r.mode} cache, cell ${r.cell})`, selected: r === rep })));
  $("#ncumem-scope").textContent = `${rep.counter_scope}. Program: ${rep.program}. Clock not locked by ncu (${rep.clock_control}); expected times use the launch's own clock and SMs. Source: ${rep.source}.`;
  const frames = steadyOf(bundle).map((f) => f.index), k = bundle.kernels;
  const spans = new Map(), part = new Map();
  for (let i = 0; i < k.frame.length; i++) {
    if (!frames.includes(k.frame[i])) continue;
    const key = `${bundle.names[k.name[i]].short}|${k.blocks[i]}|${k.threads[i]}`;
    if (!(key in rep.groups)) continue;
    spans.set(key, (spans.get(key) || 0) + k.dur_us[i]);
    part.set(key, bundle.streams[k.stream[i]]);
  }
  const rows = Object.entries(rep.groups).sort((a, b) => (spans.get(b[0]) || 0) - (spans.get(a[0]) || 0));
  $("#ncumem-table tbody").replaceChildren(...rows.map(([key, g]) => {
    const stalls = Object.entries(g.stalls_pct || {}).slice(0, 3).map(([r, v]) => `${r.replaceAll("_", " ")} ${fmt(v)}%`).join(", ");
    const [name, blocks, threads] = key.split("|");
    return el("tr", {}, [
      el("td", { className: "name", textContent: `${name} ${blocks}×${threads}` }),
      el("td", { textContent: part.get(key) || "not in this capture" }),
      el("td", { className: "num", textContent: spans.has(key) ? fmt(spans.get(key) / frames.length / 1000, 1) : "–" }),
      el("td", { className: "num", textContent: fmt(g.time_ms, 3) }),
      el("td", { className: "num", textContent: fmt(g.sms) }),
      el("td", { className: "num", textContent: fmt(g.clock_mhz) }),
      g.expected_ms == null
        ? el("td", { className: "num muted", textContent: "n/a", title: g.expected_why || "" })
        : el("td", { className: "num", textContent: fmt(g.expected_ms, 3) }),
      el("td", { textContent: g.bound || "–" }),
      el("td", { className: "num", textContent: fmt(g.regs) }),
      el("td", { className: "num", textContent: fmt(g.smem_kb, 1) }),
      el("td", { className: "num", textContent: fmt(g.spill_mb, 3) }),
      el("td", { className: "num", textContent: fmt(g.l1_hit_pct, 1) }),
      el("td", { className: "num", textContent: fmt(g.l2_hit_pct, 1), title: g.l2_invalid || "" }),
      el("td", { className: "num", textContent: `${fmt(g.l2_mb, 1)}${g.bytes_scope ? " (device)" : ""}`, title: g.l2_invalid || g.bytes_scope || "" }),
      el("td", { className: "num", textContent: `${fmt(g.miss_mb, 1)}${g.bytes_scope && g.miss_mb != null ? " (device)" : ""}`, title: g.l2_invalid || (g.miss_from_counter ? "counter" : "sectors × (1 − hit rate)") }),
      el("td", { className: "num", textContent: fmt(g.memory_stall_pct, 1) }),
      el("td", { textContent: stalls }),
    ]);
  }));
}
$("#ncumem-repeat").addEventListener("change", (e) => { repeatChoice.set(bundle.meta.name, e.target.value); renderNcuMemory(); single.draw(); });

// Nsight Compute columns, if ncu_top_kernels.sh has been run on this bundle.
function ncuCells(shortName) {
  const n = (bundle.ncu || {})[shortName];
  if (!n) return [el("td", { className: "num muted", textContent: "–" }), el("td", { className: "muted", textContent: "–" })];
  const stalls = Object.entries(n.stalls_pct || {}).slice(0, 3).map(([reason, pct]) => `${reason.replaceAll("_", " ")} ${fmt(pct)}%`).join(", ");
  const detail = `ncu, ${n.launches} launch(es) at ${fmt(n.clock_mhz)} MHz: ${fmt(n.time_us / 1000, 2)} ms, occupancy ${fmt(n.occupancy_pct)}%, issue active ${fmt(n.issue_active_pct)}%, tensor pipe ${fmt(n.tensor_hmma_pct)}%, L2 hit ${fmt(n.l2_hit_pct)}%`;
  return [el("td", { className: "num", textContent: fmt(n.sm_pct), title: detail }), el("td", { textContent: stalls, title: detail })];
}

$("#frame-select").addEventListener("change", () => { single.set(bundle, Number($("#frame-select").value)); setHash({ id: bundleId, frame: $("#frame-select").value }); });
$("#save-notes").addEventListener("click", async () => {
  const res = await fetch(`api/bundles/${bundleId}/notes`, { method: "PUT", body: $("#notes").value });
  $("#notes-status").textContent = res.ok ? "saved" : "could not save";
  loadLibrary();
});

// ---- compare two captures -------------------------------------------------------------
const tlA = makeTimeline($("#cmp-a-timeline"));
const tlB = makeTimeline($("#cmp-b-timeline"));
// one time scale: zooming either timeline zooms both
tlA.onZoom = (a, b) => { tlB.t0 = a; tlB.t1 = b; tlB.draw(); };
tlB.onZoom = (a, b) => { tlA.t0 = a; tlA.t1 = b; tlA.draw(); };

const METRIC_LABEL = {
  frame_ms: ["frame time, client side", "ms", 1], gpu_span_ms: ["GPU span", "ms", 1], busy_ms: ["GPU busy (union of kernels)", "ms", 1],
  idle_ms: ["GPU idle gaps inside the span", "ms", 1], outside_gpu_ms: ["outside the GPU", "ms", 1],
  tenant0_on_gpu_ms: ["tenant 0 holding the GPU (time-slicing)", "ms", 1], others_on_gpu_ms: ["other processes on the GPU", "ms", 1], gpu_slices_tenant0: ["tenant 0 time slices", "", 0],
  kernels: ["kernel launches", "", 0], memcpy_mb: ["memory copies", "MB", 2],
};

async function openCompare(a, b, kernel, frame) {
  const result = await api.compare(a, b);
  if (!result) { alert("Could not compare these captures."); return; }
  const [ba, bb] = await Promise.all([api.bundle(a), api.bundle(b)]);
  cmp = { ids: [a, b], a: ba, b: bb, result, kernel: kernel || null };
  markSelected([a, b]);
  show("compare");
  $("#cmp-a-name").textContent = result.a.name;
  $("#cmp-b-name").textContent = result.b.name;
  $("#cmp-warnings").replaceChildren(...result.warnings.map((w) => el("li", { textContent: w })));
  $("#cmp-settings tbody").replaceChildren(...result.settings.map((s) => el("tr", { className: s.differs ? "differs" : "" }, [
    el("td", { textContent: s.setting }), el("td", { textContent: s.a ?? "unknown" }), el("td", { textContent: s.b ?? "unknown" }),
  ])));
  const d = result.a.deadline || result.b.deadline;
  $("#cmp-deadline").value = d ? d.ms : "";
  $("#cmp-deadline-origin").textContent = d ? `from ${d.origin}; change D to re-check the stored answers` : "no deadline recorded: enter one";
  renderDeadline();
  $("#cmp-frame tbody").replaceChildren(...result.frame.map((r) => {
    const [label, unit, digits] = METRIC_LABEL[r.metric] || [r.metric, "", 1];
    return el("tr", {}, [
      el("td", { textContent: `${label}${unit ? ` (${unit})` : ""}` }),
      el("td", { className: "num", textContent: fmt(r.a, digits) }), el("td", { className: "num", textContent: fmt(r.b, digits) }),
      el("td", { className: "num", textContent: signed(r.delta, digits) }),
      el("td", { className: "muted small", textContent: `${r.source} · ${r.scope}` }),
    ]);
  }));
  const maxFam = Math.max(...result.families.map((r) => Math.abs(r.delta || 0)), 1e-9);
  $("#cmp-families tbody").replaceChildren(...result.families.map((r) => el("tr", {}, [
    el("td", { textContent: r.family }),
    el("td", { className: "num", textContent: fmt(r.a, 1) }), el("td", { className: "num", textContent: fmt(r.b, 1) }),
    el("td", { className: "num", textContent: signed(r.delta, 1) }),
    el("td", { className: "delta-cell" }, [deltaBar(r.delta, maxFam)]),
  ])));
  renderKernelGroups();
  for (const [side, b, tl] of [["a", ba, tlA], ["b", bb, tlB]]) {
    const frames = b.frames.map((f) => f.index);
    const want = frame != null && frames.includes(Number(frame)) ? Number(frame) : frames.length > 1 ? 1 : 0;
    $(`#cmp-${side}-frame`).replaceChildren(...frames.map((i) => el("option", { value: i, textContent: `${i} (${fmt(b.frames[i].client_latency_ms)} ms)` })));
    $(`#cmp-${side}-frame`).value = want;
    $(`#cmp-${side}-sms`).textContent = `${b.meta.name}: ${smsText(assigned(b))}`;
    tl.highlight = cmp.kernel;
  }
  drawCompareTimelines();
  legendItems($("#cmp-legend"), [["selected kernel group (outline)", css("--ink")]]);
  if (cmp.kernel) selectKernel(cmp.kernel, false);
  setCompareHash();
}

function setCompareHash() {
  setHash({ compare: cmp.ids.join(","), kernel: cmp.kernel, frame: $("#cmp-a-frame").value });
}

function drawCompareTimelines() {
  const fa = Number($("#cmp-a-frame").value), fb = Number($("#cmp-b-frame").value);
  const endOf = (b, f) => Math.max(...frameKernels(b, f).map((r) => r.start + r.dur));
  const end = Math.max(endOf(cmp.a, fa), endOf(cmp.b, fb));
  tlA.set(cmp.a, fa, end);
  tlB.set(cmp.b, fb, end);
}

function deltaBar(delta, max) {
  // diverging: B slower to the right (warm), B faster to the left (cool); text carries the sign too
  const wrap = el("div", { className: "delta-bar" });
  if (delta == null) return wrap;
  const part = el("div");
  const share = Math.min(1, Math.abs(delta) / max) * 50;
  part.style.width = `${share}%`;
  part.style.left = delta >= 0 ? "50%" : `${50 - share}%`;
  part.style.background = css(delta >= 0 ? "--slower" : "--faster");
  part.title = delta >= 0 ? "B slower" : "B faster";
  wrap.append(part);
  return wrap;
}

function renderDeadline() {
  const D = Number($("#cmp-deadline").value) || null;
  const tiles = [];
  const strip = [];
  for (const [side, s] of [["A", cmp.result.a], ["B", cmp.result.b]]) {
    const used = s.frames_used.map((i) => cmp[side.toLowerCase()].frames[i].client_latency_ms);
    const misses = D ? used.filter((x) => x == null || x > D).length : null;
    tiles.push(el("div", { className: `tile side-${side.toLowerCase()}-tile` }, [
      el("div", { className: "label", textContent: `${side}: ${s.name}` }),
      el("div", { className: "value", textContent: `${fmt(median(used))} ms` }),
      el("div", { className: "line small", textContent: D ? `${misses} of ${used.length} frames miss D = ${fmt(D, D % 1 ? 1 : 0)} ms (late or unanswered)` : "no deadline" }),
    ]));
    strip.push(el("div", { className: "frame-strip" }, [
      el("span", { className: `side-${side.toLowerCase()}`, textContent: side }),
      ...s.frames_used.map((i) => {
        const x = cmp[side.toLowerCase()].frames[i].client_latency_ms;
        const miss = D && (x == null || x > D);
        // one decimal: a frame 0.4 ms over D must not read as equal to it
        return el("span", { className: `frame-chip ${miss ? "miss" : "hit"}`, textContent: `#${i} ${x == null ? "no answer" : `${fmt(x, 1)} ms`}${D ? (miss ? " ✗ miss" : " ✓ hit") : ""}` });
      }),
    ]));
  }
  $("#cmp-deadline-tiles").replaceChildren(...tiles);
  $("#cmp-frames").replaceChildren(...strip);
}

function renderKernelGroups() {
  const threshold = Number($("#cmp-threshold").value) || 0;
  const rows = cmp.result.kernels;
  // the selected group stays listed whatever the threshold
  const shown = rows.filter((r) => r.key === cmp.kernel || (r.delta_ms == null ? Math.max(r.a?.ms_per_frame || 0, r.b?.ms_per_frame || 0) >= threshold : Math.abs(r.delta_ms) >= threshold));
  $("#cmp-hidden").textContent = `${rows.length - shown.length} of ${rows.length} groups hidden`;
  $("#cmp-kernels tbody").replaceChildren(...shown.map((r) => {
    const tr = el("tr", { className: `clickable${r.key === cmp.kernel ? " selected" : ""}`, dataset: { key: r.key } }, [
      el("td", { className: "name", textContent: r.name, title: r.key }),
      el("td", { className: "num", textContent: `${r.blocks} × ${r.threads}` }),
      el("td", { textContent: r.family }),
      el("td", { className: "num", textContent: r.a ? fmt(r.a.ms_per_frame, 2) : "absent" }),
      el("td", { className: "num", textContent: r.b ? fmt(r.b.ms_per_frame, 2) : "absent" }),
      el("td", { className: "num", textContent: signed(r.delta_ms, 2) }),
      el("td", { className: "num", textContent: `${r.a ? fmt(r.a.launches_per_frame, 1) : "–"} · ${r.b ? fmt(r.b.launches_per_frame, 1) : "–"}` }),
      el("td", { className: "num", title: "time-slicing: the part of the kernel time when tenant 0's context held the GPU; MPS: tenant 0 always has its own SMs", textContent: `${onGpu(r.a)} · ${onGpu(r.b)}` }),
    ]);
    tr.onclick = () => selectKernel(r.key, true);
    return tr;
  }));
}

// time-slicing: kernel time while tenant 0 held the GPU; MPS or no trace: not applicable
function onGpu(g) { return !g ? "–" : g.on_gpu_ms_per_frame == null ? "n/a" : fmt(g.on_gpu_ms_per_frame, 1); }

function memoryText(m) {
  if (!m) return "absent from this capture";
  const l2 = m.l2_hit.value != null ? `L2 hit ${fmt(m.l2_hit.value, 1)}% (${m.l2_hit.scope}; ${m.l2_hit.source})` : `L2 hit unknown: ${m.l2_hit.why}`;
  const dram = m.dram.map((d) => (d.value != null ? `${d.metric}: ${fmt(d.value, 1)}${d.unit && d.unit.startsWith("%") ? "% of peak" : ""} (${d.scope}; ${d.samples} samples${d.frames ? `, frames ${d.frames.join(", ")} of ${d.frames_used.join(", ")}` : ""})` : `${d.metric || "DRAM"} unknown: ${d.why}`)).join("\n");
  return [l2, dram];
}

function clockText(c) {
  if (!c) return "unknown: no clock samples in this capture (gpu_clock.csv, from 2026-12-19)";
  return `median ${fmt(c.median_mhz)} MHz, lowest ${fmt(c.min_mhz)} MHz; ${c.below_1386} of ${c.launches} launches below 1,386 MHz (${c.source})`;
}

function selectKernel(key, updateHash) {
  cmp.kernel = key;
  const r = cmp.result.kernels.find((x) => x.key === key);
  if (!r) return;
  renderKernelGroups();
  $("#cmp-kernel-detail").hidden = false;
  $("#cmp-kernel-title").textContent = `${r.name} at grid ${r.blocks} × block ${r.threads}`;
  const ma = memoryText(r.memory.a), mb = memoryText(r.memory.b);
  const ev = (g, b) => (g ? `frame ${g.example.frame}, CUDA correlation ${g.example.corr ?? "not in this bundle format"} (${b.meta.name}, profile.sqlite)` : "absent");
  const rows = [
    ["ms per frame (union, median)", r.a ? fmt(r.a.ms_per_frame, 3) : "absent", r.b ? fmt(r.b.ms_per_frame, 3) : "absent"],
    ["of which tenant 0 held the GPU (ms per frame)", r.a ? onGpu(r.a) : "absent", r.b ? onGpu(r.b) : "absent"],
    ["mean launch (ms)", r.a ? fmt(r.a.mean_launch_ms, 4) : "absent", r.b ? fmt(r.b.mean_launch_ms, 4) : "absent"],
    ["launches per frame", r.a ? fmt(r.a.launches_per_frame, 2) : "absent", r.b ? fmt(r.b.launches_per_frame, 2) : "absent"],
    ["GPU clock at launch", clockText(r.clock && r.clock.a), clockText(r.clock && r.clock.b)],
    ["L2 (Nsight Compute)", Array.isArray(ma) ? ma[0] : ma, Array.isArray(mb) ? mb[0] : mb],
    ["DRAM (SoC metrics)", Array.isArray(ma) ? ma[1] : ma, Array.isArray(mb) ? mb[1] : mb],
    ["evidence row", ev(r.a, cmp.a), ev(r.b, cmp.b)],
    ["L2 hit of the evidence launch", r.a ? "unknown: no counter recorded on this run (the L2 row above is the group's, from a separate run)" : "absent", r.b ? "unknown: no counter recorded on this run (the L2 row above is the group's, from a separate run)" : "absent"],
  ];
  $("#cmp-kernel-table tbody").replaceChildren(...rows.map((cells) => el("tr", {}, cells.map((c, i) => el(i ? "td" : "th", { textContent: c, className: i ? "small" : "" })))));
  tlA.highlight = key; tlB.highlight = key; tlA.draw(); tlB.draw();
  if (updateHash) setCompareHash();
}

$("#compare-button").addEventListener("click", () => { const [a, b] = ticked(); openCompare(a, b); });
$("#swap").addEventListener("click", () => openCompare(cmp.ids[1], cmp.ids[0], cmp.kernel));
$("#cmp-deadline").addEventListener("input", renderDeadline);
$("#cmp-threshold").addEventListener("input", renderKernelGroups);
$("#cmp-a-frame").addEventListener("change", () => { drawCompareTimelines(); setCompareHash(); });
$("#cmp-b-frame").addEventListener("change", drawCompareTimelines);
$("#cmp-export").addEventListener("click", () => {
  const D = Number($("#cmp-deadline").value) || null;
  const payload = { exported: new Date().toISOString(), link: location.href, captures: cmp.ids, deadline_ms_shown: D, selected_kernel: cmp.kernel, ...cmp.result };
  const a = el("a", { href: URL.createObjectURL(new Blob([JSON.stringify(payload, null, 1)], { type: "application/json" })), download: `compare-${cmp.ids.join("-vs-")}.json` });
  a.click();
});

window.addEventListener("resize", () => { if (!$("#bundle").hidden) single.draw(); if (!$("#compare").hidden) { tlA.draw(); tlB.draw(); } });

// ---- start: open whatever the URL names, and follow links pasted into the address bar --------
// (setHash uses history.replaceState, which fires no hashchange, so this follows only real navigation)
function route() {
  const h = parseHash();
  if (h.compare) {
    const [a, b] = h.compare.split(",");
    if (library.some((x) => x.id === a) && library.some((x) => x.id === b)) openCompare(a, b, h.kernel, h.frame);
  } else if (h.id && library.some((x) => x.id === h.id)) {
    openBundle(h.id, h.frame);
  }
}
window.addEventListener("hashchange", route);
loadLibrary().then(route);
