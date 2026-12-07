/* nerd web UI prototype, v6: Process (Mut. count · Group fit · Series fit) | Interpret, with status markers in the sidebar (see ../ui-plan-v6.md).
 * See ../ui-design-v2.md for what changed from v1 and why.
 * Plain JS, no build; reuses v1's fixtures, charts, first run, Home, Settings and Lab browser. */
"use strict";
const F = window.FIX;
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* ---------------- data indices ---------------- */
const PROJECT = F.inputs.project;
const people = Object.fromEntries(F.lab.registry.people.map((p) => [p.id, p]));
const byNetid = Object.fromEntries(F.lab.registry.people.map((p) => [p.netid, p]));
const construct = F.lab.registry.constructs[0];
const buffers = Object.fromEntries(F.lab.registry.buffers.map((b) => [b.id, b]));
const probes = Object.fromEntries(F.lab.registry.probes.map((b) => [b.id, b]));
const samples = Object.fromEntries(F.inputs.samples.map((s) => [s.id, s]));
const groups = F.inputs.reaction_groups;
const groupById = Object.fromEntries(groups.map((g) => [g.id, g]));
const groupByLabel = Object.fromEntries(groups.map((g) => [g.label, g]));
const results = F.results.results.concat(F.nmr.results);
const resById = Object.fromEntries(results.map((r) => [r.id, r]));
const runs = Object.fromEntries(F.inputs.sequencing_runs.map((r) => [r.id, r]));
const tasks = F.tasks.tasks.slice();
const nmrRx = F.nmr.nmr_reactions;
const STEPS = ["mut_count", "timecourse", "tempgrad", "nmr_kinetic_fit"];
const PCOL = { ppl_ekc: "#5b3fd6", ppl_smf: "#0b8a6a", ppl_jdl: "#c2562b" };
const state = { me: "ppl_ekc", theme: "light", compare: [], firstRunDone: true };
const resultsFor = (subjectId, step) =>
  results.filter((r) => r.subject.id === subjectId && (!step || r.step === step)).sort((a, b) => b.created_at.localeCompare(a.created_at));
const latest = (subjectId, step) => resultsFor(subjectId, step)[0];
const isOwner = () => F.inputs.owner === state.me;

/* ---------------- formatting ---------------- */
const fmtTime = (s) => (s < 120 ? `${s} s` : s < 7200 ? `${(s / 60).toFixed(0)} min` : `${(s / 3600).toFixed(1)} h`);
const fmtConc = (m) => (m >= 1e-3 ? `${+(m * 1e3).toPrecision(3)} mM` : `${+(m * 1e6).toPrecision(3)} µM`);
const fmtK = (k) => `${k.toExponential(2)} s⁻¹`;
const ago = (iso) => {
  const d = (Date.parse("2024-11-30T22:30:00Z") - Date.parse(iso)) / 60000;
  return d < 1 ? "just now" : d < 60 ? `${Math.round(d)} min ago` : d < 1440 ? `${Math.round(d / 60)} h ago` : `${Math.round(d / 1440)} d ago`;
};
const person = (id, withName = false) => {
  const p = people[id] || { netid: id, name: id };
  return `<span class="person"><span class="avatar" style="background:${PCOL[id] || "#888"}">${esc(p.netid.slice(0, 2))}</span>${withName ? esc(p.name) : esc(p.netid)}</span>`;
};
const QC = {
  completed: ["ok", "✓", "completed"], completed_with_warnings: ["warn", "!", "warnings"], partial_success: ["partial", "◐", "partial"],
  failed: ["fail", "✕", "failed"], failed_qc: ["fail", "✕", "failed QC"], running: ["running", "", "running"], queued: ["queued", "", "queued"],
  awaiting: ["queued", "", "awaiting collection"], notrun: ["notrun", "", "not run"],
};
const st = (s, label) => { const [c, g, l] = QC[s] || QC.notrun; return `<span class="st ${c}"><i>${g}</i>${esc(label ?? l)}</span>`; };
const dotCls = (s) => ({ completed: "ok", completed_with_warnings: "warn", failed: "fail", running: "running" }[s] || "");
const flag = (r) => {
  const mine = r.owner === state.me, cls = r.pick === "picked" ? "picked" : r.pick === "rejected" ? "rejected" : "";
  const glyph = r.pick === "rejected" ? "✕" : "⚑";
  const title = mine ? "P pick · X reject · U unmark" : `Only ${people[r.owner].netid} can mark this result`;
  return `<span class="flag ${cls} ${mine ? "" : "locked"}" title="${title}" data-act="cyclepick" data-id="${r.id}">${glyph}</span>`;
};
const vlabel = (r) => `${people[r.owner].netid} v${r.version}`;
/* ---------------- router: the URL is the state ---------------- */
function parse() {
  const [path, q = ""] = location.hash.replace(/^#/, "").split("?");
  return { parts: path.split("/").filter(Boolean), q: Object.fromEntries(new URLSearchParams(q)) };
}
function go(path, q = {}) {
  const qs = new URLSearchParams(Object.entries(q).filter(([, v]) => v !== undefined && v !== null && v !== "")).toString();
  location.hash = path + (qs ? "?" + qs : "");
}
function setQ(patch) { const { parts, q } = parse(); go("/" + parts.join("/"), { ...q, ...patch }); }
window.addEventListener("hashchange", () => { state.vmenu = false; render(); });

/* ---------------- 5.1 first run ---------------- */
function viewSetup(q) {
  const s = +(q.s || 1);
  const steps = ["Who you are", "Join the lab", "Quest connection", "Done"];
  const body = {
    1: `<h2>Who you are</h2><p class="muted">Your name and NetID mark every result you make.</p>
        <div class="col"><label class="f"><span>Name</span><input class="input" value="E. K. C."></label>
        <label class="f"><span>NetID</span><input class="input mono" value="ekc"></label></div>`,
    2: `<h2>Join the lab</h2><p class="muted">Pick the lab folder in Dropbox. Joining brings the lab's settings and registry.</p>
        <div class="row"><input class="input grow mono" value="~/LucksLab Dropbox/nerd-lab"><button class="btn">Choose folder…</button></div>
        <div class="card" style="margin-top:12px;background:var(--surface-2)"><h3>LucksLab brings</h3>
        <table class="t"><tr><td class="muted">Quest account</td><td class="mono">p31234 · partition <b>short</b></td></tr>
        <tr><td class="muted">ShapeMapper defaults</td><td class="mono">v2.2 · min_depth 5000 · dms_mode</td></tr>
        <tr><td class="muted">QC thresholds</td><td>median depth ≥ 5,000 · median R² ≥ 0.8</td></tr>
        <tr><td class="muted">Registry</td><td>${F.lab.registry.constructs.length} construct · ${F.lab.registry.buffers.length} buffers · ${F.lab.registry.additives.length} additives · ${F.lab.registry.probes.length} probes · ${F.lab.registry.people.length} people</td></tr></table></div>`,
    3: `<h2>Quest connection</h2><p class="muted">Heavy steps (ShapeMapper) run on Quest over SSH. You can skip this and do it later in Settings.</p>
        <label class="f"><span>SSH alias <span class="faint">found in ~/.ssh/config</span></span><select class="input mono"><option>quest</option><option>+ add an alias…</option></select></label>
        <div class="row" style="margin-top:10px"><button class="btn" data-act="sshtest">Test connection</button><span id="sshres" class="muted">not tested</span></div>
        <div id="sshhelp"></div>
        <label class="f" style="margin-top:10px"><span>Scratch folder</span><input class="input mono" value="/scratch/ekc/nerd"></label>`,
    4: `<h2>You're set</h2><p class="muted">nerd is ready. Everything here can be changed later in Settings, and each value shows where it comes from.</p>
        <div class="notice">CLI equivalent: <span class="mono">nerd setup · nerd lab join PATH · nerd executor add quest</span></div>`,
  }[s];
  return `<div style="max-width:620px;margin:40px auto">
    <div class="row" style="gap:6px;margin-bottom:20px">${steps.map((t, i) => `<span class="tag ${i + 1 === s ? "accent" : ""}">${i + 1 < s ? "✓" : i + 1} ${t}</span>`).join("")}</div>
    <div class="card" style="padding:28px">${body}
    <div class="row between" style="margin-top:24px">
      ${s > 1 ? `<a class="btn ghost" href="#/setup?s=${s - 1}">Back</a>` : "<span></span>"}
      <span class="row">${s === 3 ? `<a class="btn ghost" href="#/setup?s=4">Skip for now</a>` : ""}
      ${s < 4 ? `<a class="btn primary" href="#/setup?s=${s + 1}">Continue</a>` : `<button class="btn primary" data-act="finishsetup">Open nerd</button>`}</span>
    </div></div></div>`;
}

/* ---------------- 5.2 home ---------------- */
function viewHome() {
  const ps = F.projects.projects;
  return `<div class="row between" style="margin-bottom:20px"><div><h1>Experiments</h1><div class="muted">An experiment is a folder. Open one to work in it.</div></div>
    <div class="row"><button class="btn" data-act="openfolder">Open folder…</button><button class="btn primary" data-act="newexp">New experiment</button></div></div>
    <div style="display:grid;grid-template-columns:1fr 320px;gap:24px">
    <div class="col">${ps.map((p) => `<a class="pcard" href="#/p/${p.id}/">
        <div><div class="row"><b style="font-size:15px">${esc(p.name)}</b>${p.owner === state.me ? `<span class="tag">owner</span>` : `<span class="tag">collaborator</span>`}</div>
        <div>${esc(p.title)}</div><div class="faint mono" style="font-size:11px">${esc(p.path)}</div></div>
        <div style="text-align:right" class="col"><span>${person(p.owner)}</span><span class="faint">${ago(p.last_activity)}</span></div>
        <div class="row muted" style="grid-column:1/-1;gap:16px">
          ${p.counts.samples ? `<span>${p.counts.samples} samples</span>` : ""}${p.counts.reaction_groups ? `<span>${p.counts.reaction_groups} reaction groups</span>` : ""}${p.counts.nmr_reactions ? `<span>${p.counts.nmr_reactions} NMR reactions</span>` : ""}<span>${p.counts.results} results</span>
          <span class="grow"></span>${p.running_tasks ? st("running", p.running_tasks + " task running") : ""}${p.picked_not_saved ? `<span class="tag accent">⚑ ${p.picked_not_saved} picked, not saved to lab</span>` : ""}</div></a>`).join("")}
    </div>
    <div class="col">
      <div class="card"><h3>Lab</h3><div class="muted">LucksLab · ~/LucksLab Dropbox/nerd-lab</div>
        <div class="row" style="margin-top:10px"><a class="btn" href="#/lab?tab=saved">Saved results</a><a class="btn" href="#/lab?tab=registry">Registry</a></div></div>
      <div class="card"><h3>Empty state</h3><div class="muted" style="font-size:12px">With no experiments yet, this list becomes:</div>
        <div class="empty" style="padding:20px;margin-top:8px"><div class="big">📁</div>No experiments on this computer yet.<br><span class="faint">Open a project folder someone shared, or start a new one.</span></div></div>
      <div class="card"><h3>Before first run</h3><a href="#/setup" data-act="resetsetup">See the first-run screens</a></div>
    </div></div>`;
}

function viewOtherProject(id) {
  const p = F.projects.projects.find((x) => x.id === id);
  return `<h1>${esc(id)}</h1><div class="muted">${esc(p?.title)}</div><br>
    <div class="notice lock">Only ${esc(people[p?.owner]?.netid)} can change inputs in this experiment. You can run steps and review results.</div><br>
    <div class="empty"><div class="big">∅</div>The prototype has example data only for <a href="#/p/${PROJECT}/">${PROJECT}</a>.<br><span class="faint">This frame doubles as the "project folder not readable" error state:</span><br><br>
    <div class="notice fail" style="display:inline-flex">Can't read <span class="mono">${esc(p?.path)}/.nerd/nerd.sqlite</span>: Dropbox has not finished syncing this folder. <button class="btn sm">Retry</button></div></div>`;
}

const subjectName = (r) => r.subject.kind === "sample" ? samples[r.subject.id].name : r.subject.kind === "reaction_group" ? groupById[r.subject.id].label : r.subject.kind === "series" ? r.subject.id.replace(/\|/g, " · ") : `NMR ${r.subject.id.slice(-6)}`;
/* ---------------- chart helpers (spec: ../ui-design.md §6) ---------------- */
const scale = (d0, d1, r0, r1) => { const f = (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0); f.inv = (p) => d0 + ((p - r0) / (r1 - r0)) * (d1 - d0); return f; };
function nice(d0, d1, n = 5) {
  const span = d1 - d0 || 1, step0 = Math.pow(10, Math.floor(Math.log10(span / n))), err = (n * step0) / span;
  const step = step0 * (err <= 0.15 ? 10 : err <= 0.35 ? 5 : err <= 0.75 ? 2 : 1);
  const out = []; for (let v = Math.ceil(d0 / step) * step; v <= d1 + 1e-12; v += step) out.push(+v.toPrecision(12)); return out;
}
const tipAttr = (html) => `data-tip="${esc(html)}"`;
function yAxis(ys, ticks, x0, x1, fmt = (v) => v, title = "") {
  return ticks.map((t) => `<line class="gl" x1="${x0}" x2="${x1}" y1="${ys(t)}" y2="${ys(t)}"/><text x="${x0 - 6}" y="${ys(t) + 4}" text-anchor="end" class="tabnum">${fmt(t)}</text>`).join("")
    + (title ? `<text transform="translate(12,${(ys(ticks[0]) + ys(ticks[ticks.length - 1])) / 2}) rotate(-90)" text-anchor="middle">${title}</text>` : "");
}
function plotFrame(id, title, sub, body, extra = "") {
  return `<div class="plot" id="plot-${id}"><header><h3>${title}</h3><span class="sub">${sub}</span>${extra}
    <span class="tools" title="Copy or save this plot"><button class="btn ghost sm" data-act="copy" data-what="data (CSV)">Copy data</button><button class="btn ghost sm" data-act="copy" data-what="SQL">SQL</button><button class="btn ghost sm" data-act="copy" data-what="Python">Python</button><button class="btn ghost sm" data-act="copy" data-what="image">Save image</button></span></header>${body}</div>`;
}
const ntColor = (b) => `var(--nt-${b === "T" ? "U" : b})`;
const ntName = (b) => (b === "T" ? "U" : b);

/* reactivity along the sequence (mut_count) */
function plotReactivity(r, q, untreated, cmpR) {
  const p = r.payload.reactivity, hide = new Set((q.hide || "").split(",").filter(Boolean)), zoom = +(q.zoom || 1);
  const n = p.site.length, bw = 9 * zoom, gap = Math.max(1, Math.round(bw * 0.18)), W = 60 + n * bw + 20, H = 260, top = 14, bot = H - 44;
  const diff = cmpR && q.cmpmode === "diff";
  const vals = diff ? p.modrate.map((v, i) => v - cmpR.payload.reactivity.modrate[i]) : p.modrate;
  const max = Math.max(...vals.map(Math.abs), ...(untreated ? untreated.payload.reactivity.modrate : [0]), ...(cmpR && !diff ? cmpR.payload.reactivity.modrate : [0])) * 1.08;
  const ys = diff ? scale(-max, max, bot, top) : scale(0, max, bot, top), base = ys(0);
  const ticks = diff ? nice(-max, max, 4) : nice(0, max, 4);
  let bars = "";
  p.site.forEach((site, i) => {
    const b = p.base[i], x = 60 + i * bw, v = vals[i], dim = hide.has(ntName(b));
    const y = v >= 0 ? ys(v) : base, h = Math.abs(ys(v) - base);
    const tip = `<b>${ntName(b)}${site}</b><br>${diff ? "difference" : "reactivity"} ${v.toFixed(4)}<br>depth ${p.depth[i].toLocaleString()}${untreated ? `<br>untreated ${untreated.payload.reactivity.modrate[i].toFixed(4)}` : ""}${cmpR ? `<br>${vlabel(cmpR)}: ${cmpR.payload.reactivity.modrate[i].toFixed(4)}` : ""}`;
    const fill = diff ? (v >= 0 ? "var(--s1)" : "var(--fail)") : cmpR ? "var(--s1)" : ntColor(b);
    const rw = cmpR && !diff ? (bw - gap) / 2 : bw - gap;
    bars += `<g ${tipAttr(tip)}><rect x="${x}" y="${top}" width="${bw}" height="${bot - top}" fill="transparent"/>${dim ? "" : `<path d="M${x},${base} v${v >= 0 ? -Math.max(h - 2, 0) : Math.max(h - 2, 0)} q0,${v >= 0 ? -2 : 2} 2,${v >= 0 ? -2 : 2} h${rw - 4} q2,0 2,${v >= 0 ? 2 : -2} v${v >= 0 ? Math.max(h - 2, 0) : -Math.max(h - 2, 0)} z" fill="${fill}"/>`}`;
    if (cmpR && !diff && !dim) { const v2 = cmpR.payload.reactivity.modrate[i], h2 = base - ys(v2); bars += `<rect x="${x + rw}" y="${ys(v2)}" width="${rw}" height="${Math.max(h2, 0)}" rx="1.5" fill="var(--s2)"/>`; }
    if (untreated && !cmpR && !dim) { const u = untreated.payload.reactivity.modrate[i]; bars += `<line x1="${x - 1}" x2="${x + bw - gap + 1}" y1="${ys(u)}" y2="${ys(u)}" stroke="var(--ink)" stroke-width="2"/>`; }
    bars += `</g>`;
    if (zoom >= 2 || i % 1 === 0) bars += `<text x="${x + (bw - gap) / 2}" y="${bot + 13}" text-anchor="middle" style="font:${zoom >= 2 ? 11 : 8}px var(--mono);fill:${ntColor(b)}">${ntName(b)}</text>`;
    if (site % 10 === 0 || site === 1) bars += `<text x="${x + (bw - gap) / 2}" y="${bot + 28}" text-anchor="middle" class="tabnum">${site}</text>`;
  });
  const regionX = 60 + p.site.indexOf(1) * bw;
  const svg = `<svg width="${W}" height="${H}">${yAxis(ys, ticks, 56, W - 10, (v) => v.toFixed(2))}<line class="ax" x1="56" x2="${W - 10}" y1="${base}" y2="${base}"/>
    <line x1="${regionX - 2}" x2="${regionX - 2}" y1="${top}" y2="${bot + 30}" stroke="var(--line-2)" stroke-dasharray="3 3"/><text x="${regionX + 2}" y="${top + 8}">site 1 · ${construct.disp_name}</text>${bars}</svg>`;
  const legend = cmpR ? (diff ? `<span style="--c:var(--s1)">${vlabel(r)} higher</span><span style="--c:var(--fail)">${vlabel(cmpR)} higher</span>` : `<span style="--c:var(--s1)">${vlabel(r)}</span><span style="--c:var(--s2)">${vlabel(cmpR)}</span>`)
    : ["A", "C", "G", "U"].map((b) => `<span style="--c:var(--nt-${b})" class="${hide.has(b) ? "off" : ""}" data-act="togglebase" data-b="${b}" title="Click to show or hide ${b}">${b}</span>`).join("") + (untreated ? `<span class="line" style="--c:var(--ink)">untreated (−)</span>` : "");
  const zoomSeg = `<div class="seg" style="margin-left:8px">${[1, 2, 4].map((z) => `<button class="${zoom === z ? "on" : ""}" data-q="zoom=${z}">${z}×</button>`).join("")}</div>${cmpR ? `<div class="seg" style="margin-left:6px"><button class="${!diff ? "on" : ""}" data-q="cmpmode=overlay">overlay</button><button class="${diff ? "on" : ""}" data-q="cmpmode=diff">difference</button></div>` : ""}`;
  return plotFrame("reactivity", "Reactivity along the sequence", `${construct.disp_name} · ${n} nt · modification rate per nucleotide`, `<div class="legend" style="margin-bottom:6px">${legend}</div><div class="scroll">${svg}</div>`, zoomSeg);
}

/* reactivity on the secondary structure (schematic; real UI embeds RFview) */
function plotStructure(r) {
  const p = r.payload.reactivity, idx = p.site.map((s, i) => [s, i]).filter(([s]) => s >= 1 && s <= 41);
  const max = Math.max(...p.modrate);
  const W = 300, H = 300, stemN = Math.floor((idx.length - 5) / 2);
  const pts = idx.map(([s, i], k) => {
    let x, y;
    if (k < stemN) { x = 120; y = 280 - k * 13; }
    else if (k < stemN + 5) { const a = Math.PI - ((k - stemN + 0.5) / 5) * Math.PI; x = 136 + Math.cos(a) * 18; y = 280 - stemN * 13 - Math.sin(a) * 18; }
    else { x = 152; y = 280 - (idx.length - 1 - k) * 13; }
    return { s, i, x, y };
  });
  const seqColor = (v) => { const t = Math.min(1, v / max); return `color-mix(in oklab, var(--seq-7) ${Math.round(t * 100)}%, var(--seq-1))`; };
  const pairs = pts.slice(0, stemN).map((a, k) => { const b = pts[pts.length - 1 - k]; return `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="var(--line-2)"/>`; }).join("");
  const nodes = pts.map((d) => `<g ${tipAttr(`<b>${ntName(p.base[d.i])}${d.s}</b><br>reactivity ${p.modrate[d.i].toFixed(4)}`)}><circle cx="${d.x}" cy="${d.y}" r="6" fill="${seqColor(p.modrate[d.i])}" stroke="var(--surface)" stroke-width="1.5"/><text x="${d.x + (d.x < 136 ? -12 : 12)}" y="${d.y + 4}" text-anchor="middle" style="font:9px var(--mono)">${ntName(p.base[d.i])}</text></g>`).join("");
  return plotFrame("structure", "Reactivity on the structure", "schematic hairpin, sites 1–41", `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${pairs}${nodes}
    <defs><linearGradient id="sq"><stop offset="0" stop-color="var(--seq-1)"/><stop offset="1" stop-color="var(--seq-7)"/></linearGradient></defs><rect x="200" y="20" width="80" height="8" rx="2" fill="url(#sq)"/><text x="200" y="42">0</text><text x="280" y="42" text-anchor="end">${max.toFixed(2)}</text><text x="240" y="14" text-anchor="middle">reactivity</text></svg>
    <div class="faint" style="font-size:11px">The real UI embeds RFview with the construct's structure.</div>`);
}

/* rates along the sequence (timecourse) */
function plotRates(r, q, cmpR) {
  const sel = +(q.site || 9);
  const series = [[r, cmpR ? "var(--s1)" : null]].concat(cmpR ? [[cmpR, "var(--s2)"]] : []);
  const all = series.flatMap(([x]) => x.payload.sites);
  const lo = Math.min(...all.map((d) => d.log_kobs - d.log_kobs_err)), hi = Math.max(...all.map((d) => d.log_kobs + d.log_kobs_err));
  const n = r.payload.sites.length, W = 60 + n * 10 + 20, H = 260, top = 12, bot = H - 40;
  const ys = scale(lo, hi, bot, top), xs = (i) => 64 + i * 10;
  const decades = []; for (let e = Math.ceil(lo / Math.LN10); e <= hi / Math.LN10; e++) decades.push(e * Math.LN10);
  let g = "";
  series.forEach(([res, col], si) => res.payload.sites.forEach((d, i) => {
    const x = xs(i) + (cmpR ? (si ? 2.5 : -2.5) : 0), c = col || ntColor(d.base), y = ys(d.log_kobs);
    g += `<g ${tipAttr(`<b>${ntName(d.base)}${d.site}</b> · ${vlabel(res)}<br>k<sub>obs</sub> ${fmtK(d.kobs_per_s)}<br>R² ${d.r2} · round ${d.round}`)} data-act="site" data-site="${d.site}" style="cursor:pointer">
      <rect x="${x - 5}" y="${top}" width="10" height="${bot - top}" fill="transparent"/><line x1="${x}" x2="${x}" y1="${ys(d.log_kobs - d.log_kobs_err)}" y2="${ys(d.log_kobs + d.log_kobs_err)}" stroke="${c}" stroke-opacity=".5" stroke-width="1.5"/>
      <circle cx="${x}" cy="${y}" r="${d.site === sel ? 5 : 3.5}" fill="${c}" stroke="${d.site === sel ? "var(--ink)" : "var(--surface)"}" stroke-width="${d.site === sel ? 2 : 1.5}"/></g>`;
  }));
  r.payload.sites.forEach((d, i) => { if (d.site % 10 === 0 || d.site === 1) g += `<text x="${xs(i)}" y="${bot + 16}" text-anchor="middle" class="tabnum">${d.site}</text>`; g += `<text x="${xs(i)}" y="${bot + 30}" text-anchor="middle" style="font:8px var(--mono);fill:${ntColor(d.base)}">${ntName(d.base)}</text>`; });
  const svg = `<svg width="${W}" height="${H}">${yAxis(ys, decades, 56, W - 10, (v) => `10<tspan dy="-5" font-size="8">${Math.round(v / Math.LN10)}</tspan>`, "")}${g}</svg>`;
  const legend = cmpR ? `<span style="--c:var(--s1)">${vlabel(r)}</span><span style="--c:var(--s2)">${vlabel(cmpR)}</span>` : ["A", "C", "G", "U"].map((b) => `<span style="--c:var(--nt-${b})">${b}</span>`).join("") + `<span class="faint">bars: ±1 s.e. · click a site to see its time course</span>`;
  return plotFrame("rates", "Rates along the sequence", `k<sub>obs</sub> per nucleotide (1/s, log scale) · ${r.payload.temperature_c} °C`, `<div class="legend" style="margin-bottom:6px">${legend}</div><div class="scroll">${svg}</div>`);
}

/* time course for one site */
function plotTimecourse(r, g, q, cmpR) {
  const site = +(q.site || 9), si = r.payload.sites.findIndex((d) => d.site === site), d = r.payload.sites[si];
  const used = r.uses.filter((u) => u.kind === "result").map((u) => resById[u.id]).filter(Boolean);
  const pts = used.map((m) => { const s = samples[m.subject.id]; const k = m.payload.reactivity.site.indexOf(site); return { t: s.reaction_time_s, y: m.payload.reactivity.modrate[k], s, m }; }).filter((p) => p.y != null);
  const treated = pts.filter((p) => p.s.treated), b0 = (pts.find((p) => !p.s.treated) || { y: 0 }).y;
  const fitA = (k) => { const xs = treated.map((p) => 1 - Math.exp(-k * p.t)); const num = xs.reduce((a, x, i) => a + x * (treated[i].y - b0), 0), den = xs.reduce((a, x) => a + x * x, 0) || 1; return num / den; };
  const tMax = Math.max(...pts.map((p) => p.t)) * 1.05, yMax = Math.max(...pts.map((p) => p.y)) * 1.15 || 1;
  const W = 560, H = 260, L = 56, top = 12, bot = H - 40, xs = scale(0, tMax / 3600, L, W - 16), ys = scale(0, yMax, bot, top);
  const curve = (res, col) => { const dd = res.payload.sites[si]; const A = fitA(dd.kobs_per_s); let path = ""; for (let i = 0; i <= 80; i++) { const t = (tMax * i) / 80; path += (i ? "L" : "M") + xs(t / 3600).toFixed(1) + "," + ys(b0 + A * (1 - Math.exp(-dd.kobs_per_s * t))).toFixed(1); } return `<path d="${path}" fill="none" stroke="${col}" stroke-width="2"/>`; };
  const xt = nice(0, tMax / 3600, 6);
  const svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${yAxis(ys, nice(0, yMax, 4), L - 4, W - 16, (v) => v.toFixed(3))}
    ${xt.map((t) => `<text x="${xs(t)}" y="${bot + 16}" text-anchor="middle" class="tabnum">${t}</text>`).join("")}<text x="${(L + W) / 2}" y="${bot + 32}" text-anchor="middle">reaction time (h)</text><line class="ax" x1="${L - 4}" x2="${W - 16}" y1="${bot}" y2="${bot}"/>
    ${curve(r, "var(--s1)")}${cmpR ? curve(cmpR, "var(--s2)") : ""}
    ${pts.map((p) => `<g ${tipAttr(`<b>${esc(p.s.name)}</b><br>${fmtTime(p.t)} · ${p.y.toFixed(4)}${p.s.treated ? "" : "<br>untreated (−)"}<br>uses mut_count ${vlabel(p.m)}`)}><circle cx="${xs(p.t / 3600)}" cy="${ys(p.y)}" r="5" fill="${p.s.treated ? "var(--s1)" : "var(--surface)"}" stroke="${p.s.treated ? "var(--surface)" : "var(--ink-2)"}" stroke-width="2"/></g>`).join("")}</svg>`;
  return plotFrame("tc", `Time course · ${ntName(d.base)}${site}`, `modification fraction vs time · k<sub>obs</sub> ${fmtK(d.kobs_per_s)} · R² ${d.r2}`,
    `<div class="legend" style="margin-bottom:4px"><span style="--c:var(--s1)">samples (+)</span><span style="--c:var(--ink-2)">untreated (−)</span><span class="line" style="--c:var(--s1)">fit ${vlabel(r)}</span>${cmpR ? `<span class="line" style="--c:var(--s2)">fit ${vlabel(cmpR)}</span>` : ""}</div>${svg}`,
    `<select class="input" style="padding:2px 6px;margin-left:8px" data-act="pick-site">${r.payload.sites.map((x) => `<option value="${x.site}" ${x.site === site ? "selected" : ""}>${ntName(x.base)}${x.site}</option>`).join("")}</select>`);
}

/* tempgrad: Tm along the sequence + Arrhenius / melt for one site */
function plotTempgrad(r, q, cmpR) {
  const sites = r.payload.sites, sel = +(q.site || sites[0].site), d = sites.find((x) => x.site === sel) || sites[0];
  const W = 560, H = 240, L = 56, top = 12, bot = H - 40;
  const allS = [...new Set(sites.map((s) => s.site).concat(cmpR ? cmpR.payload.sites.map((s) => s.site) : []))].sort((a, b) => a - b);
  const xs = (k) => L + 10 + k * ((W - L - 30) / Math.max(1, allS.length - 1));
  const tms = sites.map((s) => s.tm_c).concat(cmpR ? cmpR.payload.sites.map((s) => s.tm_c) : []);
  const ys = scale(Math.floor(Math.min(...tms) / 5) * 5 - 5, Math.ceil(Math.max(...tms) / 5) * 5 + 5, bot, top);
  const dots = (res, col, off) => res.payload.sites.map((s) => `<g ${tipAttr(`<b>${s.base}${s.site}</b> · ${vlabel(res)}<br>T<sub>m</sub> ${s.tm_c} °C · ΔH ${s.dh_kcal_per_mol} kcal/mol<br>R² ${s.r2}`)} data-act="site" data-site="${s.site}" style="cursor:pointer"><circle cx="${xs(allS.indexOf(s.site)) + off}" cy="${ys(s.tm_c)}" r="${s.site === sel ? 6 : 4.5}" fill="${col || ntColor(s.base)}" stroke="${s.site === sel ? "var(--ink)" : "var(--surface)"}" stroke-width="2"/></g>`).join("");
  const svg1 = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${yAxis(ys, nice(ys.inv(bot), ys.inv(top), 5), L - 4, W - 10, (v) => v, "Tm (°C)")}
    ${allS.map((s, k) => `<text x="${xs(k)}" y="${bot + 16}" text-anchor="middle" class="tabnum">${s}</text>`).join("")}<text x="${(L + W) / 2}" y="${bot + 32}" text-anchor="middle">site</text>
    ${dots(r, cmpR ? "var(--s1)" : null, cmpR ? -3 : 0)}${cmpR ? dots(cmpR, "var(--s2)", 3) : ""}</svg>`;
  // Arrhenius from the timecourse results it uses
  const pts = r.uses.map((u) => resById[u.id]).filter((x) => x && x.step === "timecourse").map((tc) => { const s = tc.payload.sites.find((x) => x.site === d.site); return s && { T: tc.payload.temperature_c, lnk: s.log_kobs, err: s.log_kobs_err, tc }; }).filter(Boolean);
  const invT = (T) => 1000 / (T + 273.15);
  const xa = scale(invT(85), invT(5), L, W - 16), ya = scale(Math.min(...pts.map((p) => p.lnk - p.err)) - 0.5, Math.max(...pts.map((p) => p.lnk + p.err)) + 0.5, bot, top);
  const xt = [2.8, 3.0, 3.2, 3.4, 3.6];
  const svg2 = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${yAxis(ya, nice(ya.inv(bot), ya.inv(top), 5), L - 4, W - 16, (v) => v, "ln k")}
    ${xt.map((t) => `<text x="${xa(t)}" y="${bot + 16}" text-anchor="middle" class="tabnum">${t.toFixed(1)}</text>`).join("")}<text x="${(L + W) / 2}" y="${bot + 32}" text-anchor="middle">1000 / T (1/K) · top axis °C</text>
    ${[10, 25, 37, 52, 80].map((c) => `<text x="${xa(invT(c))}" y="${top + 2}" text-anchor="middle" class="faint" style="font-size:10px">${c}°</text>`).join("")}
    <line x1="${xa(invT(d.tm_c))}" x2="${xa(invT(d.tm_c))}" y1="${top + 6}" y2="${bot}" stroke="var(--ink-3)" stroke-dasharray="3 3"/><text x="${xa(invT(d.tm_c)) + 4}" y="${bot - 6}">Tm ${d.tm_c} °C</text>
    ${pts.map((p) => `<g ${tipAttr(`<b>${p.T} °C</b> · timecourse ${vlabel(p.tc)}<br>ln k ${p.lnk.toFixed(2)} ± ${p.err.toFixed(2)}`)}><line x1="${xa(invT(p.T))}" x2="${xa(invT(p.T))}" y1="${ya(p.lnk - p.err)}" y2="${ya(p.lnk + p.err)}" stroke="var(--s1)" stroke-opacity=".5" stroke-width="1.5"/><circle cx="${xa(invT(p.T))}" cy="${ya(p.lnk)}" r="5" fill="var(--s1)" stroke="var(--surface)" stroke-width="2"/></g>`).join("")}</svg>`;
  return `<div class="col" style="gap:16px">${plotFrame("tm", "Melting temperature along the sequence", `T<sub>m</sub> per fitted site (°C) · ${sites.length} sites`, (cmpR ? `<div class="legend"><span style="--c:var(--s1)">${vlabel(r)}</span><span style="--c:var(--s2)">${vlabel(cmpR)}</span></div>` : "") + svg1)}
    ${plotFrame("arr", `Temperature dependence · ${d.base}${d.site}`, "ln k vs 1/T (Arrhenius), points from the timecourse results it uses", svg2, `<div class="seg" style="margin-left:8px"><button class="on">ln k vs 1/T</button><button title="melt curve per nucleotide">melt curve</button></div>`)}</div>`;
}

/* endpoint group: the open science question, shown both ways */
function plotEndpoint(g, q) {
  const site = +(q.site || 9), mode = q.ep || "react";
  const pts = g.sample_ids.map((sid) => { const m = latest(sid, "mut_count"), s = samples[sid]; if (!m) return null; const k = m.payload.reactivity.site.indexOf(site); const f = m.payload.reactivity.modrate[k]; return { T: s.temperature_c, f, k: -Math.log(1 - Math.min(f, 0.99)) / s.reaction_time_s, s }; }).filter(Boolean).sort((a, b) => a.T - b.T);
  const W = 560, H = 240, L = 60, top = 12, bot = H - 40, xs = scale(0, 90, L, W - 16);
  const val = (p) => (mode === "react" ? p.f : Math.log10(p.k)), vs = pts.map(val);
  const ys = scale(Math.min(...vs) - (mode === "react" ? 0 : 0.3), Math.max(...vs) * (mode === "react" ? 1.15 : 1) + (mode === "react" ? 0 : 0.3), bot, top);
  const svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${yAxis(ys, nice(ys.inv(bot), ys.inv(top), 4), L - 4, W - 16, (v) => (mode === "react" ? v.toFixed(3) : `10<tspan dy="-5" font-size="8">${v}</tspan>`), mode === "react" ? "reactivity" : "k (1/s)")}
    ${[0, 20, 40, 60, 80].map((t) => `<text x="${xs(t)}" y="${bot + 16}" text-anchor="middle">${t}</text>`).join("")}<text x="${(L + W) / 2}" y="${bot + 32}" text-anchor="middle">temperature (°C)</text>
    <path d="${pts.map((p, i) => (i ? "L" : "M") + xs(p.T) + "," + ys(val(p))).join("")}" fill="none" stroke="var(--s1)" stroke-width="2" stroke-opacity=".5"/>
    ${pts.map((p) => `<g ${tipAttr(`<b>${esc(p.s.name)}</b><br>${p.T} °C · ${fmtTime(p.s.reaction_time_s)}<br>reactivity ${p.f.toFixed(4)}<br>k from endpoint ${fmtK(p.k)}`)}><circle cx="${xs(p.T)}" cy="${ys(val(p))}" r="5" fill="var(--s1)" stroke="var(--surface)" stroke-width="2"/></g>`).join("")}</svg>`;
  return plotFrame("ep", `Endpoint series · A${site}`, "the endpoint tempgrad fit is still open on the science side: both views are offered", `<div class="notice" style="margin-bottom:8px">k from endpoint = −ln(1 − f) / t, assuming single-hit kinetics over the ${fmtTime(pts[0]?.s.reaction_time_s || 600)} reaction.</div>${svg}`,
    `<div class="seg" style="margin-left:8px"><button class="${mode === "react" ? "on" : ""}" data-q="ep=react">reactivity vs T</button><button class="${mode === "rate" ? "on" : ""}" data-q="ep=rate">rate from endpoint vs T</button></div>`);
}

/* NMR: k vs temperature */
function plotNmr(q) {
  const rows = nmrRx.filter((x) => !q.nmr || x.reaction_type === q.nmr).map((x) => ({ x, r: latest(x.id) })).filter((d) => d.r);
  const W = 640, H = 260, L = 64, top = 12, bot = H - 40;
  const lk = rows.map((d) => Math.log10(d.r.payload.k_per_s));
  const xs = scale(15, 50, L, W - 16), ys = scale(Math.floor(Math.min(...lk)) - 0.2, Math.ceil(Math.max(...lk)) + 0.2, bot, top);
  const col = { deg: "var(--s1)", add: "var(--s2)" };
  const svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${yAxis(ys, nice(ys.inv(bot), ys.inv(top), 4).filter(Number.isInteger), L - 4, W - 16, (v) => `10<tspan dy="-5" font-size="8">${v}</tspan>`, "k (1/s)")}
    ${[15, 20, 25, 30, 35, 40, 45, 50].map((t) => `<text x="${xs(t)}" y="${bot + 16}" text-anchor="middle">${t}</text>`).join("")}<text x="${(L + W) / 2}" y="${bot + 32}" text-anchor="middle">temperature (°C)</text>
    ${rows.map(({ x, r }, i) => { const off = (x.replicate - 1.5) * 6 + (x.reaction_type === "add" ? 3 : -3); const e = r.payload.k_err_per_s / r.payload.k_per_s / Math.LN10;
      return `<g ${tipAttr(`<b>${x.reaction_type === "deg" ? "degradation" : "adduction"}</b> · ${x.temperature_c} °C · rep ${x.replicate}<br>substrate ${esc(x.substrate)}<br>k ${fmtK(r.payload.k_per_s)} · ${vlabel(r)}`)}><line x1="${xs(x.temperature_c) + off}" x2="${xs(x.temperature_c) + off}" y1="${ys(Math.log10(r.payload.k_per_s) - e)}" y2="${ys(Math.log10(r.payload.k_per_s) + e)}" stroke="${col[x.reaction_type]}" stroke-opacity=".5"/><circle cx="${xs(x.temperature_c) + off}" cy="${ys(Math.log10(r.payload.k_per_s))}" r="4.5" fill="${col[x.reaction_type]}" stroke="var(--surface)" stroke-width="1.5"/></g>`; }).join("")}</svg>`;
  return plotFrame("nmr", "NMR rates vs temperature", `${rows.length} nmr_kinetic_fit results`, `<div class="legend"><span style="--c:var(--s1)">degradation</span><span style="--c:var(--s2)">adduction</span></div>${svg}`);
}

function spark(vals, w = 90, h = 22, col = "var(--ink-3)") {
  vals = vals.map((v) => (Number.isFinite(v) && v > 0 ? v : 0));
  const max = Math.max(0, ...vals) || 1;
  return `<svg width="${w}" height="${h}">${vals.map((v, i) => `<rect x="${(i * w) / vals.length}" y="${h - (v / max) * h}" width="${Math.max(1, w / vals.length - 0.5)}" height="${(v / max) * h}" fill="${col}"/>`).join("")}</svg>`;
}

/* ---------------- 5.7 lab ---------------- */
const otherSaved = [
  { id: "res_ext_smf_tg1", step: "tempgrad", owner: "ppl_smf", version: 2, project: "SMF.03.002", subject: "ZTP_wt · pH7.5_B · DMS · 10–60 °C", construct: "ZTP_wt", buffer: "pH7.5_B", additive: "ZTP 1 mM", probe: "DMS", temps: "10–60", saved: "2024-11-21" },
  { id: "res_ext_jdl_nmr", step: "nmr_kinetic_fit", owner: "ppl_jdl", version: 1, project: "JDL.01.004", subject: "DMS degradation, 25 °C", construct: "–", buffer: "pH6.5_A", additive: "–", probe: "DMS", temps: "25", saved: "2024-11-18" },
];
function viewLabV1(q) {
  const tab = q.tab === "registry" ? "registry" : "saved";
  const mine = results.filter((r) => r.owner === state.me && r.pick === "picked" && !r.saved_to_lab);
  const tabs = `<div class="seg">${[["saved", "Saved results"], ["registry", "Registry"]].map(([k, l]) => `<button class="${tab === k ? "on" : ""}" data-q="tab=${k}">${l}</button>`).join("")}</div>`;
  let body = "";
  if (tab === "save") {
    body = mine.length ? `<p class="muted">Your picked results not yet in the lab. Each one brings what it uses, so the saved copy is complete. Saved results are final.</p>
      <div class="tablewrap"><table class="t"><thead><tr><th style="width:28px"><input type="checkbox" checked></th><th>Result</th><th>Subject</th><th>QC</th><th>Will also save</th></tr></thead><tbody>
      ${mine.map((r) => { const usedR = r.uses.filter((u) => u.kind === "result").map((u) => resById[u.id]).filter(Boolean); const already = usedR.filter((x) => x.saved_to_lab).length; const byStep = {}; usedR.forEach((x) => (byStep[x.step] = (byStep[x.step] || 0) + 1));
        const deep = usedR.flatMap((x) => x.uses.filter((u) => u.kind === "result")).length;
        return `<tr><td><input type="checkbox" checked></td><td><b>${r.step}</b> ${vlabel(r)}</td><td><a href="${reviewLink(r)}">${esc(subjectName(r))}</a></td><td>${st(r.qc.status)}</td>
        <td class="muted">${Object.entries(byStep).map(([s, n]) => `${n} ${s}`).join(", ")}${deep ? `, ${deep} mut_count` : ""}${usedR.length ? `` : "its inputs"}${already ? ` <span class="faint">(${already} already in lab)</span>` : ""} + inputs (samples, construct, buffer)</td></tr>`; }).join("")}</tbody></table></div>
      <div class="row" style="margin-top:14px"><button class="btn primary" data-act="savelab">Save ${mine.length} results to lab</button><span class="muted">CLI: <span class="mono">nerd lab save</span></span></div>`
      : `<div class="empty"><div class="big">⚑</div>Nothing picked and unsaved.<br><span class="faint">Pick results in Review with <kbd>P</kbd>, then save them here.</span></div>`;
  } else if (tab === "saved") {
    const local = results.filter((r) => r.saved_to_lab).map((r) => ({ id: r.id, step: r.step, owner: r.owner, version: r.version, project: PROJECT, subject: subjectName(r), construct: "4U_wt", buffer: "pH6.5_A", additive: "–", probe: "DMS", temps: String(r.payload.temperature_c ?? "10–80"), saved: r.created_at.slice(0, 10), r }));
    const all = local.concat(otherSaved).filter((x) => !q.fstep || x.step === q.fstep);
    const cmpSel = (q.sel || "").split(",").filter(Boolean);
    body = `<div class="row wrap" style="margin-bottom:12px">${["construct", "buffer", "additive", "probe", "temperature", "person"].map((f) => `<select class="input"><option>${f}: any</option></select>`).join("")}
      <select class="input" data-act="fstep"><option value="">step: any</option>${STEPS.map((s) => `<option ${q.fstep === s ? "selected" : ""}>${s}</option>`).join("")}</select><span class="grow"></span>
      <button class="btn" ${cmpSel.length >= 2 ? "" : "disabled"} title="Choose two or more of the same step">Compare ${cmpSel.length || ""}</button></div>
      <div class="tablewrap"><table class="t"><thead><tr><th></th><th class="sortable">Step</th><th>Subject</th><th>Experiment</th><th>Construct</th><th>Buffer</th><th>Additive</th><th>T (°C)</th><th>By</th><th>Saved</th><th></th></tr></thead><tbody>
      ${all.map((x) => `<tr><td><input type="checkbox" data-act="labsel" data-id="${x.id}" ${cmpSel.includes(x.id) ? "checked" : ""}></td><td><b>${x.step}</b></td><td>${esc(x.subject)} <span class="faint">v${x.version}</span></td><td class="mono" style="font-size:11px">${x.project}</td><td>${x.construct}</td><td>${x.buffer}</td><td>${x.additive}</td><td class="tabnum">${x.temps}</td><td>${person(x.owner)}</td><td class="faint">${x.saved}</td>
        <td>${x.owner === state.me ? `<button class="btn sm danger" data-act="remove" data-id="${x.id}">Remove</button>` : `<span class="faint" title="Only ${people[x.owner].netid} can remove it">–</span>`}</td></tr>`).join("")}</tbody></table></div>`;
  } else {
    const kind = q.kind || "constructs", reg = F.lab.registry;
    const tables = {
      constructs: [["name", "family", "version", "length", "sequence"], reg.constructs.map((c) => [`<b>${c.disp_name}</b>`, c.family, "v" + c.version, c.length_nt + " nt", `<span class="mono" style="font-size:11px">${c.sequence.slice(0, 48)}…</span>`])],
      buffers: [["name", "pH", "composition", "added by"], reg.buffers.map((b) => [`<b>${b.disp_name}</b> <span class="faint">${b.name}</span>`, b.pH, b.composition_text, person(b.added_by)])],
      additives: [["name", "kind", "unit", "added by"], reg.additives.map((a) => [`<b>${a.name}</b>`, a.kind, a.default_unit, person(a.added_by)])],
      probes: [["name", "solvent"], reg.probes.map((p) => [`<b>${p.disp_name}</b>`, p.solvent])],
      people: [["netid", "name"], reg.people.map((p) => [person(p.id), p.name])],
    }[kind];
    body = `<div class="row" style="margin-bottom:12px"><div class="seg">${["constructs", "buffers", "additives", "probes", "people"].map((k) => `<button class="${k === kind ? "on" : ""}" data-q="kind=${k}">${k}</button>`).join("")}</div><span class="grow"></span><button class="btn primary">Add ${kind.slice(0, -1)}</button></div>
      <div class="tablewrap"><table class="t"><thead><tr>${tables[0].map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${tables[1].map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  }
  return `<div class="row between" style="margin-bottom:16px"><div><h1>Lab</h1><div class="muted">LucksLab · ~/LucksLab Dropbox/nerd-lab · saved results are final and never edited</div></div>${tabs}</div>${body}`;
}

/* ---------------- 5.8 settings ---------------- */
function viewSettings(q) {
  const rows = [
    ["You", [["user.name", "E. K. C.", "you"], ["user.netid", "ekc", "you"], ["ui.theme", state.theme, "you"]]],
    ["Lab", [["lab.path", "~/LucksLab Dropbox/nerd-lab", "you"], ["qc.mut_count.median_depth.warn", "5000", "lab"], ["qc.timecourse.median_r2.warn", "0.8", "lab"]]],
    ["Experiment defaults", [["mut_count.min_depth", "5000", "lab", "built-in 1000"], ["mut_count.n_proc", "16", "project", "lab 8"], ["timecourse.min_points", "6", "project", "built-in 4"], ["timecourse.engine", "python_baseline", "built-in"]]],
    ["Quest (executor)", [["executor.quest.ssh_alias", "quest", "you"], ["executor.quest.account", "p31234", "lab"], ["executor.quest.partition", "short", "you", "lab normal"], ["executor.quest.scratch", "/scratch/ekc/nerd", "you"]]],
  ];
  return `<div class="row between" style="margin-bottom:16px"><div><h1>Settings</h1><div class="muted">The same key can be set at several levels. Each value shows where it comes from; the higher level wins: you › project › lab › built-in.</div></div>
    <div class="row"><button class="btn" data-act="sshtest2">Test Quest</button><span id="sshres2" class="muted"></span></div></div>
    <div class="col">${rows.map(([h, rs]) => `<div class="card" style="padding:0"><div style="padding:10px 16px"><h3 style="margin:0">${h}</h3></div><table class="t"><thead><tr><th style="width:34%">Key</th><th>Value</th><th>From</th><th>Overrides</th></tr></thead><tbody>
      ${rs.map(([k, v, src, over]) => `<tr><td class="mono">${k}</td><td><input class="input mono" value="${esc(v)}" style="width:280px"></td><td><span class="src ${src === "you" ? "you" : src}">${src === "you" ? "your settings" : src}</span></td><td class="faint">${over || ""}</td></tr>`).join("")}</tbody></table></div>`).join("")}</div>`;
}


/* ======================================================================
 * v2: the hierarchy is the spine.
 *   temperature series  ── tempgrad        (one result per series)
 *     └ reaction group  ── timecourse      (one result per group)
 *         └ sample      ── mut_count       (one result per sample)
 *   NMR series ── NMR reaction ── nmr_kinetic_fit
 * Each level owns exactly one step, so Review never asks "which step?".
 * Run is an action (a sheet), not a place. Colour means attention.
 * ====================================================================== */

/* quiet status mark: nothing for ok, a glyph only when it needs attention */
function mark(s) {
  if (!s || s === "completed") return `<span class="mk ok" title="completed">✓</span>`;
  if (s === "completed_with_warnings") return `<span class="mk warn" title="QC warnings">!</span>`;
  if (s === "failed" || s === "failed_qc") return `<span class="mk fail" title="failed">✕</span>`;
  if (s === "running" || s === "queued" || s === "awaiting") return `<span class="mk run" title="${s}"></span>`;
  return `<span class="mk none" title="not run">–</span>`;
}

/* ---------------- the tree ---------------- */
const nodes = {};
const add = (n) => (nodes[n.level + "/" + n.key] = n);
const sid6 = (id) => id.slice(-6);
const timeGroups = groups.filter((g) => g.varies === "time");
const epGroup = groups.find((g) => g.varies !== "time");
const TS = add({ level: "series", key: "4U-time", kind: "time", name: `${construct.disp_name} · pH6.5_A · DMS`, sub: `time courses · ${timeGroups.length} reaction groups · 10–80 °C`, step: "tempgrad", results: results.filter((r) => r.step === "tempgrad").sort((a, b) => b.created_at.localeCompare(a.created_at)), children: [] });
const EP = add({ level: "series", key: "4U-endpoint", kind: "endpoint", group: epGroup, name: `${construct.disp_name} · pH6.5_A · DMS · endpoint`, sub: `${epGroup.label} · ${epGroup.sample_ids.length} samples · 10–80 °C`, step: "tempgrad", results: [], children: [] });
timeGroups.forEach((g) => {
  const gn = add({ level: "group", key: g.label, g, parent: TS, name: g.label, sub: `${g.fixed.temperature_c} °C`, step: "timecourse", results: resultsFor(g.id, "timecourse"), children: [] });
  TS.children.push(gn);
  g.sample_ids.forEach((id) => gn.children.push(add({ level: "sample", key: sid6(id), s: samples[id], parent: gn, name: samples[id].name, sub: samples[id].treated ? fmtTime(samples[id].reaction_time_s) : "untreated (−)", step: "mut_count", results: resultsFor(id, "mut_count"), children: [] })));
});
epGroup.sample_ids.forEach((id) => EP.children.push(add({ level: "sample", key: sid6(id), s: samples[id], parent: EP, name: samples[id].name, sub: `${samples[id].temperature_c} °C`, step: "mut_count", results: resultsFor(id, "mut_count"), children: [] })));
const NMRS = ["deg", "add"].map((t) => {
  const sn = add({ level: "series", key: "nmr-" + t, kind: "nmr", rtype: t, name: `NMR · DMS ${t === "deg" ? "degradation" : "adduction"}`, sub: "", step: "tempgrad", results: [], children: [] });
  nmrRx.filter((x) => x.reaction_type === t).forEach((x) => sn.children.push(add({ level: "reaction", key: sid6(x.id), x, parent: sn, name: `${x.temperature_c} °C · rep ${x.replicate}`, sub: x.substrate === "none" ? "" : x.substrate, step: "nmr_kinetic_fit", results: resultsFor(x.id), children: [] })));
  sn.sub = `${sn.children.length} reactions · ${[...new Set(sn.children.map((c) => c.x.temperature_c))].length} temperatures`;
  return sn;
});
const SERIES = [TS, EP, ...NMRS];
// a reaction group with only one reaction (synthetic): the sidebar shows the reaction itself
const ctrlBase = samples[groupByLabel["80_3"].sample_ids[0]];
const CTRL = add({ level: "sample", key: "ctrl80", rg: "80_ctrl", s: { ...ctrlBase, id: "smp_ctrl80", name: "097-fourU-WT-80c-ctrl-m", treated: false, reaction_time_s: 0, replicate: 1 }, parent: null, name: "097-fourU-WT-80c-ctrl-m", sub: "80 °C · untreated (−)", step: "mut_count", results: [], children: [] });
const LEVEL = { series: "series", group: "group", sample: "reaction", reaction: "NMR reaction" };
const NMRX = "EKC.07.00.002";  // the NMR reactions, as their own experiment
const expOf = (n) => (n.level === "reaction" || n.kind === "nmr" ? NMRX : PROJECT);
let curExp = PROJECT;
const SCOPE_P = { sample: "rx", reaction: "nx", group: "g", series: "s" };
const scopeParam = (n) => `${SCOPE_P[n.level]}=${n.key}`;
const tabOf = (n) => (n === EP ? "group" : { sample: "count", group: "group", series: "series", reaction: "reaction" }[n.level]);
const nodeUrl = (n, extra = "") => `#/p/${expOf(n)}/${tabOf(n)}?${scopeParam(n)}&d=1${extra.replace(/^\?/, "&")}`;
const modUrl = (mod, n, exp = curExp) => `#/p/${n ? expOf(n) : exp}/${mod}${n ? "?" + scopeParam(n) : ""}`;
const scopeOf = (q) => q.rx ? nodes["sample/" + q.rx] : q.nx ? nodes["reaction/" + q.nx] : q.g ? nodes["group/" + q.g] : q.s ? nodes["series/" + q.s] : null;
const nodeOf = (r) => Object.values(nodes).find((n) => n.results.includes(r));
const pathOf = (n) => { const p = []; for (let x = n; x; x = x.parent) p.unshift(x); return p; };
// failed attempts that left no result (from tasks)
const failedOn = { "group/80_3": tasks.find((t) => t.state === "failed") };
const runningOn = () => Object.fromEntries(tasks.filter((t) => ["running", "queued", "awaiting"].includes(t.state)).flatMap((t) => (t.nodes || (t.scope.startsWith("70_3") ? nodes["group/70_3"].children.map((c) => "sample/" + c.key) : [])).map((k) => [k, t])));
function ownStatus(n) {
  const k = n.level + "/" + n.key, run = runningOn()[k];
  if (run) return "running";
  if (!n.results.length) return failedOn[k] ? "failed" : "notrun";
  return n.results[0].qc.status;
}
function rollup(n, depthStep) {
  // counts of a descendant level's own status, e.g. a series' groups for timecourse
  const leaves = depthStep === "mut_count" ? (n.level === "series" ? n.children.flatMap((c) => (c.level === "sample" ? [c] : c.children)) : n.children) : n.children;
  const c = { n: leaves.length, done: 0, warn: 0, fail: 0, run: 0 };
  leaves.forEach((l) => { const s = ownStatus(l); if (s === "running") c.run++; else if (s === "failed") c.fail++; else if (s !== "notrun") { c.done++; if (s === "completed_with_warnings") c.warn++; } });
  return c;
}
const versionsText = (rs) => {
  const by = {}; rs.forEach((r) => (by[r.owner] = by[r.owner] || []).push(r));
  return `<span>${Object.entries(by).map(([o, l]) => `<span class="${o === state.me ? "" : "faint"}">${people[o].netid} v${Math.max(...l.map((r) => r.version))}</span>`).join(", ")}</span>`;
};

/* ---------------- router ---------------- */
let cliCmd = "nerd status";
const openSet = (q) => new Set((q.open ?? "4U-time").split(",").filter(Boolean));

/* ---------------- app bar: fewer things ---------------- */

/* ---------------- tasks tray (kept from v1, now global) ---------------- */
function progressOf(t) { return t.state === "completed" ? 1 : t.state === "awaiting" ? 0.95 : t.state === "running" ? (t.prog ?? 0.57) : t.state === "queued" ? 0.05 : 0; }
const reviewHref = (t) => {
  const m = t.scope.match(/^(\d+_\d)/);
  if (t.step === "tempgrad") return nodeUrl(TS);
  if (t.step === "nmr_kinetic_fit") return nodeUrl(NMRS[0]);
  if (m && nodes["group/" + m[1]]) return t.step === "mut_count" ? nodeUrl(nodes["group/" + m[1]].children[0]) : nodeUrl(nodes["group/" + m[1]]);
  return `#/p/${PROJECT}/`;
};

/* ---------------- overview: one tree-table ---------------- */
const selection = new Set();
function viewOverview(q) {
  cliCmd = "nerd status";
  const open = openSet(q), filter = q.f || "all";
  const picked = results.filter((r) => r.owner === state.me && r.pick === "picked" && !r.saved_to_lab).length;
  const needs = (n) => ["failed", "completed_with_warnings"].includes(ownStatus(n));
  const notrun = (n) => ownStatus(n) === "notrun" && !(n.kind === "endpoint" || n.kind === "nmr");
  const subtreeHas = (n, pred) => pred(n) || n.children.some((c) => subtreeHas(c, pred));
  const pred = filter === "attention" ? needs : filter === "notrun" ? notrun : null;
  const count = (p) => Object.values(nodes).filter((n) => expOf(n) === curExp && p(n)).length;
  const chips = [["all", "All"], ["attention", `Needs attention <b>${count(needs)}</b>`], ["notrun", `Not run <b>${count(notrun)}</b>`]];

  const cell = (n, step) => {
    // own cell: this level's step; rollup cell: a lower level, summarised; empty: a step that belongs higher up
    if (n.step === step) {
      const s = ownStatus(n), rs = n.results, pick = rs.some((r) => r.pick === "picked" && r.owner === state.me);
      if (s === "notrun") return `<td class="own"><a class="cl" href="${nodeUrl(n)}">${n.kind === "endpoint" ? `<span class="faint">not run · fit open</span>` : `<span class="faint">not run</span>`}</a></td>`;
      if (!rs.length) return `<td class="own"><a class="cl" href="${nodeUrl(n)}">${mark(s)} <span class="${s === "failed" ? "fail-t" : "faint"}">${s === "running" ? "running" : "failed"}</span></a></td>`;
      return `<td class="own"><a class="cl" href="${nodeUrl(n)}">${mark(s)} ${versionsText(rs)}${pick ? ` <span class="pk" title="picked">⚑</span>` : ""}${rs.some((r) => r.saved_to_lab) ? ` <span class="lab" title="saved to lab">◆</span>` : ""}</a></td>`;
    }
    const levels = { mut_count: ["sample", "reaction"], timecourse: ["group"], tempgrad: ["series"], nmr_kinetic_fit: ["reaction"] };
    const below = (n.level === "series" && step !== "tempgrad") || (n.level === "group" && step === "mut_count");
    if (!below || (n.kind === "endpoint" && step === "timecourse") || (n.kind === "nmr" && step === "timecourse")) return `<td class="na"></td>`;
    const c = rollup(n, step);
    return `<td class="roll">${n.level === "group" ? `<span class="dots">${n.children.map((x) => `<b class="${{ completed: "ok", completed_with_warnings: "warn", failed: "fail", running: "running" }[ownStatus(x)] || ""}"></b>`).join("")}</span> ` : ""}<span class="faint tabnum">${c.done}/${c.n}</span>${c.warn ? ` <span class="mk warn">!</span><span class="faint">${c.warn}</span>` : ""}${c.fail ? ` <span class="mk fail">✕</span><span class="faint">${c.fail}</span>` : ""}${c.run ? ` <span class="mk run"></span>` : ""}</td>`;
  };
  const rows = [];
  const walk = (n, depth) => {
    if (pred && !subtreeHas(n, pred)) return;
    const k = n.level + "/" + n.key, hasKids = n.children.length > 0, isOpen = open.has(n.key) || (pred && depth < 2);
    const firstCol = n.kind === "nmr" || n.level === "reaction" ? "nmr_kinetic_fit" : "mut_count";
    rows.push(`<tr class="lv-${n.level} ${selection.has(k) ? "sel" : ""}">
      <td class="ck"><input type="checkbox" data-act="sel" data-k="${k}" ${selection.has(k) ? "checked" : ""}></td>
      <td class="nm" style="padding-left:${10 + depth * 22}px">${hasKids ? `<button class="caret" data-act="toggle" data-key="${n.key}">${isOpen ? "▾" : "▸"}</button>` : `<span class="caret"></span>`}
        <a href="${nodeUrl(n)}" class="${n.level === "sample" ? "mono" : ""}">${esc(n.level === "sample" ? n.name : n.name)}</a> <span class="faint">${esc(n.sub)}</span></td>
      ${n.kind === "nmr" || n.level === "reaction" ? `${cell(n, "nmr_kinetic_fit")}<td class="na"></td>${cell(n, "tempgrad")}` : `${cell(n, "mut_count")}${cell(n, "timecourse")}${cell(n, "tempgrad")}`}</tr>`);
    if (hasKids && isOpen) n.children.forEach((c) => walk(c, depth + 1));
  };
  if (curExp !== NMRX) [TS, EP, CTRL].forEach((s) => walk(s, 0));
  const nmrRows = rows.splice(0); if (curExp === NMRX) NMRS.forEach((s) => walk(s, 0)); const nmrHtml = rows.splice(0);
  const feed = tasks.slice().reverse().slice(0, 7).map((t) => `<li>${person(t.owner)} <span>${t.state === "running" ? "is running" : "ran"} <b>${t.step}</b> on ${esc(t.scope)}</span> ${t.state === "failed" || t.state === "completed_with_warnings" ? mark(t.state) : ""}<span class="faint">${ago(t.created_at)}</span></li>`).join("")
    + `<li>${person("ppl_ekc")} <span>picked <b>8 timecourse</b> results</span><span class="faint">1 h ago</span></li>`;

  return `<div class="row between" style="margin-bottom:14px"><div><h1>${curExp}</h1><div class="muted">${esc(EXPS[curExp].title)} · owner ${people[F.inputs.owner].netid}${isOwner() ? " (you)" : ""}</div></div>
    </div>
    <div>
    <div>
      <div class="row" style="margin-bottom:10px">${chips.map(([k, l]) => `<button class="fchip ${filter === k ? "on" : ""}" data-q="f=${k === "all" ? "" : k}">${l}</button>`).join("")}<span class="grow"></span><span class="faint" style="font-size:12px">Select rows to run a step on them.</span></div>
      <div class="tablewrap"><table class="t tree">
        ${curExp === NMRX ? "" : `<thead><tr><th class="ck"></th><th>Inputs</th><th class="pipe">mut_count<small>one per sequencing sample</small></th><th class="pipe">timecourse<small>one per reaction group</small></th><th class="pipe last">tempgrad<small>one per temperature series</small></th></tr></thead>
        <tbody>${nmrRows.join("") || `<tr><td colspan="5"><div class="empty" style="margin:12px">Nothing ${filter === "attention" ? "needs attention" : "left to run"}. <a href="#" data-q="f=">Show all</a></div></td></tr>`}</tbody>`}
        ${nmrHtml.length ? `<thead><tr><th class="ck"></th><th>NMR</th><th class="pipe">nmr_kinetic_fit<small>one per NMR reaction</small></th><th></th><th class="pipe last">tempgrad<small>one per series</small></th></tr></thead><tbody>${nmrHtml.join("")}</tbody>` : ""}
      </table></div>
      <div class="legendrow faint"><span>${mark("completed")} done</span><span>${mark("completed_with_warnings")} QC warnings</span><span>${mark("failed")} failed</span><span>${mark("running")} running</span><span>⚑ you picked</span><span>◆ in lab</span><span>3/7 = done of the level below</span></div>
    </div>
    </div>`;
}

/* selection → action bar → run sheet */
const STEP_FOR = { sample: ["mut_count"], group: ["mut_count", "timecourse"], series: ["tempgrad"], reaction: ["nmr_kinetic_fit"] };
function renderActionBar(parts, q) {
  const el = $("#actionbar");
  if (!state.onOverview || !selection.size || q.run) { el.classList.remove("open"); return; }
  const sel = [...selection].map((k) => nodes[k]);
  const lv = [...new Set(sel.map((n) => n.level))];
  const steps = lv.length === 1 ? STEP_FOR[lv[0]] : [];
  const label = lv.length === 1 ? `${sel.length} ${LEVEL[lv[0]]}${sel.length > 1 ? "s" : ""}` : `${sel.length} rows of different levels`;
  el.innerHTML = `<b>${label}</b>${steps.length ? `<span class="faint">Run</span>${steps.map((s) => `<button class="btn ${s === steps[steps.length - 1] ? "primary" : ""}" data-act="openrun" data-step="${s}">${s}${s === "mut_count" && lv[0] === "group" ? ` <span style="opacity:.7">on ${sel.reduce((a, n) => a + n.children.length, 0)} samples</span>` : ""}</button>`).join("")}` : `<span class="faint">Select rows of one level to run a step.</span>`}<button class="btn ghost" data-act="clearsel">Clear</button>`;
  el.classList.add("open");
}

/* ---------------- run sheet ---------------- */
const SPECS2 = {
  mut_count: [["plugin", "shapemapper", "", "Counting tool."], ["dms_mode", "true", "", "Count DMS-specific mutations."], ["min_depth", "5000", "reads", "Sites below this depth are masked."], ["n_proc", "8", "cores", "Cores per job."]],
  timecourse: [["engine", "python_baseline", "", "Fitting engine."], ["rounds", "free, global, constrained", "", "Fit rounds, in order."], ["min_points", "6", "points", "Fewer points gives a QC warning."], ["kdeg_s", "", "1/s", "Probe degradation rate; blank = from NMR."]],
  tempgrad: [["mode", "two_state_melt", "", "two_state_melt or arrhenius."], ["model", "free_kadd", "", "How k_add is treated across T."], ["t_min_c", "10", "°C", "Lowest temperature."], ["t_max_c", "80", "°C", "Highest temperature."]],
  nmr_kinetic_fit: [["model", "exponential", "", "Decay model."], ["baseline", "arpls", "", "Baseline correction."]],
};
const runUses = {};
function renderSheetBody(q) {
  const el = $("#sheet");
  if (!q.run) { el.classList.remove("open"); return; }
  const step = q.run, onKeys = (q.on || "").split(",").filter(Boolean), on = [...new Set(onKeys.map((k) => nodes[k.split("#")[0]]).filter(Boolean))];
  const set = q.set ? Object.fromEntries(q.set.split(";").map((kv) => kv.split(":"))) : {};
  const ex = new Set((q.ex || "").split(",").filter(Boolean));
  const where = q.where || (step === "mut_count" ? "quest" : "local");
  const subjects = step === "mut_count" ? onKeys.flatMap((k) => { const n = nodes[k.split("#")[0]]; return !n ? [] : n.level === "sample" ? [n] : n.children; }) : on;
  const samplesUsed = step === "timecourse" ? on.flatMap((n) => n.children) : [];
  const nIn = samplesUsed.filter((s) => !ex.has(s.key)).length;
  const multiSeq = samplesUsed.filter((s) => seqOf(s).length > 1), seqmode = q.seqmode || "recent", uncounted = multiSeq.filter((s) => seqOf(s).some((x) => !x.results.length)).length;
  const changed = Object.entries(set).filter(([k, v]) => SPECS2[step].find((f) => f[0] === k)?.[1] !== v);
  const newV = (n) => `${people[state.me].netid} v${n.results.filter((r) => r.owner === state.me).length + 1}`;
  const versions = [...new Set(subjects.map(newV))];
  const fieldRow = ([k, def, unit, help]) => `<label class="srow"><span class="k">${k}${set[k] !== undefined && set[k] !== def ? ` <span class="diffmark">●</span>` : ""}</span>
      <span class="row" style="gap:6px"><input class="input tabnum" data-set="${k}" value="${esc(set[k] ?? def)}" style="width:170px">${unit ? `<span class="faint">${unit}</span>` : ""}</span><span class="faint h">${help}</span></label>`;
  cliCmd = `nerd run ${step} --${on[0]?.level === "series" ? "series" : on[0]?.level === "sample" ? "samples" : "groups"} ${on.map((n) => n.key).join(",")}${ex.size ? " --exclude " + [...ex].join(",") : ""}${changed.length ? " --set " + changed.map(([k, v]) => `${k}=${v}`).join(",") : ""} --on ${where}${multiSeq.length ? " --seq-choice " + seqmode : ""}`;
  el.innerHTML = `<div class="sh-head"><div><div class="faint" style="font-size:12px">Run</div><h2 style="margin:0">${STEPNAME[step] || step} <span class="faint mono" style="font-size:12px;font-weight:400">${step}</span></h2></div><button class="btn ghost" data-act="closerun">✕</button></div>
    <div class="sh-body">
      <section><h4>On</h4><div class="row wrap" style="gap:6px">${on.map((n) => `<span class="tag">${esc(n.level === "sample" ? n.name.slice(0, 22) : n.name)}</span>`).join("")}</div>
        <div class="faint" style="margin-top:4px">${on.length} ${LEVEL[on[0]?.level] || ""}${on.length > 1 ? "s" : ""}${step === "mut_count" ? ` · ${subjects.length} sequencing samples, each counted on its own` : step === "timecourse" ? ` · ${nIn} reactions` : ""}</div></section>
      ${step === "timecourse" || step === "tempgrad" ? `<section><h4>Uses</h4>
        <div>${step === "timecourse" ? `One mut count per reaction, the most recent version${ex.size ? `, leaving out ${ex.size}` : ""}.` : `The most recent timecourse result of each reaction group in the series.`}
        <a href="#" data-q="uses=${q.uses ? "" : 1}">${q.uses ? "Done" : "Change…"}</a></div>
        ${step === "timecourse" && multiSeq.length ? `<div class="seqchoice"><div>${multiSeq.length} reaction${multiSeq.length > 1 ? "s have" : " has"} two sequencing samples. Use:</div>
          <div class="seg" style="margin:6px 0">${[["recent", "Most recent"], ["picked", "A picked one"], ["pool", "Pooled (average)"]].map(([k, l]) => `<button class="${seqmode === k ? "on" : ""}" data-q="seqmode=${k === "recent" ? "" : k}">${l}</button>`).join("")}</div>
          <div class="${seqmode === "pool" && uncounted ? "notice warn" : "faint"}" style="font-size:12px">${seqmode === "recent" ? `The most recently counted one. #2 has no mut count yet on ${uncounted} of them, so they use #1.` : seqmode === "picked" ? `The one you picked (⚑) in Mut. count. None is picked yet, so they fall back to the most recent.` : uncounted ? `Pooling averages both mut counts. ${uncounted} reaction${uncounted > 1 ? "s have" : " has"} no mut count on #2 yet: count them first, or they use #1 alone.` : "Averages both mut counts per nucleotide, weighted by depth."}</div></div>` : ""}
        ${q.uses && step === "timecourse" ? `<table class="t" style="margin-top:8px">${samplesUsed.map((s) => { const vs = s.results; return `<tr class="${ex.has(s.key) ? "off" : ""}"><td><input type="checkbox" data-act="ex" data-k="${s.key}" ${ex.has(s.key) ? "" : "checked"} title="Include this sample"></td><td class="mono" style="font-size:11px">${esc(s.name.slice(0, 24))}</td><td>${seqOf(s).length > 1 ? `<select class="input sm"><option ${seqmode === "recent" ? "selected" : ""}>most recent (#1)</option><option>#1 · ${seqOf(s)[0].run.date}</option><option>#2 · ${seqOf(s)[1].run.date}${seqOf(s)[1].results.length ? "" : " (not counted)"}</option><option ${seqmode === "pool" ? "selected" : ""}>pooled (average)</option></select>` : `<span class="faint">#1</span>`}</td>
          <td>${vs.length ? `<select class="input sm" data-act="override">${vs.map((r, i) => `<option>${vlabel(r)}${i === 0 ? " · most recent" : ""}</option>`).join("")}</select>` : `<span class="fail-t">no mut_count</span>`}</td><td>${vs[0] ? mark(vs[0].qc.status) : ""}</td></tr>`; }).join("")}</table>` : ""}
        ${q.uses && step === "tempgrad" ? `<table class="t" style="margin-top:8px">${TS.children.map((g) => `<tr><td><input type="checkbox" ${g.results.length ? "checked" : "disabled"}></td><td>${g.name}</td><td>${g.results.length ? `<select class="input sm">${g.results.map((r, i) => `<option>${vlabel(r)}${i === 0 ? " · most recent" : ""}</option>`).join("")}</select>` : `<span class="faint">no timecourse</span>`}</td></tr>`).join("")}</table>` : ""}</section>` : ""}
      <section><h4>Settings</h4>
        <div>${changed.length ? changed.map(([k, v]) => `<b>${k}</b> ${esc(v)} <span class="faint">(default ${esc(SPECS2[step].find((f) => f[0] === k)[1])})</span>`).join("<br>") : "Lab and experiment defaults."} <a href="#" data-q="all=${q.all ? "" : 1}">${q.all ? "Hide" : `Show all ${SPECS2[step].length}`}</a></div>
        ${q.all ? `<div class="col" style="gap:8px;margin-top:10px">${SPECS2[step].map(fieldRow).join("")}<label class="row" style="gap:6px;font-size:12px"><input type="checkbox"> Save changes as experiment defaults</label></div>` : ""}</section>
      <section><h4>Where</h4><div class="seg"><button class="${where === "local" ? "on" : ""}" data-q="where=local">This computer</button><button class="${where === "quest" ? "on" : ""}" data-q="where=quest">Quest</button></div>${whereStatus(where, subjects.length)}</section>
    </div>
    <div class="sh-foot"><div>Makes <b>${subjects.length} ${(STEPNAME[step] || step).toLowerCase()} result${subjects.length > 1 ? "s" : ""}</b> (${versions.slice(0, 2).join(", ")}${versions.length > 2 ? "…" : ""}) ${where === "quest" ? `as ${subjects.length} Quest jobs` : "on this computer"}.</div>
      <div class="row" style="margin-top:10px"><span class="faint mono ellip grow" title="${esc(cliCmd)}">›_ ${esc(cliCmd)}</span><button class="btn primary" data-act="submit" data-step="${step}" data-where="${where}" ${on.length && !(where === "quest" && state.questCheck !== "ok") ? "" : "disabled"}>${where === "quest" ? "Run on Quest" : "Run"}</button></div></div>`;
  el.classList.add("open");
}

/* ---------------- review: one node, its step implied ---------------- */
let reviewCurrent = null, reviewSibs = [], reviewNode = null;
function viewReview(level, key, q, view) {
  const n = nodes[level + "/" + key] || nodes["group/25_4"];
  if (!level) { location.replace(nodeUrl(n)); return ""; }
  view.className = "full";
  reviewNode = n;
  const seqs = seqOf(n), seqK = seqs.length > 1 && q.seq === "2" ? "2" : "1";
  const rs = n.results; let cur = seqK === "2" ? null : rs.find((r) => r.id.endsWith(q.r || "~")) || rs[0], cmpR = null;  // v7: comparisons live in Interpret
  reviewCurrent = cur;
  const sibs = n === EP ? sideGroups : n.parent ? n.parent.children : n.level === "series" ? (expOf(n) === NMRX ? NMRS : [TS]) : [n]; reviewSibs = sibs;
  cliCmd = cur ? `nerd results show ${cur.id}` : `nerd run ${n.step} --${n.level === "group" ? "groups" : n.level + "s"} ${n.key}`;

  let main = "";
  if (n.kind === "endpoint") main = `<div class="notice" style="margin-bottom:12px">No tempgrad result yet: there is no fit engine for endpoint groups yet. Both candidate views of its samples are below.</div>` + plotEndpoint(n.group, q);
  else if (n.kind === "nmr") main = `<div class="notice" style="margin-bottom:12px">No tempgrad result on this series yet. The nmr_kinetic_fit results it would use:</div>` + plotNmr({ ...q, nmr: n.rtype });
  else if (cur && n.step === "mut_count") main = countMain(n, cur, q);
  else if (cur && n.step === "timecourse") main = plotRates(cur, q, cmpR) + `<div style="margin-top:16px">${plotTimecourse(cur, n.g, q, cmpR)}</div>`;
  else if (cur && n.step === "tempgrad") {
    const mode = (r) => r.settings.mode, same = cmpR && mode(cmpR) === mode(cur);
    main = (cmpR && !same ? `<div class="notice" style="margin-bottom:12px">${vlabel(cmpR)} is a ${mode(cmpR)} fit and ${vlabel(cur)} is ${mode(cur)}: different parameters, so they can't be overlaid. Open them side by side instead.</div>` : "")
      + (mode(cur) === "arrhenius" ? plotArrheniusResult(cur, q, same ? cmpR : null) : plotTempgrad(cur, q, same ? cmpR : null));
  }
  else if (cur && n.step === "nmr_kinetic_fit") main = plotNmrReaction(cur, n);
  if (!main) {
    const f = failedOn[n.level + "/" + n.key];
    main = seqK === "2" ? `<div class="empty"><div class="big">∅</div>No mut_count on sequencing sample #2 yet (top-up run ${seqs[1].run.name.slice(0, 6)}).<br><span class="faint">The ${esc(n.parent.name)} timecourse uses sample #1. Pooling the two is an open question.</span><br><br><button class="btn primary" data-act="openrun" data-step="mut_count" data-on="sample/${n.key}">Run mut_count on #2…</button></div>` : `<div class="empty"><div class="big">∅</div>No ${n.step} result for ${esc(n.name)} yet.<br><br><button class="btn primary" data-act="openrun" data-step="${n.step}" data-on="${n.level}/${n.key}">Run ${n.step}…</button></div>
      ${f ? `<div class="notice fail" style="margin-top:12px">${people[f.owner].netid}'s attempt ${ago(f.created_at)} failed: ${esc(f.message)} <a href="#" data-act="tray">Logs</a></div>` : ""}`;
  }

  const lastFail = failedOn[n.level + "/" + n.key];
  if (lastFail && rs.length) main = `<div class="notice fail" style="margin-bottom:12px">${mark("failed")} ${people[lastFail.owner].netid}'s newer attempt ${ago(lastFail.created_at)} failed: ${esc(lastFail.message)} <a href="#" data-act="tray">Logs</a> · <a href="#" data-act="fixrun">Exclude 078 and re-run</a></div>` + main;
  const crumbs = pathOf(n).map((x, i, a) => i === a.length - 1 ? `<span>${esc(x.level === "sample" ? x.name : x.name)}</span>` : `<a href="${nodeUrl(x)}">${esc(x.name)}</a>`).join(`<span class="faint"> › </span>`);
  const byOwner = {}; rs.forEach((r) => (byOwner[r.owner] = byOwner[r.owner] || []).push(r));
  const vmenu = state.vmenu && rs.length ? `<div class="vmenu">${Object.entries(byOwner).map(([o, list]) => `<div class="faint" style="font-size:11px;padding:6px 10px 2px">${people[o].name}</div>${list.map((r) => `
      <div class="vrow ${r === cur ? "on" : ""}"><a href="#" data-q="r=${sid6(r.id)}" data-act="closev">v${r.version}${r === rs[0] ? ` <span class="faint">most recent</span>` : ""}${r.saved_to_lab ? ` <span class="lab">◆</span>` : ""}</a>${mark(r.qc.status)}
      ${r !== cur ? `<span style="width:66px"></span>` : `<span class="faint" style="font-size:11px;width:66px;text-align:center">viewing</span>`}${accRes(n) === r ? `<span class="tag ok7">accepted</span>` : ""}</div>`).join("")}`).join("")}
      <div class="vfoot faint" style="font-size:11px">To compare results, save them and use Interpret.</div></div>` : "";

  // right panel: what this is made of, and what uses it
  const kids = n.children;
  const made = n.level === "sample" ? `<div class="faint">FASTQ pair · ${esc(runs[n.s.sequencing_run].name.slice(0, 22))}…</div>` : n.level === "reaction" ? `<div class="faint">NMR reaction · ${esc(n.x.nmr_machine)}</div>` :
    `<div class="kids">${kids.map((c) => `<a href="${nodeUrl(c)}" class="kid">${mark(ownStatus(c))}<span class="${c.level === "sample" ? "mono" : ""} ellip">${esc(c.level === "sample" ? c.name.slice(0, 3) + " · " + c.sub : c.name + " · " + c.sub)}</span><span class="faint">${c.results[0] ? vlabel(c.results[0]) : ""}</span></a>`).join("")}</div>`;
  const usedBy = n.parent && n.parent.results[0] ? `<a href="${nodeUrl(n.parent)}">${n.parent.step} · ${esc(n.parent.name)} · ${vlabel(n.parent.results[0])}</a>` : n.parent ? `<span class="faint">no ${n.parent.step} on ${esc(n.parent.name)} yet</span>` : `<span class="faint">top level</span>`;
  const right = `
    <section><h4>Made from</h4>${n.level === "sample" || n.level === "reaction" ? made : `<div class="faint" style="font-size:12px;margin-bottom:4px">${kids.length} ${LEVEL[kids[0]?.level] || ""}s${cur ? ", most recent results" : ""}</div>${made}`}</section>
    <section><h4>Used by</h4>${usedBy}</section>
    ${cur ? `<section><h4>QC</h4>${cur.qc.status === "completed" ? `<span class="muted">${mark("completed")} passed${cur.qc.checks.length ? ` · ${cur.qc.checks.length} checks` : ""}</span>` : cur.qc.checks.map((c) => `<div>${mark(c.level === "ok" ? "completed" : "completed_with_warnings")} ${c.name} <b class="tabnum">${c.value}</b> <span class="faint">warn below ${c.warn}</span></div>`).join("")}</section>
    <details><summary>Settings and details</summary><table class="t" style="margin-top:6px">${Object.entries(cur.settings).flatMap(([k, v]) => typeof v === "object" && !Array.isArray(v) ? Object.entries(v) : [[k, v]]).map(([k, v]) => `<tr><td class="muted">${k}</td><td class="mono ellip" style="max-width:140px">${esc(Array.isArray(v) ? v.join(", ") : v)}</td></tr>`).join("")}
      <tr><td class="muted">made</td><td>${ago(cur.created_at)}</td></tr><tr><td class="muted">id</td><td class="mono ellip" style="max-width:140px" title="${cur.id}">${cur.id}</td></tr></table></details>` : ""}
    <div style="margin-top:auto" class="col">
      ${n.step !== "tempgrad" || n.kind === "time" ? `<button class="btn" data-act="openrun" data-step="${n.step}" data-on="${n.level}/${n.key}">Re-run ${(STEPNAME[n.step] || n.step).toLowerCase()}…</button>` : ""}
      ${cur ? `<div class="faint" style="font-size:11px">Re-running with other settings makes ${people[state.me].netid} v${rs.filter((r) => r.owner === state.me).length + 1}. <kbd>A</kbd> accept · <kbd>N</kbd> next to review.</div>` : ""}</div>`;

  const film = sibs.length > 1 ? sibs.map((s) => { const r0 = s.results[0];
    const sp = r0?.payload?.reactivity ? spark(r0.payload.reactivity.modrate.slice(19), 90, 22) : r0?.payload?.sites ? spark(r0.payload.sites.map((d) => (d.log_kobs ?? d.tm_c / 5) + 20), 90, 22) : `<div style="height:22px"></div>`;
    return `<a href="${nodeUrl(s)}" class="${s === n ? "on" : ""}"><span class="lbl ellip">${esc(s.level === "sample" ? s.name.slice(0, 3) : s.level === "series" ? s.name.replace(/^4U_wt · pH6.5_A · /, "") : s.name)}</span><span class="fl">${mark(ownStatus(s))}${r0?.pick === "picked" ? " ⚑" : ""}</span><div class="faint" style="font-size:11px">${esc(s.sub)}</div>${sp}</a>`; }).join("") : "";

  reviewRightHtml = right;
  return `<div class="rv">
    <section class="rv-main">
      <div class="rv-head">${reviewBack}
        <div class="row between" style="margin-top:4px"><div class="row" style="gap:10px"><h1>${esc(n.level === "sample" ? n.name : n.name)}</h1><span class="tag">${n === EP ? "Group fit" : STEPNAME[n.step] || n.step}</span><span class="faint">${n === EP ? "group · varies temperature" : LEVEL[n.level]}${n.sub ? " · " + esc(n.sub) : ""}</span></div>
        ${cur ? `<div class="row" style="gap:8px;position:relative">${cmpR ? `<span class="muted">vs <b>${vlabel(cmpR)}</b> <a href="#" data-q="cmp=">×</a></span>` : ""}
          <button class="btn vbtn" data-act="vmenu">${vlabel(cur)}${rs.length > 1 ? ` <span class="faint">of ${rs.length}</span> ▾` : ""}</button>${mark(cur.qc.status)}${vmenu}</div>` : ""}</div>
      </div>
      <div class="pane" style="padding-top:12px;flex:1">${seqStrip(n, seqs, seqK)}${cur ? verdictBar(n, seqK, cur) : ""}${cur && n.level === "group" && n.step === "timecourse" ? kdegCard(n, cur) + residGrid(n, cur) : ""}${main}</div>
      ${film ? `<div class="film">${film}</div>` : ""}
    </section>
    </div>`;
}

/* tempgrad in arrhenius mode: Ea per site, and ln k vs 1/T with the fitted line */
function plotArrheniusResult(r, q, cmpR) {
  const R = 1.987e-3, sites = r.payload.sites, sel = +(q.site || 9), d = sites.find((x) => x.site === sel) || sites[0];
  const W = 640, H = 230, L = 56, top = 12, bot = H - 40;
  const xs = (k) => L + 8 + k * ((W - L - 24) / Math.max(1, sites.length - 1));
  const eas = sites.map((s) => s.activation_energy_kcal_per_mol), ys = scale(0, Math.ceil(Math.max(...eas) / 5) * 5, bot, top);
  const svg1 = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${yAxis(ys, nice(0, ys.inv(top), 4), L - 4, W - 10, (v) => v, "Ea (kcal/mol)")}
    ${sites.map((s, k) => `<g ${tipAttr(`<b>${ntName(s.base)}${s.site}</b><br>E<sub>a</sub> ${s.activation_energy_kcal_per_mol} kcal/mol<br>ln A ${s.ln_prefactor}`)} data-act="site" data-site="${s.site}" style="cursor:pointer"><circle cx="${xs(k)}" cy="${ys(s.activation_energy_kcal_per_mol)}" r="${s === d ? 6 : 4.5}" fill="${ntColor(s.base)}" stroke="${s === d ? "var(--ink)" : "var(--surface)"}" stroke-width="2"/>${k % 3 === 0 ? `<text x="${xs(k)}" y="${bot + 16}" text-anchor="middle" class="tabnum">${s.site}</text>` : ""}</g>`).join("")}<text x="${(L + W) / 2}" y="${bot + 32}" text-anchor="middle">site</text></svg>`;
  const pts = r.uses.map((u) => resById[u.id]).filter((x) => x && x.step === "timecourse").map((tc) => { const s = tc.payload.sites.find((x) => x.site === d.site); return s && { T: tc.payload.temperature_c, lnk: s.log_kobs, err: s.log_kobs_err, tc }; }).filter(Boolean);
  const invT = (T) => 1000 / (T + 273.15), line = (T) => d.ln_prefactor - d.activation_energy_kcal_per_mol / (R * (T + 273.15));
  const lo = Math.min(...pts.map((p) => p.lnk - p.err), line(5), line(40)), hi = Math.max(...pts.map((p) => p.lnk + p.err), line(5), line(40));
  const xa = scale(invT(45), invT(5), L, W - 16), ya = scale(lo - 0.3, hi + 0.3, bot, top);
  const svg2 = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${yAxis(ya, nice(lo - 0.3, hi + 0.3, 4), L - 4, W - 16, (v) => v, "ln k")}
    ${[3.2, 3.3, 3.4, 3.5, 3.6].map((t) => `<text x="${xa(t)}" y="${bot + 16}" text-anchor="middle" class="tabnum">${t.toFixed(1)}</text>`).join("")}<text x="${(L + W) / 2}" y="${bot + 32}" text-anchor="middle">1000 / T (1/K)</text>
    <path d="M${xa(invT(40))},${ya(line(40))}L${xa(invT(8))},${ya(line(8))}" stroke="var(--s1)" stroke-width="2"/>
    ${pts.map((p) => `<g ${tipAttr(`<b>${p.T} °C</b> · timecourse ${vlabel(p.tc)}<br>ln k ${p.lnk.toFixed(2)} ± ${p.err.toFixed(2)}`)}><line x1="${xa(invT(p.T))}" x2="${xa(invT(p.T))}" y1="${ya(p.lnk - p.err)}" y2="${ya(p.lnk + p.err)}" stroke="var(--s1)" stroke-opacity=".5" stroke-width="1.5"/><circle cx="${xa(invT(p.T))}" cy="${ya(p.lnk)}" r="5" fill="var(--s1)" stroke="var(--surface)" stroke-width="2"/></g>`).join("")}</svg>`;
  return `<div class="col" style="gap:16px">${plotFrame("ea", "Activation energy along the sequence", `arrhenius fit, ${sites.length} sites · click a site`, `<div class="legend">${["A", "C", "G", "U"].map((b) => `<span style="--c:var(--nt-${b})">${b}</span>`).join("")}</div>` + svg1)}
    ${plotFrame("arr2", `Temperature dependence · ${ntName(d.base)}${d.site}`, `ln k vs 1/T · E<sub>a</sub> ${d.activation_energy_kcal_per_mol} kcal/mol, ln A ${d.ln_prefactor}`, svg2)}</div>`;
}

function plotNmrReaction(r, n) {
  const k = r.payload.k_per_s, tMax = 5 / k, W = 560, H = 220, L = 56, top = 12, bot = H - 40;
  const xs = scale(0, tMax / 3600, L, W - 16), ys = scale(0, 1.05, bot, top);
  let path = ""; for (let i = 0; i <= 80; i++) { const t = (tMax * i) / 80; path += (i ? "L" : "M") + xs(t / 3600).toFixed(1) + "," + ys(Math.exp(-k * t)).toFixed(1); }
  const pts = Array.from({ length: 14 }, (_, i) => { const t = (tMax * (i + 0.5)) / 14; return [t, Math.exp(-k * t) + Math.sin(i * 7.3) * 0.02]; });
  return plotFrame("nmrr", "NMR trace and fit", `${n.parent.name} · ${n.name} · synthetic trace`, `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${yAxis(ys, [0, 0.25, 0.5, 0.75, 1], L - 4, W - 16, (v) => v.toFixed(2), "fraction remaining")}
    ${nice(0, tMax / 3600, 6).map((t) => `<text x="${xs(t)}" y="${bot + 16}" text-anchor="middle" class="tabnum">${t}</text>`).join("")}<text x="${(L + W) / 2}" y="${bot + 32}" text-anchor="middle">time (h)</text>
    <path d="${path}" fill="none" stroke="var(--s1)" stroke-width="2"/>${pts.map(([t, y]) => `<circle cx="${xs(t / 3600)}" cy="${ys(y)}" r="4.5" fill="var(--s1)" stroke="var(--surface)" stroke-width="2"/>`).join("")}</svg>
    <div class="muted">k = ${fmtK(k)} ± ${r.payload.k_err_per_s.toExponential(1)}</div>`);
}

/* ---------------- create: five steps, problems where they happen ---------------- */
const CSTEPS = [["source", "Source", "86 FASTQ pairs"], ["names", "Names", "85 of 86 read"], ["details", "Details", "1 value to fix"], ["groups", "Reaction groups", "12 groups"], ["create", "Create", ""]];
const draft = { pattern: "{num}-{construct}-{temp}c-{group}-{tp}-{treated}", reg_added: false };
function parseName(n) {
  const m = n.replace(/_/g, "-").match(/^(\d+)-(fourU|EKC)-(WT)-?(\d+)c-([a-z]+|endpt)-?(\d)?-?([pm])$/i);
  return m ? { num: m[1], construct: m[3], temp: m[4], group: m[5], tp: m[6] || "–", treated: m[7] } : null;
}
function viewCreate(q) {
  cliCmd = "nerd create samples ~/LucksLab Dropbox/EKC/seq/fourU_DMS";
  const step = q.step || "names", ro = !isOwner();
  const names = F.inputs.samples.map((s) => s.name).concat(["fourU_WT_80c_ctrl"]);
  const issues = { names: 1, details: draft.reg_added ? 0 : 1 };
  let body = "";
  if (step === "source") body = `<h2>Where are the reads?</h2><div class="col" style="max-width:640px">
      <label class="srow"><span class="k">FASTQ folder</span><span class="row" style="gap:6px"><input class="input mono grow" value="~/LucksLab Dropbox/EKC/seq/fourU_DMS"><button class="btn">Choose…</button></span><span class="faint h">or a Quest path: /projects/p31234/…</span></label>
      <div class="faint">Or start from <a href="#">a sample sheet (CSV)</a> or <a href="#">an earlier recipe</a>.</div>
      <div class="notice">${mark("completed")} 172 files, 86 pairs found.</div></div>`;
  else if (step === "names") {
    const parsed = names.map((n) => [n, parseName(n)]), ok = parsed.filter((p) => p[1]).length, only = q.only === "bad";
    body = `<h2>How are the files named?</h2><p class="muted">nerd guessed this pattern from the names. Edit it and the table follows.</p>
      <input class="input mono" style="font-size:14px;width:100%" value="${esc(draft.pattern)}" ${ro ? "disabled" : ""}>
      <div class="row" style="margin:10px 0"><span>${ok === names.length ? mark("completed") : mark("completed_with_warnings")} ${ok} of ${names.length} names read</span>${ok < names.length ? `<a href="#" data-q="only=${only ? "" : "bad"}">${only ? "show all" : `show the ${names.length - ok} not read`}</a>` : ""}</div>
      <div class="tablewrap" style="max-height:520px"><table class="t"><thead><tr><th>File</th>${["num", "construct", "temp", "group", "tp", "treated"].map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>
      ${parsed.filter((p) => !only || !p[1]).map(([n, p]) => `<tr><td class="mono">${esc(n)}</td>${p ? ["num", "construct", "temp", "group", "tp", "treated"].map((c) => `<td class="mono">${esc(p[c])}</td>`).join("") : `<td colspan="6">${mark("failed")} <span class="muted">"ctrl" isn't a time point. <a href="#">Leave this file out</a> · <a href="#">fill by hand</a></span></td>`}</tr>`).join("")}
      </tbody></table></div>`;
  } else if (step === "details") {
    body = `<h2>What was in each reaction?</h2><p class="muted">Select rows and set a column for all of them, or edit a cell. Values come from the lab registry.</p>
      <div class="row" style="margin-bottom:8px;gap:6px"><span class="faint">12 selected:</span><select class="input sm"><option>probe</option><option>buffer</option><option>additive</option><option>sequencing run</option></select><select class="input sm"><option>DMS</option></select><button class="btn sm">Set</button></div>
      <div class="tablewrap" style="max-height:540px"><table class="t sheet"><thead><tr><th style="width:24px"></th>${["name", "probe", "conc", "buffer", "additives", "sequencing run", "time"].map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>
      ${F.inputs.samples.slice(0, 24).map((s, i) => `<tr class="${i < 12 ? "sel" : ""}"><td style="padding:0 6px"><input type="checkbox" ${i < 12 ? "checked" : ""}></td><td><div class="mono">${esc(s.name)}</div></td><td><div contenteditable="${!ro}">DMS</div></td><td><div class="tabnum">${fmtConc(s.probe_concentration_m)}</div></td><td><div>${buffers[s.buffer].disp_name}</div></td>
        <td class="${i === 5 && !draft.reg_added ? "bad" : ""}" style="position:relative">${i === 5 ? (draft.reg_added ? `<div>MgCl2 1 mM</div>` : `<div data-act="regpop">MgCl2 1 mM ▾</div>${q.pop ? `<div class="pop"><b>MgCl2 isn't in the lab registry.</b><div class="faint">Kind: metal · unit: M</div><div class="row" style="margin-top:8px;gap:6px"><button class="btn sm primary" data-act="addreg">Add to registry</button><button class="btn sm" data-q="pop=">Cancel</button></div></div>` : ""}`) : `<div class="faint">–</div>`}</td>
        <td><div class="mono" style="font-size:11px">${runs[s.sequencing_run].name.slice(0, 18)}…</div></td><td><div class="tabnum">${fmtTime(s.reaction_time_s)}</div></td></tr>`).join("")}</tbody></table></div>`;
  } else if (step === "groups") {
    body = `<h2>Which samples belong together?</h2><p class="muted">A reaction group varies one thing. nerd proposed these from the names.</p>
      <div class="tablewrap"><table class="t"><thead><tr><th>Group</th><th>Varies</th><th>Fixed</th><th>Ladder</th></tr></thead><tbody>${groups.map((g) => `<tr><td class="mono"><b>${g.label}</b></td><td>${g.varies}</td><td class="muted">${g.varies === "time" ? g.fixed.temperature_c + " °C" : "600 s"}</td>
        <td><span class="faint tabnum" style="font-size:12px">${g.sample_ids.map((i) => samples[i]).map((s) => (g.varies === "time" ? (s.treated ? fmtTime(s.reaction_time_s) : "(−)") : s.temperature_c + "°")).join(" · ")}</span></td></tr>`).join("")}</tbody></table></div>
      <div class="faint" style="margin-top:6px">Select groups to merge or split them; drag a sample to move it.</div>`;
  } else {
    const blocking = (issues.names ? 1 : 0) + (issues.details ? 1 : 0);
    body = `<h2>Create</h2>
      ${blocking ? `<div class="col" style="gap:6px;margin-bottom:16px">${issues.names ? `<a class="notice warn" href="#/p/${PROJECT}/import?step=names&only=bad">1 file name not read: it will be left out. Fix →</a>` : ""}${issues.details ? `<a class="notice fail" href="#/p/${PROJECT}/import?step=details">1 additive not in the registry. Fix →</a>` : ""}</div>` : ""}
      <div style="font-size:28px;font-weight:600">${F.inputs.samples.length} samples in ${groups.length} reaction groups</div>
      <div class="muted">3 sequencing runs · both FASTQ files found for every sample · one construct, one buffer, DMS</div>
      <div class="row" style="margin-top:18px"><button class="btn primary" ${ro || issues.details ? "disabled" : ""} data-act="createall">Create all</button><span class="faint">${issues.details ? "Fix the registry entry first." : "All or nothing."}</span></div>`;
  }
  return `<div class="split" style="margin:-24px"><aside class="side">
    <div class="faint" style="font-size:12px">New samples · draft saved 2 min ago</div>
    <nav class="stepper" style="margin-top:10px">${CSTEPS.map(([id, t, sub], i) => { const iss = issues[id]; const done = !iss && i < CSTEPS.findIndex((s) => s[0] === step); return `<a href="#/p/${PROJECT}/import?step=${id}" class="${step === id ? "on" : ""} ${iss ? "issue" : done ? "done" : ""}"><span class="n">${iss ? "!" : done ? "✓" : i + 1}</span><span>${t}<small>${id === "details" && draft.reg_added ? "ready" : sub}</small></span></a>`; }).join("")}</nav>
    <div class="faint" style="font-size:11px;margin-top:16px">The same draft opens in a terminal with <span class="mono">nerd create samples</span>.</div>
    <div class="navlist" style="margin-top:16px"><a href="#">NMR reactions</a><a href="#">Edit existing inputs</a></div>
    </aside><section class="pane">${ro ? `<div class="notice lock" style="margin-bottom:14px">Only ${people[F.inputs.owner].netid} can change inputs in this experiment.</div>` : ""}${body}
    <div class="row between" style="margin-top:20px">${(() => { const i = CSTEPS.findIndex((s) => s[0] === step); return `${i > 0 ? `<a class="btn ghost" href="#/p/${PROJECT}/import?step=${CSTEPS[i - 1][0]}">← ${CSTEPS[i - 1][1]}</a>` : "<span></span>"}${i < CSTEPS.length - 1 ? `<a class="btn" href="#/p/${PROJECT}/import?step=${CSTEPS[i + 1][0]}">${CSTEPS[i + 1][1]} →</a>` : ""}`; })()}</div></section></div>`;
}

/* ---------------- save to lab: grouped by step ---------------- */
function viewSaveToLab(q) {
  cliCmd = "nerd lab save";
  const mine = results.filter((r) => r.owner === state.me && r.pick === "picked" && !r.saved_to_lab && inSaveScope(r));
  const by = {}; mine.forEach((r) => (by[r.step] = by[r.step] || []).push(r));
  const open = new Set((q.open || "").split(",").filter(Boolean));
  const usesSummary = (list) => { const u = list.flatMap((r) => r.uses.filter((x) => x.kind === "result").map((x) => resById[x.id])).filter(Boolean); const n = new Set(u.map((x) => x.id)).size, inLab = u.filter((x) => x.saved_to_lab).length; return n ? `brings ${n} result${n > 1 ? "s" : ""} it uses${inLab ? ` (${inLab} already in lab)` : ""} + inputs` : "brings its inputs"; };
  return `<div class="row between" style="margin-bottom:16px"><div><h1>Save to lab${saveScope ? ` <span class="tag">in ${esc(saveScope.name.slice(0, 24))}</span> <a href="#/p/${PROJECT}/save" style="font-size:12px;font-weight:400">whole experiment</a>` : ""}</h1><div class="muted">Your picked results that are not in the lab yet. Each brings what it uses, so the saved copy is complete. Saved results are final.</div></div><a href="#/p/${curExp}/interpret" class="btn ghost">Interpret saved results →</a></div>
    ${mine.length ? `<div class="tablewrap" style="max-width:900px"><table class="t">${Object.entries(by).map(([step, list]) => `
      <tr class="click grp" data-q="open=${[...(open.has(step) ? [...open].filter((x) => x !== step) : [...open, step])].join(",")}"><td style="width:28px"><input type="checkbox" checked></td><td><span class="caret">${open.has(step) ? "▾" : "▸"}</span> <b>${list.length} ${step}</b></td><td class="muted">${usesSummary(list)}</td><td>${list.some((r) => r.qc.status !== "completed") ? mark("completed_with_warnings") : ""}</td></tr>
      ${open.has(step) ? list.map((r) => { const n = nodeOf(r); return `<tr><td></td><td style="padding-left:34px"><a href="${n ? nodeUrl(n, "?r=" + sid6(r.id)) : "#"}">${esc(n ? n.name : subjectName(r))}</a> <span class="faint">${vlabel(r)}</span></td><td class="muted">${usesSummary([r])}</td><td>${mark(r.qc.status)}</td></tr>`; }).join("") : ""}`).join("")}</table></div>
      <div class="row" style="margin-top:14px"><button class="btn primary" data-act="savelab">Save ${mine.length} results to lab</button></div>`
      : `<div class="empty"><div class="big">⚑</div>Nothing picked and unsaved.<br><span class="faint">Pick results in Process with <kbd>P</kbd>.</span></div>`}`;
}

/* ---------------- interactions ---------------- */
function toast(html, ms = 4200) { const el = document.createElement("div"); el.className = "toast"; el.innerHTML = html; $("#toasts").append(el); setTimeout(() => el.remove(), ms); }
function setPick(r, v) { if (!r) return; if (r.owner !== state.me) return toast(`<span>🔒</span><div>Only <b>${people[r.owner].netid}</b> can mark this result.</div>`); r.pick = v; render(); }
function hideTip() { $("#tip").style.display = "none"; }
function openRun(step, keys) { const { q } = parse(); state.tray = false; setQ({ run: step, on: keys.join(","), uses: "", all: "", set: "", ex: "", where: "" }); }
document.addEventListener("mouseover", (e) => { const t = e.target.closest("[data-tip]"), tip = $("#tip"); if (!t) return hideTip(); tip.innerHTML = t.getAttribute("data-tip"); tip.style.display = "block"; });
document.addEventListener("mousemove", (e) => { const tip = $("#tip"); if (tip.style.display === "block") { tip.style.left = Math.min(e.clientX + 14, innerWidth - 270) + "px"; tip.style.top = e.clientY + 14 + "px"; } });
document.addEventListener("click", (e) => {
  if (state.vmenu && !e.target.closest(".vmenu") && !e.target.closest("[data-act=vmenu]")) { state.vmenu = false; render(); }
  const a = e.target.closest("[data-act]");
  const qEl = e.target.closest("[data-q]");
  if (qEl) { e.preventDefault(); if (a?.dataset.act === "closev") state.vmenu = false; const i = qEl.dataset.q.indexOf("="); setQ({ [qEl.dataset.q.slice(0, i)]: qEl.dataset.q.slice(i + 1) }); return; }
  if (!a) return;
  const act = a.dataset.act, { q } = parse();
  if (act === "theme") { state.theme = state.theme === "light" ? "dark" : "light"; render(); }
  else if (act === "tray") { e.preventDefault(); state.rightCollapsed = false; state.rsec.tasks = true; state.trayTask = (tasks.find((t) => t.state === "failed") || {}).id; render(); }
  else if (act === "lcol") { state.leftCollapsed = !state.leftCollapsed; render(); }
  else if (act === "rcol") { state.rightCollapsed = !state.rightCollapsed; render(); }
  else if (act === "ltoggle") { state.lopen.has(a.dataset.key) ? state.lopen.delete(a.dataset.key) : state.lopen.add(a.dataset.key); render(); }
  else if (act === "rsec") { state.rsec[a.dataset.id] = !state.rsec[a.dataset.id]; render(); }
    else if (act === "traytask") { if (e.target.closest("a,button")) return; state.trayTask = state.trayTask === a.dataset.id ? null : a.dataset.id; render(); }
  else if (act === "closetray") { state.tray = false; }
  else if (act === "toggle") { const o = openSet(q); o.has(a.dataset.key) ? o.delete(a.dataset.key) : o.add(a.dataset.key); setQ({ open: [...o].join(",") || "-" }); }
  else if (act === "sel") { selection.has(a.dataset.k) ? selection.delete(a.dataset.k) : selection.add(a.dataset.k); render(); }
  else if (act === "clearsel") { selection.clear(); render(); }
  else if (act === "openrun") openRun(a.dataset.step, a.dataset.on ? [a.dataset.on] : [...selection]);
  else if (act === "closerun") setQ({ run: "", on: "", uses: "", all: "", set: "", ex: "", where: "" });
  else if (act === "fixrun") openRun("timecourse", ["group/80_3"]);
  else if (act === "vmenu") { state.vmenu = !state.vmenu; render(); }
  else if (act === "cyclepick") { const r = resById[a.dataset.id]; setPick(r, r.pick === "picked" ? "rejected" : r.pick === "rejected" ? null : "picked"); }
  else if (act === "togglebase") { const h = new Set((q.hide || "").split(",").filter(Boolean)); h.has(a.dataset.b) ? h.delete(a.dataset.b) : h.add(a.dataset.b); setQ({ hide: [...h].join(",") }); }
  else if (act === "site") setQ({ site: a.dataset.site });
  else if (act === "copy") toast(`<span>⧉</span><div>Copied ${a.dataset.what} for this plot.</div>`);
  else if (act === "regpop") setQ({ pop: q.pop ? "" : 1 });
  else if (act === "addreg") { draft.reg_added = true; toast(`${mark("completed")}<div>Added <b>MgCl2</b> to the lab registry.</div>`); setQ({ pop: "" }); }
  else if (act === "createall") toast(`${mark("completed")}<div><b>Created ${F.inputs.samples.length} samples</b><br><a href="#/p/${PROJECT}/count?f=notrun">Count them →</a></div>`, 7000);
  else if (act === "savelab") { const mine = results.filter((r) => r.owner === state.me && r.pick === "picked" && !r.saved_to_lab); mine.forEach((r) => (r.saved_to_lab = true)); toast(`${mark("completed")}<div><b>Saved ${mine.length} results to lab</b><br><a href="#/lab?tab=saved">See them</a></div>`); render(); }
  else if (act === "cmpother") { e.preventDefault(); toast(`<span>⇄</span><div>Opens a picker of results at this level from any ${LEVEL[reviewNode.level]}, person or version.</div>`); }
  else if (act === "submit") {
    const onKeys = (q.on || "").split(",").filter(Boolean), on = [...new Set(onKeys.map((k) => nodes[k.split("#")[0]]).filter(Boolean))];
    const step = a.dataset.step, subjects = step === "mut_count" ? onKeys.flatMap((k) => { const n = nodes[k.split("#")[0]]; return !n ? [] : n.level === "sample" ? [n] : n.children; }) : on;
    const t = { id: "tsk_new" + Date.now(), step, owner: state.me, executor: a.dataset.where, state: "queued", scope: on.map((n) => n.level === "sample" ? n.name.slice(0, 3) : n.name).join(", "), result_count: 0, message: "", created_at: "2024-11-30T22:29:00Z", nodes: subjects.map((n) => n.level + "/" + n.key), link: nodeUrl(subjects[0]) };
    tasks.push(t); selection.clear();
    setQ({ run: "", on: "", uses: "", all: "", set: "", ex: "", where: "" });
    toast(`${mark("queued")}<div><b>${step}</b> submitted on ${esc(t.scope)}<br><span class="muted">It runs in the background; you'll get a notice when it finishes.</span></div>`);
    setTimeout(() => { t.state = "running"; t.prog = 0.2; render(); }, 1500);
    setTimeout(() => { t.prog = 0.7; render(); }, 3800);
    setTimeout(() => { t.state = "completed"; t.result_count = subjects.length; render(); toast(`${mark("completed")}<div><b>${step} finished</b> on ${esc(t.scope)}<br><a href="${t.link}">Review ${t.result_count} result${t.result_count > 1 ? "s" : ""}</a></div>`, 8000); }, 6000);
  }
  else if (act === "finishsetup") { state.firstRunDone = true; go("/"); }
  else if (act === "resetsetup") state.firstRunDone = false;
  else if (act === "sshtest" || act === "sshtest2") { const id = act === "sshtest" ? "#sshres" : "#sshres2"; $(id).innerHTML = st("running", "connecting…"); setTimeout(() => { $(id).innerHTML = act === "sshtest" ? st("failed", "Needs a one-time login") : st("completed", "ok · 0.8 s"); if (act === "sshtest") $("#sshhelp").innerHTML = `<div class="notice warn" style="margin-top:8px">Quest asks for Duo the first time. Open Terminal, run <span class="mono">ssh quest</span>, approve the push, then test again.</div>`; }, 1100); }
  else if (act === "openfolder" || act === "newproject") toast(`<span>📁</span><div>${act === "newproject" ? "Pick an empty folder and name the project. You will own it." : "Pick a folder that contains <span class=mono>.nerd/</span>."}</div>`);
  else if (act === "cli") { toast(`<span>⧉</span><div>Copied <span class="mono">${esc(cliCmd)}</span></div>`); }
});
document.addEventListener("change", (e) => {
  const a = e.target.closest("[data-act]"), { q } = parse();
  if (e.target.matches("[data-set]")) { const set = q.set ? Object.fromEntries(q.set.split(";").map((kv) => kv.split(":"))) : {}; set[e.target.dataset.set] = e.target.value; setQ({ set: Object.entries(set).map(([k, v]) => k + ":" + v).join(";") }); return; }
  if (!a) return;
  if (a.dataset.act === "viewas") { state.me = a.value; render(); }
  else if (a.dataset.act === "pick-site") setQ({ site: a.value });
  else if (a.dataset.act === "ex") { const ex = new Set((q.ex || "").split(",").filter(Boolean)); a.checked ? ex.delete(a.dataset.k) : ex.add(a.dataset.k); setQ({ ex: [...ex].join(",") }); }
  else if (a.dataset.act === "fstep") setQ({ fstep: a.value });
  else if (a.dataset.act === "labsel") { const s = new Set((q.sel || "").split(",").filter(Boolean)); a.checked ? s.add(a.dataset.id) : s.delete(a.dataset.id); setQ({ sel: [...s].join(",") }); }
});
document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, textarea, select, [contenteditable=true]")) return;
  const k = e.key, { parts } = parse();
  if (k === "Escape") { const { q } = parse(); if (q.run) return setQ({ run: "", on: "" }); state.tray = false; state.vmenu = false; render(); return; }
  if (reviewNode) {
    const lk = k.toLowerCase();
    if (lk === "p") return setPick(reviewCurrent, "picked");
    if (lk === "x") return setPick(reviewCurrent, "rejected");
    if (lk === "u") return setPick(reviewCurrent, null);
    const i = reviewSibs.indexOf(reviewNode);
    if (k === "ArrowRight" && reviewSibs[i + 1]) { e.preventDefault(); location.hash = nodeUrl(reviewSibs[i + 1]).slice(1) + (parse().q.site ? "&site=" + parse().q.site : ""); }
    if (k === "ArrowLeft" && i > 0) { e.preventDefault(); location.hash = nodeUrl(reviewSibs[i - 1]).slice(1) + (parse().q.site ? "&site=" + parse().q.site : ""); }
    if (k === "ArrowUp" && reviewNode.parent) { e.preventDefault(); location.hash = nodeUrl(reviewNode.parent).slice(1); }
    if (k === "ArrowDown" && reviewNode.children[0]) { e.preventDefault(); location.hash = nodeUrl(reviewNode.children[0]).slice(1); }
  }
  if (k === "[") { state.leftCollapsed = !state.leftCollapsed; return render(); }
  if (k === "]") { state.rightCollapsed = !state.rightCollapsed; return render(); }
  if (k === "?") toast(`<div><b>Keys</b><br><kbd>←</kbd> <kbd>→</kbd> siblings · <kbd>↑</kbd> up a level · <kbd>↓</kbd> down a level<br><kbd>P</kbd> pick · <kbd>X</kbd> reject · <kbd>U</kbd> unmark<br><kbd>[</kbd> left sidebar · <kbd>]</kbd> right panel · <kbd>Esc</kbd> close</div>`, 6000);
});

/* background: the running Quest task finishes after a while (unchanged from v1, which worked) */
setTimeout(() => {
  const t = tasks.find((x) => x.state === "running" && x.id.startsWith("tsk_0193")); if (!t) return;
  t.state = "awaiting"; render(); toast(`${mark("queued")}<div><b>mut_count on 70_3</b>: Quest jobs finished, collecting results…</div>`);
  setTimeout(() => { t.state = "completed"; t.result_count = 7; t.link = nodeUrl(nodes["group/70_3"].children[0]); render(); toast(`${mark("completed")}<div><b>jdl's mut_count finished</b> on 70_3<br><a href="${t.link}">Review 7 results</a></div>`, 8000); }, 3000);
}, 25000);

/* ======================================================================
 * v4 shell
 *   top bar   : where you are (project › group › reaction) and the modules, like Lightroom:
 *               Create | Analyze | Save. The module is what you do; the sidebar picks what you do it to.
 *   left      : projects as dropdowns, holding only the core entity: reaction groups › reactions,
 *               and reactions with no group straight under the project (NMR).
 *   right     : this result, tasks, to save, activity (kept from v3).
 * A reaction (one tube) has one or more sequencing samples (FASTQ pairs); mut_count is per sequencing sample.
 * ====================================================================== */
let reviewRightHtml = "", saveScope = null;
const inSaveScope = (r) => { const n = nodeOf(r); if (n && expOf(n) !== curExp) return false; if (!saveScope) return true; return !!n && pathOf(n).includes(saveScope); };
state.popen = new Set([PROJECT]);
state.lopen = new Set();
state.lfilter = "";
state.rsec = { details: true, tasks: true, picks: true, activity: true };

/* sequencing samples: the fixtures have one per reaction; the prototype adds a top-up run for 25_4 and 37_4 */
const RESEQ = new Set(["25_4", "37_4"]);
const topupRun = { id: "seq_topup", name: "241002_M05164_0171_000000000-LTOPU", date: "241002", sequencer: "MiSeq" };  // synthetic
function seqOf(n) {
  if (!n || n.level !== "sample") return [];
  const s = n.s, list = [{ key: "1", run: runs[s.sequencing_run], r1: s.r1, r2: s.r2, results: n.results }];
  if (s.treated && n.parent?.level === "group" && RESEQ.has(n.parent.key)) {
    const run = topupRun, tag = "_S" + (100 + parseInt(s.name, 10)) + "_";
    list.push({ key: "2", run, r1: s.r1.replace(/_S\d+_/, tag), r2: s.r2.replace(/_S\d+_/, tag), results: [], topup: true });
  }
  return list;
}
function seqStrip(n, seqs, seqK) {
  if (!seqs.length) return "";
  return `<div class="seqs"><span class="faint">Sequencing sample${seqs.length > 1 ? "s" : ""}</span>${seqs.map((x) => `<button class="seqb ${x.key === seqK ? "on" : ""}" ${seqs.length > 1 ? `data-q="seq=${x.key === "1" ? "" : x.key}"` : "disabled"}><b>#${x.key}</b> <span class="faint">${x.run.date} · ${x.run.sequencer}</span> ${x.results[0] ? `${mark(x.results[0].qc.status)} <span>${vlabel(x.results[0])}</span>` : `<span class="faint">no mut_count</span>`}</button>`).join("")}</div>`;
}

/* the sidebar's groups: time groups are group nodes; the endpoint group is its own series (its fit is tempgrad) */
const sideGroups = groups.map((g) => (g.varies === "time" ? nodes["group/" + g.label] : EP));
const sideLabel = (n) => n === EP ? epGroup.label : n.name;
const sideSub = (n) => n === EP ? "endpoint" : n.sub;
const rxLabel = (n) => n.level === "sample" ? `${n.name.slice(0, 3)} · ${n.sub}` : `${n.x.reaction_type} · ${n.name}`;
const nmrNodes = NMRS.flatMap((s) => s.children);
// other projects: names only (the prototype has no data for them)
const OTHER = {
  "SMF.03.002": { groups: ["0", "0.5", "2", "10", "50", "200"].flatMap((c) => [20, 25, 37, 45].map((t) => ({ label: `${c}uM_${t}`, sub: `${t} °C`, n: 9 }))), loose: [] },
  "JDL.01.004": { groups: [], loose: ["ATP", "GTP", "CTP", "UTP", "ATP", "GTP", "CTP"].flatMap((b, i) => [25, 37, 45].map((t) => `${b} add · ${t} °C · r${1 + (i >= 4)}`)).slice(0, 19) },
};

function render() {
  const { parts, q } = parse();
  document.documentElement.dataset.theme = state.theme;
  document.body.classList.toggle("lc", !!state.leftCollapsed);
  document.body.classList.toggle("rc", !!state.rightCollapsed);
  document.body.classList.toggle("setup", parts[0] === "setup");
  const view = $("#view"); view.className = ""; hideTip(); reviewRightHtml = ""; reviewNode = null; saveScope = null; state.onOverview = false;
  if (!state.firstRunDone && parts[0] !== "setup") return go("/setup");
  // v3 routes still used inside the views
  if (parts[0] === "p" && parts[2] === "review") { const n = nodes[parts[3] + "/" + parts[4]]; return location.replace(n ? nodeUrl(n) : `#/p/${parts[1]}/analyze`); }
  if (parts[0] === "p" && (!parts[2] || parts[2] === "overview")) return location.replace(`#/p/${parts[1]}/analyze${location.hash.includes("?") ? "?" + location.hash.split("?")[1] : ""}`);
  if (parts[0] === "p" && parts[2] === "lab") return location.replace(`#/p/${parts[1]}/save`);
  let html = "", ctx = { module: null, project: null, scope: null };
  if (parts[0] === "setup") { html = viewSetup(q); cliCmd = "nerd setup"; }
  else if (parts[0] === "p") {
    ctx.project = parts[1]; ctx.module = parts[2];
    curExp = parts[1];
    const scope = ctx.scope = EXPS[parts[1]]?.loaded ? scopeOf(q) : null;
    if (!EXPS[parts[1]]?.loaded) html = viewOtherProject(parts[1]);
    else if (ctx.module === "analyze") {
      if (scope) { html = viewReview(scope.level, scope.key, q, view); }
      else { state.onOverview = true; html = viewOverview(q); }
    } else if (ctx.module === "create") html = q.step ? viewCreate(q) : viewLibrary(scope, q);
    else { saveScope = scope; html = viewSaveToLab(q); }
  } else if (parts[0] === "lab") { ctx.module = q.tab === "registry" ? "registry" : "saved"; html = viewLabV1(q, view); cliCmd = "nerd lab list"; }
  else if (parts[0] === "settings") { ctx.module = "settings"; html = viewSettings(q); cliCmd = "nerd config where KEY"; }
  else { ctx.module = "home"; html = viewHome(q); cliCmd = "nerd project list"; }
  view.innerHTML = html;
  if (ctx.project) state.popen.add(ctx.project);
  if (ctx.scope && (ctx.scope.level === "group" || ctx.scope === EP) && gsOf(ctx.project).group === "rg") state.lopen.add(ctx.project + ":rg:" + sideLabel(ctx.scope));
  if (ctx.scope) { const r = ctx.scope.level === "sample" ? recOf(ctx.scope) : null, g = gsOf(ctx.project).group; if (r) state.lopen.add(ctx.project + ":" + g + ":" + (g === "rg" ? r.rg : g === "temp" ? r.temp + " °C" : r.probe)); }
  renderTop(ctx);
  renderLeft(ctx);
  renderRight(ctx);
  renderActionBar(parts, q);
  renderSheet(q);
  renderSearch(); renderNew();
}

/* ---------- top: identity, where you are, and the modules ---------- */
const MODULES = [["create", "Create"], ["analyze", "Analyze"], ["save", "Save"]];
const PLACE = { saved: "Lab · Saved results", registry: "Lab · Registry", settings: "Settings", home: "Experiments" };
function renderTop(ctx) {
  const active = tasks.filter((t) => ["running", "queued", "awaiting"].includes(t.state)).length;
  const inProj = !!EXPS[ctx.project]?.loaded, sc = ctx.scope;
  const crumb = ctx.project
    ? `<a href="#/p/${ctx.project}/${ctx.module || "analyze"}">${esc(ctx.project)}</a>${sc ? pathOf(sc).filter((n) => n.level !== "series" || n === sc || n === EP).map((n) => `<span class="sep">›</span><a href="${modUrl(ctx.module, n)}" class="${n === sc ? "cur" : ""}">${esc(n.level === "sample" ? n.name : n === EP ? epGroup.label : n.level === "reaction" ? rxLabel(n) : n.name)}</a>`).join("") : ""}${inProj && !isOwner() ? ` <span class="tag">collaborator</span>` : ""}`
    : `<span>${PLACE[ctx.module] || ""}</span>`;
  const plate = sc ? `<span class="lvl">${sc === EP ? "reaction group" : LEVEL[sc.level]}</span>` : ctx.project ? `<span class="lvl">experiment</span>` : "";
  $("#top").innerHTML = `<div class="crumb">${crumb}${plate}</div><span class="grow"></span>
    ${ctx.project ? `<nav class="mods">${MODULES.map(([m, l], i) => `${i ? `<span class="bar">|</span>` : ""}<a href="${inProj ? modUrl(m, sc) : `#/p/${ctx.project}/${m}`}" class="${ctx.module === m ? "on" : ""}">${l}</a>`).join("")}</nav>` : ""}
    <button class="btn ghost sm mono" data-act="cli" title="Command line: ${esc(cliCmd)} (click to copy)">›_</button>
    ${state.rightCollapsed ? `<button class="btn ghost sm" data-act="rcol" title="Open panel  ]">${active ? `<span class="mk run"></span>${active} running` : "Tasks"} ⇤</button>` : ""}`;
}

/* ---------- left: like the Claude app. New, Search, then experiments, then you ---------- */
const recOf = (n) => n.level === "sample"
  ? { node: n, num: n.name.slice(0, 3), rg: n.rg || (n.parent === EP ? epGroup.label : n.parent.key), temp: n.s.temperature_c, probe: probes[n.s.probe].disp_name, time: n.s.treated ? n.s.reaction_time_s : -1,
      sub: n.parent === EP ? `${n.s.temperature_c} °C` : n.s.treated ? fmtTime(n.s.reaction_time_s) : "untreated (−)", name: n.name }
  : { node: n, num: n.x.reaction_type, rg: null, temp: n.x.temperature_c, probe: probes[n.x.probe].disp_name, time: null, sub: n.name, name: rxLabel(n) + (n.sub ? " · " + n.sub : ""), flat: rxLabel(n) + (n.sub ? " · " + n.sub : "") };
const ladderT = [-1, 30, 120, 600, 1800, 3600, 7200, 14400, 28800];
const EXPS = {};
const addExp = (e) => (EXPS[e.id] = e);
addExp({ id: PROJECT, title: F.projects.projects[0].title, owner: F.inputs.owner, loaded: true, recs: () => [...sideGroups.flatMap((g) => g.children), CTRL].map(recOf) });
addExp({ id: NMRX, title: "fourU · DMS NMR kinetics: degradation and adduction", owner: F.inputs.owner, loaded: true, nmr: true, recs: () => nmrNodes.map(recOf) });
addExp({ id: "SMF.03.002", title: F.projects.projects.find((p) => p.id === "SMF.03.002").title, owner: "ppl_smf",
  recs: () => ["0", "0.5", "2", "10", "50", "200"].flatMap((c, ci) => [20, 25, 37, 45].flatMap((t, ti) => { const n = ci === 5 && ti >= 2 ? 1 : 9;
    return Array.from({ length: n }, (_, i) => { const num = String(100 + ci * 40 + ti * 10 + i).padStart(3, "0"), time = n === 1 ? 600 : ladderT[i];
      return { num, rg: `${c}uM_${t}`, temp: t, probe: "DMS", time, sub: time < 0 ? "untreated (−)" : fmtTime(time), name: `${num}-ZTP-${c}uM-${t}c` }; }); })) });
addExp({ id: "JDL.01.004", title: F.projects.projects.find((p) => p.id === "JDL.01.004").title, owner: "ppl_jdl", nmr: true,
  recs: () => ["ATP", "GTP", "CTP", "UTP", "ATP", "GTP", "CTP"].flatMap((b, i) => [25, 37, 45].map((t) => ({ num: b, rg: null, temp: t, probe: "DMS", time: null, name: `${b} add · ${t} °C · r${1 + (i >= 4)}`, flat: `${b} add · ${t} °C · r${1 + (i >= 4)}` }))).slice(0, 19) });
F.projects.projects.splice(1, 0, { id: NMRX, name: NMRX, title: EXPS[NMRX].title, owner: F.inputs.owner, path: "~/LucksLab Dropbox/EKC/EKC.07.00.002", last_activity: "2024-11-30T21:10:00Z", counts: { samples: 0, nmr_reactions: nmrRx.length, results: F.nmr.results.length }, running_tasks: 0, picked_not_saved: 0 });

const GROUP_BY = [["rg", "Reaction group"], ["temp", "Temperature"], ["probe", "Probe"], ["none", "None"]];
const SORT_BY = [["name", "Name"], ["temp", "Temperature"], ["time", "Reaction time"], ["added", "Newest first"]];
state.gs = {}; state.gsOpen = null; state.umenu = false; state.newOpen = false; state.searchOpen = false; state.sq = ""; state.si = 0;
const gsOf = (id) => state.gs[id] || { group: "rg", sort: "name" };
const cmpBy = (sort) => (a, b) => sort === "temp" ? a.temp - b.temp || a.num.localeCompare(b.num, undefined, { numeric: true })
  : sort === "time" ? (a.time ?? 1e9) - (b.time ?? 1e9) || a.num.localeCompare(b.num, undefined, { numeric: true })
  : sort === "added" ? b.num.localeCompare(a.num, undefined, { numeric: true }) : (a.flat || a.num).localeCompare(b.flat || b.num, undefined, { numeric: true }) || (a.temp - b.temp);
// group reactions; a group of one is shown as the reaction itself
function groupRecs(recs, { group, sort }) {
  const cmp = cmpBy(sort), keyOf = { rg: (r) => r.rg, temp: (r) => `${r.temp} °C`, probe: (r) => r.probe, none: () => null }[group];
  const m = new Map(); recs.forEach((r, i) => { const k = keyOf(r); const key = k ?? "\0" + i; (m.get(key) || m.set(key, []).get(key)).push(r); });
  const out = [...m.entries()].map(([k, items]) => (items.sort(cmp), items.length === 1 ? { rec: items[0] } : { key: k, items }));
  const first = (x) => x.rec || x.items[0];
  const gcmp = group === "rg" && sort === "name" ? (a, b) => (a.key || first(a).rg || first(a).flat || "").localeCompare(b.key || first(b).rg || first(b).flat || "", undefined, { numeric: true }) : (a, b) => cmp(first(a), first(b));
  return out.sort(group === "temp" ? (a, b) => first(a).temp - first(b).temp || cmp(first(a), first(b)) : gcmp);
}
const groupNodeOf = (rg) => nodes["group/" + rg] || (rg === epGroup.label ? EP : null);

const initials = (id) => { const w = (people[id].name || people[id].netid).replace(/\./g, " ").split(/\s+/).filter(Boolean); return (w.length > 1 ? w[0][0] + w[w.length - 1][0] : w[0].slice(0, 2)).toUpperCase(); };
const avatar = (id) => `<span class="avatar" style="background:${PCOL[id] || "#888"};width:26px;height:26px;font-size:11px">${esc(initials(id))}</span>`;
let lastCtx = null;
function renderLeft(ctx) {
  lastCtx = ctx;
  const el = $("#left"), me = people[state.me];
  if (state.leftCollapsed) {
    el.innerHTML = `<div class="rail"><button class="ricon" data-act="lcol" title="Open sidebar  [">☰</button>
      <button class="ricon" data-act="newexp" title="New experiment">＋</button><button class="ricon" data-act="search" title="Search  /">⌕</button>
      <span style="height:8px"></span>${Object.values(EXPS).map((x) => `<a class="ricon ${ctx.project === x.id ? "on" : ""}" href="#/p/${x.id}/analyze" title="${x.id} · ${esc(x.title)}">${x.id.slice(0, 1)}${x.id.slice(-1)}</a>`).join("")}
      <span class="grow"></span><button class="ricon" data-act="umenu" title="${esc(me.name)}">${avatar(state.me)}</button></div>${userMenu(ctx)}`;
    return;
  }
  el.innerHTML = `<div class="lb-top"><a class="logo" href="#/">nerd</a><button class="btn ghost sm" data-act="lcol" title="Close sidebar  [">⇤</button></div>
    <div class="lnavs"><button class="lnav" data-act="newexp"><span class="ic">＋</span>New experiment</button>
    <button class="lnav" data-act="search"><span class="ic">⌕</span>Search<kbd>/</kbd></button></div>
    <div class="lh">Experiments</div>
    <div class="lb-scroll" id="ltree">${leftTree(ctx)}</div>
    <div class="lb-foot"><button class="ubtn ${state.umenu ? "on" : ""}" data-act="umenu">${avatar(state.me)}<span class="grow ellip" style="text-align:left"><b>${esc(me.name)}</b><span class="faint" style="display:block;font-size:11px">${me.netid} · Lucks lab</span></span><span class="faint">⚙</span></button></div>
    ${userMenu(ctx)}`;
}
function userMenu(ctx) {
  if (!state.umenu) return "";
  return `<div class="umenu"><a href="#/settings" class="${ctx.module === "settings" ? "on" : ""}">Settings</a><a href="#/lab" class="${ctx.module === "saved" ? "on" : ""}">Lab · saved results</a><a href="#/lab?tab=registry">Lab · registry</a><a href="#/">All experiments</a>
    <button data-act="theme">${state.theme === "light" ? "Dark" : "Light"} theme</button><hr>
    <div class="faint" style="font-size:11px;padding:4px 10px">Prototype · view as <select data-act="viewas">${Object.values(people).map((p) => `<option value="${p.id}" ${p.id === state.me ? "selected" : ""}>${p.netid}${p.id === F.inputs.owner ? " (owner)" : ""}</option>`).join("")}</select><br><a href="../prototype-v4/">v4</a> · <a href="../prototype-v3/">v3</a> · <a href="../prototype-v2/">v2</a></div></div>`;
}
function leftTree(ctx) {
  const sc = ctx.scope;
  const attn = (n) => { if (!n) return ""; const s = ownStatus(n); return ["completed_with_warnings", "failed", "running"].includes(s) ? mark(s) : ""; };
  const exp = (x) => {
    const open = state.popen.has(x.id), cur = ctx.project === x.id, gs = gsOf(x.id), recs = x.recs();
    const mod = cur && ctx.module ? ctx.module : "analyze";
    const href = (r) => r.node ? modUrl(mod, r.node) : `#/p/${x.id}/${mod}`;
    const rxRow = (r, depth, inGroup) => `<div class="ti ${r.node && sc === r.node ? "on" : ""}" style="padding-left:${10 + depth * 14}px"><span class="tc"></span><a href="${href(r)}" class="ellip" title="${esc(r.name)}">${esc(inGroup && gs.group === "rg" ? `${r.num} · ${r.sub}` : r.flat || `${r.num} · ${r.rg} · ${r.sub}`)}</a>${r.node && seqOf(r.node).length > 1 ? `<span class="cnt" title="${seqOf(r.node).length} sequencing samples">${seqOf(r.node).length}×</span>` : ""}${attn(r.node)}</div>`;
    let body = "";
    if (open) groupRecs(recs, gs).forEach((g) => {
      if (g.rec) { body += rxRow(g.rec, 0, false); return; }
      const gk = x.id + ":" + gs.group + ":" + g.key, gopen = state.lopen.has(gk), gn = gs.group === "rg" && x.loaded ? groupNodeOf(g.key) : null;
      const sub = gs.group === "rg" ? (gn ? (gn === EP ? "endpoint" : gn.sub) : `${g.items[0].temp} °C`) : "";
      const kidRun = g.items.some((r) => r.node && ownStatus(r.node) === "running") ? mark("running") : "";
      body += `<div class="ti ${gn && sc === gn ? "on" : ""}" style="padding-left:10px">${`<button class="tc" data-act="gtoggle" data-key="${esc(gk)}">${gopen ? "▾" : "▸"}</button>`}<a href="${gn ? modUrl(mod, gn) : `#`}" ${gn ? "" : `data-act="gtoggle" data-key="${esc(gk)}"`} class="ellip"><b class="${gs.group === "rg" ? "gl" : ""}">${esc(g.key)}</b> <span class="faint">${esc(sub)}</span></a>${attn(gn) || kidRun}<span class="faint n">${g.items.length}</span></div>`;
      if (gopen) body += g.items.map((r) => rxRow(r, 1, true)).join("");
    });
    const gsMenu = state.gsOpen === x.id ? `<div class="gsmenu"><div class="h">Group by</div>${GROUP_BY.map(([k, l]) => `<button data-act="gsset" data-id="${x.id}" data-k="group" data-v="${k}" class="${gs.group === k ? "on" : ""}">${l}${k === "rg" ? ` <span class="faint">default</span>` : ""}</button>`).join("")}
      <div class="h">Sort by</div>${SORT_BY.map(([k, l]) => `<button data-act="gsset" data-id="${x.id}" data-k="sort" data-v="${k}" class="${gs.sort === k ? "on" : ""}">${l}</button>`).join("")}</div>` : "";
    const changed = gs.group !== "rg" || gs.sort !== "name";
    return `<div class="pj ${cur ? "cur" : ""}"><div class="ti pjh ${cur && !sc ? "on" : ""} ${state.gsOpen === x.id ? "menu" : ""}"><button class="tc" data-act="ptoggle" data-id="${x.id}">${open ? "▾" : "▸"}</button><a href="#/p/${x.id}/${mod}" class="ellip" title="${esc(x.title)}">${x.id}</a>${x.id === PROJECT && tasks.some((t) => t.state === "running") ? mark("running") : ""}
      <span class="cntx faint">${changed ? "⇅ " : ""}${recs.length}</span><span class="hov"><button data-act="gs" data-id="${x.id}" title="Group and sort">⇅</button><button data-act="addrx" data-id="${x.id}" title="${x.nmr ? "Add NMR reactions" : "Add samples"}">＋</button></span></div>
      ${gsMenu}${open ? `<div class="pjt faint ellip">${esc(x.title)} · ${people[x.owner].netid}${changed ? ` · by ${GROUP_BY.find((g) => g[0] === gs.group)[1].toLowerCase()}` : ""}</div>${body}` : ""}</div>`;
  };
  return Object.values(EXPS).map(exp).join("");
}

/* ---------- search: samples, groups, experiments, by name or condition ---------- */
function searchIndex() {
  const out = [];
  Object.values(EXPS).forEach((x) => {
    out.push({ kind: "Experiment", label: x.id, sub: x.title, href: `#/p/${x.id}/analyze`, text: `${x.id} ${x.title} ${people[x.owner].netid}` });
    const rgs = new Set();
    x.recs().forEach((r) => {
      if (r.rg && !rgs.has(r.rg)) { rgs.add(r.rg); const gn = x.loaded ? groupNodeOf(r.rg) : null; out.push({ kind: "Reaction group", label: r.rg, sub: `${x.id} · ${r.temp} °C · ${r.probe}`, href: gn ? modUrl("group", gn) : `#/p/${x.id}/analyze`, text: `${r.rg} ${x.id} ${r.temp} °C ${r.probe}` }); }
      out.push({ kind: x.nmr ? "NMR reaction" : "Reaction", label: r.name, sub: `${x.id}${r.rg ? " › " + r.rg : ""} · ${r.temp} °C · ${r.probe}${r.time != null ? " · " + r.sub : ""}`, href: r.node ? nodeUrl(r.node) : `#/p/${x.id}/analyze`, text: `${r.name} ${r.rg || ""} ${r.temp} °C ${r.temp}c ${r.probe} ${r.sub} ${r.time === -1 ? "untreated" : "treated"} ${x.id}` });
    });
  });
  return out;
}
function searchHits() {
  const words = state.sq.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  return searchIndex().filter((it) => words.every((w) => it.text.toLowerCase().includes(w))).slice(0, 40);
}
function renderSearch() {
  let el = $("#search"); if (!el) { el = document.createElement("div"); el.id = "search"; document.body.append(el); }
  if (!state.searchOpen) { el.className = ""; el.innerHTML = ""; return; }
  el.className = "open";
  el.innerHTML = `<div class="sbox" role="dialog" aria-label="Search"><div class="sin"><span class="faint">⌕</span><input id="sq" placeholder="Search reactions, groups, experiments… try 25 °C, DMS, 049, untreated" value="${esc(state.sq)}" autocomplete="off"><kbd>esc</kbd></div><div class="sres" id="sres"></div></div>`;
  renderSearchResults(); const i = $("#sq"); i.focus(); i.setSelectionRange(i.value.length, i.value.length);
}
function renderSearchResults() {
  const hits = searchHits(); state.si = Math.min(state.si, Math.max(0, hits.length - 1));
  let last = "", h = "";
  hits.forEach((it, i) => { if (it.kind !== last) { h += `<div class="sh2">${it.kind}s</div>`; last = it.kind; } h += `<a href="${it.href}" class="sr ${i === state.si ? "on" : ""}" data-act="sgo"><span class="mono ellip">${esc(it.label)}</span><span class="faint ellip">${esc(it.sub)}</span></a>`; });
  $("#sres").innerHTML = state.sq.trim() ? h || `<div class="faint" style="padding:18px">Nothing matches “${esc(state.sq)}”.</div>`
    : `<div class="faint" style="padding:14px 16px;line-height:1.9">Search by name or by condition. Words combine:<br>${["25 °C", "DMS untreated", "049", "80_3", "ATP 37", "SMF 200uM"].map((s) => `<button class="fchip" data-act="sfill" data-v="${s}">${s}</button>`).join(" ")}</div>`;
}

/* ---------- new experiment ---------- */
function renderNew() {
  let el = $("#newexp"); if (!el) { el = document.createElement("div"); el.id = "newexp"; document.body.append(el); }
  if (!state.newOpen) { el.className = ""; el.innerHTML = ""; return; }
  el.className = "open";
  el.innerHTML = `<div class="sbox" style="padding:20px 22px;width:480px"><h2 style="margin:0 0 4px">New experiment</h2><div class="muted" style="margin-bottom:14px">An experiment is a folder with a <span class="mono">.nerd/</span> inside. You own it; others can analyze it.</div>
    <div class="col" style="gap:12px"><label class="f"><span>Name</span><input class="input mono" value="EKC.07.00.003"></label><label class="f"><span>What it's about</span><input class="input" placeholder="fourU A8G mutant, DMS temperature series"></label>
    <label class="f"><span>Kind</span><span class="seg"><button class="on">Chemical probing</button><button>NMR kinetics</button></span></label>
    <label class="f"><span>Folder</span><span class="row" style="gap:6px"><input class="input mono grow" value="~/LucksLab Dropbox/EKC/EKC.07.00.003"><button class="btn">Choose…</button></span></label></div>
    <div class="row" style="justify-content:flex-end;gap:8px;margin-top:18px"><button class="btn ghost" data-act="newclose">Cancel</button><button class="btn primary" data-act="newmake">Create and add samples</button></div></div>`;
}

/* ---------- create: the library of what's in the project ---------- */
const kv = (rows) => `<table class="t kv">${rows.map(([k, v]) => `<tr><td class="muted">${k}</td><td>${v}</td></tr>`).join("")}</table>`;
function viewLibrary(sc, q) {
  const ro = !isOwner();
  const lock = ro ? `<div class="notice lock" style="margin-bottom:14px">Only ${people[F.inputs.owner].netid} can change inputs in this experiment. You can read them and run analyses.</div>` : "";
  const nSeq = (n) => n.children.reduce((a, c) => a + seqOf(c).length, 0);
  if (!sc && curExp === NMRX) {
    cliCmd = "nerd db summary";
    return `${lock}<div class="row between" style="margin-bottom:16px"><div><h1>Inputs</h1><div class="muted">${nmrRx.length} NMR reactions · no reaction groups · ${esc(EXPS[NMRX].title)}</div></div><button class="btn primary" ${ro ? "disabled" : ""} data-act="addnmr">Add NMR reactions…</button></div>
      <div class="tablewrap" style="max-width:820px"><table class="t"><thead><tr><th>Reaction</th><th>Type</th><th>Temperature</th><th>Replicate</th><th>Substrate</th><th>Probe</th><th>Instrument</th></tr></thead><tbody>
      ${nmrNodes.slice().sort((a, b) => a.x.reaction_type.localeCompare(b.x.reaction_type) || a.x.temperature_c - b.x.temperature_c).map((n) => `<tr><td><a href="${modUrl("create", n)}">${esc(rxLabel(n))}</a></td><td>${n.x.reaction_type === "deg" ? "degradation" : "adduction"}</td><td class="tabnum">${n.x.temperature_c} °C</td><td class="tabnum">${n.x.replicate}</td><td>${esc(n.x.substrate)}</td><td>${probes[n.x.probe].disp_name} · ${fmtConc(n.x.probe_concentration_m)}</td><td>${esc(n.x.nmr_machine)}</td></tr>`).join("")}</tbody></table></div>`;
  }
  if (!sc) {
    cliCmd = "nerd db summary";
    const total = Object.values(nodes).filter((n) => n.level === "sample").reduce((a, n) => a + seqOf(n).length, 0);
    const card = (g) => `<a class="gcard" href="${modUrl("create", g)}"><div class="row between"><b class="mono">${esc(sideLabel(g))}</b><span class="faint">${esc(sideSub(g))}</span></div>
      <div class="ladder">${g.children.map((c) => `<i class="${c.s.treated ? "" : "un"} ${seqOf(c).length > 1 ? "two" : ""}" title="${esc(c.name)}"></i>`).join("")}</div>
      <div class="faint" style="font-size:11px">${g.children.length} reactions · ${nSeq(g)} sequencing samples</div></a>`;
    return `${lock}<div class="row between" style="margin-bottom:16px"><div><h1>Inputs</h1><div class="muted">${F.inputs.samples.length} reactions in ${groups.length} reaction groups · ${total} sequencing samples on ${F.inputs.sequencing_runs.length + 1} runs</div></div>
      <div class="row" style="gap:8px"><a class="btn primary ${ro ? "disabled" : ""}" href="#/p/${PROJECT}/import?step=source">Import reactions…</a></div></div>
      <h3 class="sh">Reaction groups</h3><div class="ggrid">${sideGroups.map(card).join("")}</div>
      <div class="legendrow faint"><span><i class="lg"></i> treated</span><span><i class="lg un"></i> untreated (−)</span><span><i class="lg two"></i> 2 sequencing samples</span></div>
      <h3 class="sh">Sequencing runs</h3><div class="tablewrap" style="max-width:760px"><table class="t"><thead><tr><th>Run</th><th>Date</th><th>Sequencer</th><th>Sequencing samples</th></tr></thead><tbody>
      ${F.inputs.sequencing_runs.map((r) => `<tr><td class="mono">${r.name}</td><td class="tabnum">${r.date}</td><td>${r.sequencer}</td><td class="tabnum">${F.inputs.samples.filter((s) => s.sequencing_run === r.id).length}</td></tr>`).join("")}
      <tr><td class="mono">${topupRun.name} <span class="tag">prototype</span></td><td class="tabnum">${topupRun.date}</td><td>MiSeq</td><td class="tabnum">${[...RESEQ].reduce((a, k) => a + nodes["group/" + k].children.filter((c) => c.s.treated).length, 0)}</td></tr></tbody></table></div>
      <div class="faint" style="margin-top:16px">The NMR reactions are their own experiment, <a href="#/p/${NMRX}/create">${NMRX}</a>.</div>`;
  }
  if (sc.level === "group" || sc === EP) {
    cliCmd = `nerd query "SELECT * FROM v_samples WHERE reaction_group = '${sideLabel(sc)}'"`;
    const g = sc.g || epGroup, s0 = samples[g.sample_ids[0]];
    return `${lock}<div class="row between" style="margin-bottom:14px"><div><h1>${esc(sideLabel(sc))} <span class="tag">reaction group</span></h1><div class="muted">varies ${g.varies} · ${sc.children.length} reactions · ${nSeq(sc)} sequencing samples</div></div><button class="btn" ${ro ? "disabled" : ""}>Edit…</button></div>
      <div class="row" style="gap:20px;margin-bottom:16px">${[["construct", construct.disp_name], ["buffer", buffers[s0.buffer].disp_name], ["probe", probes[s0.probe].disp_name + " · " + fmtConc(s0.probe_concentration_m)], [g.varies === "time" ? "temperature" : "time", g.varies === "time" ? g.fixed.temperature_c + " °C" : fmtTime(s0.reaction_time_s)]].map(([k, v]) => `<div><div class="faint" style="font-size:11px">${k}</div><b>${esc(v)}</b></div>`).join("")}</div>
      <div class="tablewrap"><table class="t"><thead><tr><th>Reaction</th><th>${g.varies === "time" ? "Time" : "Temperature"}</th><th>Treated</th><th>Replicate</th><th>Sequencing samples</th><th>Done by</th></tr></thead><tbody>
      ${sc.children.map((c) => `<tr><td><a class="mono" href="${modUrl("create", c)}">${esc(c.name)}</a></td><td class="tabnum">${g.varies === "time" ? (c.s.treated ? fmtTime(c.s.reaction_time_s) : "–") : c.s.temperature_c + " °C"}</td><td>${c.s.treated ? "yes" : "<span class=faint>no (−)</span>"}</td><td class="tabnum">${c.s.replicate}</td>
        <td>${seqOf(c).map((x) => `<span class="tag" title="${esc(x.run.name)}">#${x.key} ${x.run.date}</span>`).join(" ")}</td><td>${person(byNetid[c.s.done_by]?.id || F.inputs.owner)}</td></tr>`).join("")}</tbody></table></div>`;
  }
  if (sc.level === "sample") {
    const s = sc.s, seqs = seqOf(sc);
    cliCmd = `nerd query "SELECT * FROM v_samples WHERE name = '${s.name}'"`;
    return `${lock}<div class="row between" style="margin-bottom:14px"><div><h1><span class="mono">${esc(s.name)}</span></h1><div class="muted">reaction in ${sc.parent ? `<a href="${modUrl("create", sc.parent)}">${esc(sideLabel(sc.parent))}</a>` : `<b>${sc.rg}</b>, a group of one`} · ${seqs.length} sequencing sample${seqs.length > 1 ? "s" : ""}</div></div><button class="btn" ${ro ? "disabled" : ""}>Edit…</button></div>
      <div style="display:grid;grid-template-columns:minmax(280px,380px) 1fr;gap:24px;align-items:start">
      <div><h3 class="sh" style="margin-top:0">In the tube</h3>${kv([["construct", construct.disp_name], ["buffer", buffers[s.buffer].disp_name], ["additives", s.additives.length ? s.additives.join(", ") : "<span class=faint>none</span>"], ["probe", probes[s.probe].disp_name], ["probe conc.", fmtConc(s.probe_concentration_m)], ["temperature", s.temperature_c + " °C"], ["time", s.treated ? fmtTime(s.reaction_time_s) : "untreated (−)"], ["replicate", s.replicate], ["RT", s.rt_protocol], ["done by", s.done_by]])}</div>
      <div><h3 class="sh" style="margin-top:0">Sequencing samples</h3><div class="tablewrap"><table class="t"><thead><tr><th>#</th><th>Run</th><th>mut_count</th><th>FASTQ pair</th></tr></thead><tbody>
        ${seqs.map((x) => `<tr><td><b>${x.key}</b></td><td><div class="tabnum">${x.run.date} · ${x.run.sequencer}</div><div class="faint mono" style="font-size:11px">${esc(x.run.name.slice(0, 26))}${x.topup ? " (top-up)" : ""}</div></td><td>${x.results[0] ? `<a href="${nodeUrl(sc, x.key === "1" ? "" : "?seq=" + x.key)}">${mark(x.results[0].qc.status)} ${vlabel(x.results[0])}</a>` : `<a href="${nodeUrl(sc, "?seq=" + x.key)}" class="faint">not run</a>`}</td>
          <td class="mono ellip" style="font-size:11px;max-width:260px" title="${esc(x.r1)}
${esc(x.r2)}">${esc(x.r1.replace(/_R1\..*$/, ""))} <span class="faint">R1 · R2</span></td></tr>`).join("")}</tbody></table></div>
        <button class="btn sm" style="margin-top:8px" ${ro ? "disabled" : ""} data-act="addseq">Add a sequencing sample…</button>
        <div class="faint" style="font-size:12px;margin-top:6px">A reaction is one tube. Each time its library is sequenced you get another sequencing sample, and each one gets its own mut_count.</div></div></div>`;
  }
  if (sc.level === "reaction") {
    const x = sc.x; cliCmd = `nerd query "SELECT * FROM v_nmr_rates WHERE reaction = '${x.id}'"`;
    return `${lock}<h1>NMR ${x.reaction_type} · ${sc.name}</h1><div class="muted" style="margin-bottom:14px">NMR reaction, not in a reaction group</div><div style="max-width:420px">${kv([["type", x.reaction_type === "deg" ? "degradation" : "adduction"], ["temperature", x.temperature_c + " °C"], ["replicate", x.replicate], ["substrate", x.substrate], ["probe", probes[x.probe].disp_name + " · " + fmtConc(x.probe_concentration_m)], ["buffer", buffers[x.buffer].disp_name], ["instrument", x.nmr_machine]])}</div>`;
  }
  // a temperature series (reached from Analyze)
  return `<h1>${esc(sc.name)}</h1><div class="muted">temperature series: ${sc.children.length} reaction groups. Series are made from groups, so they have no inputs of their own.</div>`;
}

/* ---------- right: what's happening, and about what you're looking at (from v3) ---------- */
function renderRight(ctx) {
  const el = $("#right");
  const active = tasks.filter((t) => ["running", "queued", "awaiting"].includes(t.state)).reverse();
  if (state.rightCollapsed) {
    el.innerHTML = `<div class="rail"><button class="ricon" data-act="rcol" title="Open panel  ]">⇤</button>${active.length ? `<button class="ricon" data-act="rcol" title="${active.length} running"><span class="mk run"></span></button>` : ""}</div>`;
    return;
  }
  const recent = tasks.filter((t) => !active.includes(t)).reverse().slice(0, 5);
  const picked = results.filter((r) => r.owner === state.me && r.pick === "picked" && !r.saved_to_lab);
  const sec = (id, title, body, extra = "") => `<section class="rs"><button class="rs-h" data-act="rsec" data-id="${id}"><span>${state.rsec[id] ? "▾" : "▸"} ${title}</span>${extra}</button>${state.rsec[id] ? `<div class="rs-b">${body}</div>` : ""}</section>`;
  const row = (t) => {
    const open = state.trayTask === t.id, link = t.state === "completed" && t.result_count ? `<a href="${t.link || reviewHref(t)}">Review ${t.result_count} result${t.result_count > 1 ? "s" : ""}</a>` : "";
    return `<div class="trow ${open ? "open" : ""}" data-act="traytask" data-id="${t.id}">
      <div class="row" style="gap:6px">${mark(t.state)}<b>${t.step}</b><span class="grow ellip faint">${esc(t.scope)}</span></div>
      ${["running", "queued", "awaiting"].includes(t.state) ? `<div class="pbar"><i style="width:${progressOf(t) * 100}%"></i></div><div class="faint" style="font-size:11px">${t.state === "queued" ? "queued" : t.state === "awaiting" ? "collecting results…" : t.executor === "quest" ? "Quest jobs 4 of 7" : "fitting…"} · ${people[t.owner].netid}</div>` : ""}
      ${t.state === "failed" ? `<div class="muted" style="font-size:12px">${esc(t.message)}</div>` : ""}
      ${link ? `<div style="font-size:12px">${link} <span class="faint">· ${ago(t.created_at)}</span></div>` : ""}
      ${open ? `<pre class="log">${t.step} on ${esc(t.scope)} (${t.executor})\n${t.state === "failed" ? "ERROR " + esc(t.message) : t.state === "completed" ? "done: " + t.result_count + " results" : "…"}</pre><div class="row" style="gap:6px">${t.state === "failed" ? `<button class="btn sm primary" data-act="fixrun">Exclude 078, re-run</button>` : ""}<button class="btn sm">report.html</button></div>` : ""}</div>`;
  };
  const feed = tasks.slice().reverse().slice(0, 5).map((t) => `<li>${person(t.owner)}<span>${t.state === "running" ? "is running" : "ran"} <b>${t.step}</b> on ${esc(t.scope)}</span><span class="faint">${ago(t.created_at)}</span></li>`).join("");
  el.innerHTML = `<div class="rb-top"><span></span><button class="btn ghost sm" data-act="rcol" title="Close panel  ]">⇥</button></div>
    <div class="rb-scroll">
    ${reviewRightHtml ? sec("details", "This result", reviewRightHtml) : ""}
    ${sec("tasks", "Tasks", `${active.map(row).join("") || `<div class="faint" style="padding:4px 0 8px">Nothing running.</div>`}${recent.length ? `<div class="lh2">Recent</div>${recent.map(row).join("")}` : ""}`, active.length ? `<span class="tag accent">${active.length} running</span>` : "")}
    ${picked.length ? sec("picks", "To save", `<div class="muted" style="margin-bottom:8px">⚑ ${picked.length} picked results are not in the lab yet.</div><a class="btn sm" href="#/p/${PROJECT}/save">Open Save…</a>`) : ""}
    ${sec("activity", "Activity", `<ul class="feed2">${feed}</ul>`)}
    </div>`;
}

/* ---------- run: a dialog over the centre ---------- */
const _renderSheetBody = renderSheetBody;
function renderSheet(q) { if (!q.run && state.questCheck === "ok") state.questCheck = null; _renderSheetBody(q); $("#scrim").classList.toggle("open", !!q.run); }

/* v5 interactions: sidebar, search, new experiment, user menu, module keys */
document.addEventListener("click", (e) => {
  if (state.gsOpen && !e.target.closest(".gsmenu") && !e.target.closest("[data-act=gs]")) { state.gsOpen = null; renderLeft(lastCtx); }
  if (state.umenu && !e.target.closest(".umenu") && !e.target.closest("[data-act=umenu]")) { state.umenu = false; renderLeft(lastCtx); }
  if (state.searchOpen && !e.target.closest(".sbox") && !e.target.closest("[data-act=search]")) { state.searchOpen = false; renderSearch(); }
  if (state.newOpen && e.target.id === "newexp") { state.newOpen = false; renderNew(); }
  const a = e.target.closest("[data-act]"); if (!a) return;
  const act = a.dataset.act, id = a.dataset.id;
  if (act === "ptoggle") { state.popen.has(id) ? state.popen.delete(id) : state.popen.add(id); renderLeft(lastCtx); }
  else if (act === "gtoggle") { e.preventDefault(); const k = a.dataset.key; state.lopen.has(k) ? state.lopen.delete(k) : state.lopen.add(k); renderLeft(lastCtx); }
  else if (act === "gs") { e.preventDefault(); state.gsOpen = state.gsOpen === id ? null : id; renderLeft(lastCtx); }
  else if (act === "gsset") { state.gs[id] = { ...gsOf(id), [a.dataset.k]: a.dataset.v }; state.popen.add(id); if (a.dataset.k === "group") state.gsOpen = null; render(); }
  else if (act === "addrx") { e.preventDefault(); if (EXPS[id].nmr) toast(`<span>＋</span><div>Add NMR reactions to <b>${id}</b>: a short form per reaction (type, temperature, substrate, instrument folder). Not drawn in the prototype.</div>`); else if (id === PROJECT) location.hash = `#/p/${id}/import?step=source`; else toast(`<span>🔒</span><div>Only ${people[EXPS[id].owner].netid} can add samples to ${id}.</div>`); }
  else if (act === "umenu") { state.umenu = !state.umenu; renderLeft(lastCtx); }
  else if (act === "search") { state.searchOpen = true; state.sq = ""; state.si = 0; renderSearch(); }
  else if (act === "sfill") { state.sq = a.dataset.v; renderSearch(); }
  else if (act === "sgo") { state.searchOpen = false; renderSearch(); }
  else if (act === "newexp") { state.newOpen = true; renderNew(); }
  else if (act === "newclose") { state.newOpen = false; renderNew(); }
  else if (act === "newmake") { state.newOpen = false; renderNew(); toast(`${mark("completed")}<div><b>EKC.07.00.003</b> created. Next: add samples. <span class="faint">(prototype)</span></div>`); }
  else if (act === "addseq") toast(`<span>＋</span><div>Pick the FASTQ pair and its run. The reaction keeps its conditions; only the sequencing changes.</div>`);
  else if (act === "addnmr") toast(`<span>＋</span><div>NMR reactions: a short form per reaction (type, temperature, substrate, instrument folder). Not drawn in the prototype.</div>`);
});
document.addEventListener("input", (e) => { if (e.target.id === "sq") { state.sq = e.target.value; state.si = 0; renderSearchResults(); } });
document.addEventListener("keydown", (e) => {
  if (state.searchOpen) {
    const hits = searchHits();
    if (e.key === "Escape") { state.searchOpen = false; renderSearch(); e.stopImmediatePropagation(); }
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); state.si = Math.max(0, Math.min(hits.length - 1, state.si + (e.key === "ArrowDown" ? 1 : -1))); renderSearchResults(); }
    else if (e.key === "Enter" && hits[state.si]) { location.hash = hits[state.si].href.slice(1); state.searchOpen = false; renderSearch(); }
    return;
  }
  if (e.target.matches?.("input, textarea, select, [contenteditable=true]")) { if (e.key === "Escape") e.target.blur(); return; }
  if (e.key === "Escape" && (state.newOpen || state.umenu || state.gsOpen)) { state.newOpen = false; state.umenu = false; state.gsOpen = null; renderNew(); renderLeft(lastCtx); return; }
  if (e.key === "/") { e.preventDefault(); state.searchOpen = true; state.sq = ""; renderSearch(); return; }
  const { parts } = parse(); if (parts[0] !== "p") return;
  if (["1", "2", "3"].includes(e.key) && !e.metaKey && !e.ctrlKey) { const t = tabsOf(parts[1])[+e.key - 1]; if (!t || parts[2] === "interpret") return; e.preventDefault(); const sc = EXPS[parts[1]]?.loaded ? scopeOf(parse().q) : null; location.hash = modUrl(t[0], sc, parts[1]).slice(1); }
});

/* ======================================================================
 * v6 shell (see ../ui-plan-v6.md)
 *   modes   : Process (inside one experiment) | Interpret (saved results, across experiments)
 *   levels  : sequencing sample (of a reaction) › group › series. In Process each tab runs one level:
 *             Mut. count · Group fit · Series fit  (NMR experiments: Reaction fit · Series fit)
 *   sidebar : reactions, each with a three-segment marker: mut count · group fit · lab
 *   selection: the sidebar sets the scope; the run table selects what to run
 * ====================================================================== */
let reviewBack = "";
state.lastTab = {}; state.icmp = []; state.igb = "exp"; state.igbOpen = false;
state.rsec = { reaction: true, details: true, tasks: true, picks: true, activity: true };
const TABS = { probing: [["count", "Mutation count", "one per sequencing sample", "mut_count"], ["group", "Group fit", "one per group", "timecourse"], ["series", "Series fit", "one per series", "tempgrad"]],
  nmr: [["reaction", "Reaction fit", "one per NMR reaction", "nmr_kinetic_fit"], ["series", "Series fit", "one per series", "tempgrad"]] };
const tabsOf = (exp) => (EXPS[exp]?.nmr ? TABS.nmr : TABS.probing);
const tabInfo = (t) => [...TABS.probing, ...TABS.nmr].find((x) => x[0] === t);
const defaultTab = (exp) => state.lastTab[exp] || tabsOf(exp)[0][0];
const STEPNAME = { mut_count: "Mutation count", timecourse: "Group fit", tempgrad: "Series fit", nmr_kinetic_fit: "Reaction fit" };

/* ---------- prototype data: what's saved, and one outlier call ---------- */
const saveDeep = (r) => { if (!r || r._deep) return; r._deep = true; r.saved_to_lab = true; r.uses.filter((u) => u.kind === "result").forEach((u) => saveDeep(resById[u.id])); };
TS.results.forEach(saveDeep);
results.filter((r) => r.step === "timecourse" && r.saved_to_lab).forEach(saveDeep);
(() => { const g = nodes["group/45_3"], r = g?.results[0], kid = g?.children[3]; if (r && kid?.results.length) { const ids = new Set(kid.results.map((x) => x.id)); r.uses = r.uses.filter((u) => !ids.has(u.id)); r.settings.exclude = [kid.name.slice(0, 3)]; } })();
function excludedIn(g) {
  const r = g?.results?.[0]; if (!r || g.level !== "group") return new Set();
  const used = new Set(r.uses.map((u) => u.id));
  return new Set(g.children.filter((c) => c.results.length && !c.results.some((x) => used.has(x.id))).map((c) => c.key));
}

/* ---------- the three-segment marker ---------- */
const segCls = (s) => (!s || s === "notrun" || s === "failed" || s === "failed_qc" ? "" : s === "running" ? "r" : s === "completed_with_warnings" ? "d" : "a");
const SEGTXT = { "": "not yet", d: "done", w: "done, QC warnings", f: "failed", r: "running", h: "partly", x: "left out as an outlier", l: "saved" };
function pill(segs, names) {
  return `<span class="pill" title="${esc(segs.map(([, t], i) => `${names[i]}: ${t}`).join("\n"))}">${segs.map(([c]) => `<i class="${c}"></i>`).join("")}</span>`;
}
const PROBE_SEGS = ["Mut. count", "Group fit", "Lab"], NMR_SEGS = ["Reaction fit", "Series fit", "Lab"];
function rxSegs(n) {
  if (n.level === "reaction") {
    const a = segCls(ownStatus(n)), b = segCls(ownStatus(n.parent)), c = n.results.some((r) => r.saved_to_lab) ? "l" : "";
    return [[a, SEGTXT[a]], [b, SEGTXT[b]], [c, c ? "saved" : "not saved"]];
  }
  const seqs = seqOf(n), done = seqs.filter((x) => x.results.length).length, run = runningOn()["sample/" + n.key];
  const a = run ? "r" : done === 0 ? "" : done < seqs.length ? "h" : segCls(n.results[0].qc.status);
  const g = n.parent && n.parent.level === "group" ? n.parent : null;
  const b = !g ? "" : excludedIn(g).has(n.key) ? "x" : segCls(ownStatus(g));
  const c = n.results.some((r) => r.saved_to_lab) ? "l" : "";
  return [[a, a === "h" ? `${done} of ${seqs.length} sequencing samples counted` : SEGTXT[a]], [b, g ? SEGTXT[b] : n === CTRL ? "a group of one can't be fitted" : "endpoint group: no fit engine yet"], [c, c ? "saved" : "not saved"]];
}
function grpSegs(g) {
  const kids = g.children, all = kids.filter((c) => seqOf(c).every((x) => x.results.length)).length, some = kids.filter((c) => c.results.length).length;
  const a = kids.some((c) => runningOn()["sample/" + c.key]) ? "r" : all === kids.length ? "d" : some ? "h" : "";
  const b = g === EP ? "" : segCls(ownStatus(g)), c = g.results.some((r) => r.saved_to_lab) ? "l" : "";
  return [[a, `${all} of ${kids.length} reactions fully counted`], [b, g === EP ? "no fit engine for endpoint groups yet" : SEGTXT[b]], [c, c ? "saved" : "not saved"]];
}
const segLegend = (names) => `<span class="pleg" title="${names.join(" · ")}">${pill([["d", ""], ["d", ""], ["l", ""]], names)}<span>${names === NMR_SEGS ? "fit · series · lab" : "count · fit · lab"}</span></span>`;

/* ---------- render ---------- */
function render() {
  const { parts, q } = parse();
  document.documentElement.dataset.theme = state.theme;
  document.body.classList.toggle("lc", !!state.leftCollapsed);
  document.body.classList.toggle("rc", !!state.rightCollapsed);
  document.body.classList.toggle("setup", parts[0] === "setup");
  const view = $("#view"); view.className = ""; hideTip(); reviewRightHtml = ""; reviewNode = null; saveScope = null; reviewBack = ""; state.onOverview = false;
  if (!state.firstRunDone && parts[0] !== "setup") return go("/setup");
  if (parts[0] === "p") {  // older routes
    const m = parts[2], rest = location.hash.includes("?") ? "?" + location.hash.split("?")[1] : "";
    if (m === "review") { const n = nodes[parts[3] + "/" + parts[4]]; return location.replace(n ? nodeUrl(n) : `#/p/${parts[1]}/${defaultTab(parts[1])}`); }
    if (m === "lab") return location.replace(`#/p/${parts[1]}/save`);
    if (m === "create" && q.step) return location.replace(`#/p/${parts[1]}/import${rest}`);
    if (!m || ["analyze", "overview", "create"].includes(m)) return location.replace(`#/p/${parts[1]}/${defaultTab(parts[1])}${rest}`);
  }
  let html = "", ctx = { mode: null, module: null, project: null, scope: null };
  if (parts[0] === "setup") { html = viewSetup(q); cliCmd = "nerd setup"; }
  else if (parts[0] === "p") {
    curExp = parts[1]; ctx.project = parts[1]; ctx.module = parts[2]; ctx.mode = parts[2] === "interpret" ? "interpret" : parts[2] === "history" ? (state.mode || "process") : "process"; state.mode = ctx.mode;
    const loaded = !!EXPS[parts[1]]?.loaded, sc = ctx.scope = loaded ? scopeOf(q) : null;
    if (!loaded) html = viewOtherProject(parts[1]);
    else if (ctx.module === "interpret") html = viewInterpret(sc, q, view);
    else if (ctx.module === "import") html = viewCreate(q);
    else if (ctx.module === "save") return location.replace(`#/p/${parts[1]}/${defaultTab(parts[1])}`);  // v7.2: accepting is saving
    else if (ctx.module === "history") html = viewHistory(q);
    else { state.lastTab[curExp] = ctx.module; html = viewTab(ctx.module, sc, q, view); }
  } else if (parts[0] === "lab") { ctx.module = q.tab === "registry" ? "registry" : "saved"; html = viewLabV1(q, view); cliCmd = "nerd lab list"; }
  else if (parts[0] === "settings") { ctx.module = "settings"; html = viewSettings(q); cliCmd = "nerd config where KEY"; }
  else { ctx.module = "home"; html = viewHome(q); cliCmd = "nerd project list"; }
  if (state.selTab !== ctx.project + ctx.module) { selection.clear(); state.selTab = ctx.project + ctx.module; }
  view.innerHTML = html;
  if (ctx.project) state.popen.add((ctx.mode === "interpret" ? "I:" : "") + ctx.project);
  if (ctx.scope) {
    const sc = ctx.scope, g = sc.level === "sample" ? sc.parent : sc.level === "group" || sc === EP ? sc : null, gs = gsOf(ctx.project).group;
    if (g && gs === "rg") state.lopen.add(ctx.project + ":rg:" + sideLabel(g));
    if (sc.level === "sample" && gs !== "rg") { const r = recOf(sc); state.lopen.add(ctx.project + ":" + gs + ":" + (gs === "temp" ? r.temp + " °C" : r.probe)); }
    if (ctx.mode === "interpret" && g) state.lopen.add("I:" + sideLabel(g));
  }
  document.body.classList.toggle("m-proc", ctx.mode === "process"); document.body.classList.toggle("m-interp", ctx.mode === "interpret");
  renderTop(ctx); renderLeft(ctx); renderRight(ctx); renderActionBar(parts, q); renderSheet(q); renderSearch(); renderNew();
}

/* ---------- top (v6, replaced by renderTop in the v7 block) ---------- */
function renderTop6(ctx) {
  const active = tasks.filter((t) => ["running", "queued", "awaiting"].includes(t.state)).length;
  const loaded = !!EXPS[ctx.project]?.loaded, sc = ctx.scope, proc = ctx.mode === "process";
  const mod = ctx.module;
  const crumb = ctx.project
    ? `<a href="#/p/${ctx.project}/${mod}">${esc(ctx.project)}</a>${sc ? pathOf(sc).filter((n) => n.level !== "series" || n === sc || n === EP).map((n) => `<span class="sep">›</span><a href="${modUrl(mod, n)}" class="${n === sc ? "cur" : ""}">${esc(n.level === "sample" ? n.name : n === EP ? epGroup.label : n.level === "reaction" ? rxLabel(n) : n.name)}</a>`).join("") : ""}${loaded && !isOwner() ? ` <span class="tag">collaborator</span>` : ""}`
    : `<span>${PLACE[ctx.module] || ""}</span>`;
  const mine = results.filter((r) => r.owner === state.me && r.pick === "picked" && !r.saved_to_lab && (() => { const n = nodeOf(r); return n && expOf(n) === ctx.project; })()).length;
  const tabs = proc && loaded ? `<nav class="ltabs">${tabsOf(ctx.project).map(([t, l, sub]) => `<a href="${modUrl(t, sc)}" class="${mod === t ? "on" : ""}" title="${sub}">${l}</a>`).join(`<span class="arr">›</span>`)}</nav>` : "";
  const modes = ctx.project ? `<nav class="mods">${[["process", "Process", `#/p/${ctx.project}/${defaultTab(ctx.project)}${sc ? "?" + scopeParam(sc) : ""}`], ["interpret", "Interpret", `#/p/${ctx.project}/interpret${sc ? "?" + scopeParam(sc) : ""}`]].map(([m, l, h], i) => `${i ? `<span class="bar">|</span>` : ""}<a href="${h}" class="${ctx.mode === m ? "on" : ""}">${l}</a>`).join("")}</nav>` : "<span></span>";
  $("#top").innerHTML = `<div class="trow1"><div class="crumb">${crumb}</div>${modes}<div class="tright">
    ${proc && loaded ? `<a class="btn sm ${mod === "save" ? "on" : ""}" href="#/p/${ctx.project}/save" title="Your picks in this experiment that aren't in the lab yet">Save to lab${mine ? ` <span class="cnt2">${mine}</span>` : ""}</a>` : ""}
    <button class="btn ghost sm mono" data-act="cli" title="Command line: ${esc(cliCmd)} (click to copy)">›_</button>
    ${state.rightCollapsed ? `<button class="btn ghost sm" data-act="rcol" title="Open panel  ]">${active ? `<span class="mk run"></span>${active} running` : "Tasks"} ⇤</button>` : ""}</div></div>
    ${tabs ? `<div class="trow2">${tabs}</div>` : ""}`;
}

/* ---------- left: New, Search, then experiments (Process) or saved results (Interpret), then you ---------- */
function renderLeft(ctx) {
  lastCtx = ctx;
  const el = $("#left"), me = people[state.me], interp = ctx.mode === "interpret";
  if (state.leftCollapsed) {
    el.innerHTML = `<div class="rail"><button class="ricon" data-act="lcol" title="Open sidebar  [">☰</button>
      ${modeSwitch(ctx, true)}<button class="ricon" data-act="newexp" title="New experiment">＋</button><button class="ricon" data-act="search" title="Search  /">⌕</button>
      <span style="height:8px"></span>${Object.values(EXPS).map((x) => `<a class="ricon ${ctx.project === x.id ? "on" : ""}" href="#/p/${x.id}/${interp ? "interpret" : defaultTab(x.id)}" title="${x.id} · ${esc(x.title)}">${x.id.slice(0, 1)}${x.id.slice(-1)}</a>`).join("")}
      <span class="grow"></span><button class="ricon" data-act="umenu" title="${esc(me.name)}">${avatar(state.me)}</button></div>${userMenu(ctx)}`;
    return;
  }
  const IGB = [["exp", "Experiment"], ["construct", "Construct"], ["probe", "Probe"], ["person", "Person"]];
  const head = interp
    ? `<div class="lh row between" style="position:relative">Saved results <button class="btn ghost sm" data-act="igbmenu" style="text-transform:none;letter-spacing:0;font-weight:400">⇅ by ${IGB.find((x) => x[0] === state.igb)[1].toLowerCase()}</button>
        ${state.igbOpen ? `<div class="gsmenu" style="top:26px;left:auto;right:0;width:180px"><div class="h">Group by</div>${IGB.map(([k, l]) => `<button data-act="igbset" data-v="${k}" class="${state.igb === k ? "on" : ""}">${l}</button>`).join("")}</div>` : ""}</div>`
    : `<div class="lh">Experiments</div>`;
  el.innerHTML = `<div class="lb-top"><a class="logo" href="#/">nerd</a><button class="btn ghost sm" data-act="lcol" title="Close sidebar  [">⇤</button></div>
    ${modeSwitch(ctx)}
    <div class="lnavs"><button class="lnav" data-act="newexp"><span class="ic">＋</span>New experiment</button>
    <button class="lnav" data-act="search"><span class="ic">⌕</span>Search<kbd>/</kbd></button></div>
    ${head}
    <div class="lb-scroll" id="ltree">${interp ? interpTree(ctx) : leftTree(ctx)}</div>
    <div class="lb-foot"><button class="ubtn ${state.umenu ? "on" : ""}" data-act="umenu">${avatar(state.me)}<span class="grow ellip" style="text-align:left"><b>${esc(me.name)}</b><span class="faint" style="display:block;font-size:11px">Lucks Lab</span></span><span class="faint">⚙</span></button></div>
    ${userMenu(ctx)}`;
}
function leftTree(ctx) {
  const sc = ctx.scope;
  const exp = (x) => {
    const open = state.popen.has(x.id), cur = ctx.project === x.id, gs = gsOf(x.id), recs = x.recs();
    const tab = cur && tabInfo(ctx.module) ? ctx.module : defaultTab(x.id), names = x.nmr ? NMR_SEGS : PROBE_SEGS;
    const href = (r) => (r.node ? modUrl(tab === "series" || tab === "group" ? tab : x.nmr ? "reaction" : "count", r.node) : `#/p/${x.id}/${tab}`);
    const fake = (r) => x.nmr ? pill([["a", "accepted", "Reaction fit"], ["", "not run yet", "Series fit"]]) : pill([["a", "accepted", "Mut. count"], [r.rg ? "a" : "", r.rg ? "accepted" : "not run yet", "Group fit"], ["", "not run yet", "Series fit"]]);
    const rxRow = (r, depth, inGroup) => {
      const seqs = r.node ? seqOf(r.node) : [], multi = seqs.length > 1, sk = "seq:" + (r.node?.key || ""), sopen = state.lopen.has(sk);
      let h = `<div class="ti ${r.node && sc === r.node ? "on" : ""}" style="padding-left:${10 + depth * 14}px">${multi ? `<button class="tc" data-act="gtoggle" data-key="${sk}">${sopen ? "▾" : "▸"}</button>` : `<span class="tc"></span>`}<a href="${href(r)}" class="ellip" title="${esc(r.name)}">${esc(inGroup && gs.group === "rg" ? `${r.num} · ${r.sub}` : r.flat || `${r.num} · ${r.rg} · ${r.sub}`)}</a>${multi ? `<span class="cnt" title="${seqs.length} sequencing samples">${seqs.length}×</span>` : ""}${r.node ? pill(rxSegs(r.node), names) : fake(r)}</div>`;
      if (multi && sopen) h += seqs.map((s) => `<div class="ti sq" style="padding-left:${24 + depth * 14}px"><span class="tc"></span><a href="${nodeUrl(r.node, s.key === "1" ? "" : "?seq=" + s.key)}" class="ellip faint">#${s.key} · ${s.run.date} ${s.run.sequencer}${s.topup ? " top-up" : ""}</a>${pill([[s.results[0] ? segCls(s.results[0].qc.status) : "", s.results[0] ? "counted" : "not counted"]], ["Mut. count"])}</div>`).join("");
      return h;
    };
    let body = "";
    if (open) groupRecs(recs, gs).forEach((g) => {
      if (g.rec) { body += rxRow(g.rec, 0, false); return; }
      const gk = x.id + ":" + gs.group + ":" + g.key, gopen = state.lopen.has(gk), gn = gs.group === "rg" && x.loaded ? groupNodeOf(g.key) : null;
      const sub = gs.group === "rg" ? (gn ? (gn === EP ? "endpoint" : gn.sub) : `${g.items[0].temp} °C`) : "";
      body += `<div class="ti ${gn && sc === gn ? "on" : ""}" style="padding-left:10px"><button class="tc" data-act="gtoggle" data-key="${esc(gk)}">${gopen ? "▾" : "▸"}</button><a href="${gn ? modUrl(tab === "count" || tab === "series" ? tab : "group", gn) : "#"}" ${gn ? "" : `data-act="gtoggle" data-key="${esc(gk)}"`} class="ellip"><b class="${gs.group === "rg" ? "gl" : ""}">${esc(g.key)}</b> <span class="faint">${esc(sub)}</span></a><span class="faint n">${g.items.length}</span>${gn ? pill(grpSegs(gn), names) : ""}</div>`;
      if (gopen) body += g.items.map((r) => rxRow(r, 1, true)).join("");
    });
    const gsMenu = state.gsOpen === x.id ? `<div class="gsmenu"><div class="h">Group by</div>${GROUP_BY.map(([k, l]) => `<button data-act="gsset" data-id="${x.id}" data-k="group" data-v="${k}" class="${gs.group === k ? "on" : ""}">${l}${k === "rg" ? ` <span class="faint">default</span>` : ""}</button>`).join("")}
      <div class="h">Sort by</div>${SORT_BY.map(([k, l]) => `<button data-act="gsset" data-id="${x.id}" data-k="sort" data-v="${k}" class="${gs.sort === k ? "on" : ""}">${l}</button>`).join("")}</div>` : "";
    const changed = gs.group !== "rg" || gs.sort !== "name";
    return `<div class="pj ${cur ? "cur" : ""}"><div class="ti pjh ${cur && !sc ? "on" : ""} ${state.gsOpen === x.id ? "menu" : ""}"><button class="tc" data-act="ptoggle" data-id="${x.id}">${open ? "▾" : "▸"}</button><a href="#/p/${x.id}/${tab}" class="ellip" title="${esc(x.title)}">${x.id}</a>${x.id === PROJECT && tasks.some((t) => t.state === "running") ? mark("running") : ""}
      <span class="cntx faint">${changed ? "⇅ " : ""}${recs.length}</span><span class="hov"><button data-act="gs" data-id="${x.id}" title="Group and sort">⇅</button><button data-act="addrx" data-id="${x.id}" title="${x.nmr ? "Add NMR reactions" : "Add samples"}">＋</button></span></div>
      ${gsMenu}${open ? `<div class="pjt faint ellip">${esc(x.title)} · ${people[x.owner].netid}${x.nmr ? " · NMR" : ""}${changed ? ` · by ${GROUP_BY.find((g) => g[0] === gs.group)[1].toLowerCase()}` : ""}</div>${body}` : ""}</div>`;
  };
  return Object.values(EXPS).map(exp).join("");
}

/* ---------- interpret: the same tree, saved items only, grouped by experiment, construct, probe or person ---------- */
function savedItems() {
  const items = [], cons = construct.disp_name;
  const ts = TS.results.filter((r) => r.saved_to_lab);
  if (ts.length) items.push({ exp: PROJECT, level: "series", node: TS, label: `${cons} · temperature series`, sub: `${ts.length} fits · ${[...new Set(ts.map((r) => r.settings.mode))].join(" and ")}`, construct: cons, probe: "DMS", people: ts.map((r) => r.owner) });
  sideGroups.forEach((g) => { const rs = g.results.filter((r) => r.saved_to_lab); if (rs.length) items.push({ exp: PROJECT, level: "group", node: g, label: sideLabel(g), sub: g === EP ? "endpoint" : g.sub, construct: cons, probe: "DMS", people: rs.map((r) => r.owner), kids: g.children.filter((c) => c.results.some((r) => r.saved_to_lab)) }); });
  nmrNodes.forEach((n) => { const rs = n.results.filter((r) => r.saved_to_lab); if (rs.length) items.push({ exp: NMRX, level: "reaction", node: n, label: rxLabel(n), sub: "", construct: cons, probe: "DMS", people: rs.map((r) => r.owner) }); });
  otherSaved.forEach((r) => items.push({ exp: r.project, level: r.step === "tempgrad" ? "series" : "reaction", ext: r, label: r.subject, sub: `${STEPNAME[r.step]} · ${people[r.owner].netid} v${r.version}`, construct: r.construct === "–" ? "(none)" : r.construct, probe: r.probe, people: [r.owner] }));
  return items;
}
function interpTree(ctx) {
  const sc = ctx.scope, items = savedItems();
  const tag = { series: "series", group: "group", reaction: "reaction" };
  const href = (it) => (it.node ? modUrl("interpret", it.node, it.exp).replace(/^#\/p\/[^/]+/, `#/p/${it.exp}`) : `#/p/${it.exp}/interpret`);
  const row = (it, depth, withExp) => {
    const gk = "I:" + it.label, open = state.lopen.has(gk), kids = it.kids || [];
    let h = `<div class="ti ${it.node && sc === it.node ? "on" : ""}" style="padding-left:${10 + depth * 14}px">${kids.length ? `<button class="tc" data-act="gtoggle" data-key="${esc(gk)}">${open ? "▾" : "▸"}</button>` : `<span class="tc"></span>`}<a href="${href(it)}" class="ellip">${withExp ? `<span class="faint">${it.exp} · </span>` : ""}<b class="${it.level === "group" ? "gl" : ""}">${esc(it.label)}</b> <span class="faint">${esc(it.sub)}</span></a><span class="ltag">${tag[it.level]}</span><span class="lab">◆</span></div>`;
    if (open) h += kids.map((c) => `<div class="ti ${sc === c ? "on" : ""}" style="padding-left:${24 + depth * 14}px"><span class="tc"></span><a href="${modUrl("interpret", c)}" class="ellip">${esc(rxLabel(c))}</a><span class="lab">◆</span></div>`).join("");
    return h;
  };
  const keyOf = { exp: (it) => it.exp, construct: (it) => it.construct, probe: (it) => it.probe, person: (it) => it.people.map((p) => people[p].netid) }[state.igb];
  const m = new Map(); items.forEach((it) => [keyOf(it)].flat().forEach((k) => (m.get(k) || m.set(k, []).get(k)).push(it)));
  const order = { series: 0, group: 1, reaction: 2 };
  if (!m.size) return `<div class="faint" style="padding:12px">Nothing saved yet.</div>`;
  return [...m.entries()].map(([k, list]) => {
    const id = "I:" + k, open = state.popen.has(id) || state.igb !== "exp", cur = state.igb === "exp" && ctx.project === k;
    return `<div class="pj"><div class="ti pjh ${cur && !sc ? "on" : ""}"><button class="tc" data-act="ptoggle" data-id="${esc(id)}">${open ? "▾" : "▸"}</button><a href="${state.igb === "exp" ? `#/p/${k}/interpret` : "#"}" class="ellip">${esc(k)}</a><span class="cntx faint">${list.length}</span></div>
      ${open ? list.sort((a, b) => order[a.level] - order[b.level]).map((it) => row(it, 0, state.igb !== "exp")).join("") : ""}</div>`;
  }).join("");
}

/* ---------- process: one tab per level ---------- */
const med = (a) => { const s = a.filter(Number.isFinite).slice().sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN; };
const rxInScope = (sc) => {
  const all = [...sideGroups.flatMap((g) => g.children), CTRL];
  if (!sc) return all;
  if (sc.level === "group" || sc === EP) return sc.children;
  if (sc.level === "series") return sc.children.flatMap((g) => g.children);
  return sc.level === "sample" ? [sc] : all;
};
const scopeNote = (sc, tab) => sc ? ` · in <b>${esc(sc === EP ? epGroup.label : sc.level === "sample" ? sc.name.slice(0, 3) : sc.name)}</b> <a href="#/p/${curExp}/${tab}">whole experiment</a>` : ` · whole experiment`;
const chipRow = (q, counts, hint) => `<div class="row" style="margin-bottom:10px">${[["all", "All"], ["notrun", `Not run <b>${counts.notrun}</b>`], ["attention", `Needs attention <b>${counts.attention}</b>`]].map(([k, l]) => `<button class="fchip ${(q.f || "all") === k ? "on" : ""}" data-q="f=${k === "all" ? "" : k}">${l}</button>`).join("")}<span class="grow"></span><span class="faint" style="font-size:12px">${hint}</span></div>`;
const ckCell = (k, disabled, why = "") => `<td class="ck"><input type="checkbox" data-act="sel" data-k="${k}" ${selection.has(k) ? "checked" : ""} ${disabled ? `disabled title="${esc(why)}"` : ""}></td>`;
const resCell = (rs, s) => s === "running" ? `${mark("running")} <span class="faint">running</span>` : rs.length ? `${mark(rs[0].qc.status)} ${versionsText(rs)}` : s === "failed" ? `${mark("failed")} <span class="fail-t">failed</span>` : `<span class="faint">not run</span>`;
const qcCell = (r) => !r ? "" : r.qc.status === "completed" ? `<span class="faint">passed</span>` : r.qc.checks.filter((c) => c.level !== "ok").map((c) => `${mark("completed_with_warnings")} ${c.name} <b class="tabnum">${c.value}</b>`).join(" ") || mark(r.qc.status);
function viewTab(tab, sc, q, view) {
  const own = { count: "sample", group: "group", series: "series", reaction: "reaction" }[tab];
  const isOwn = sc && (tab === "group" ? sc.level === "group" || sc === EP : sc.level === own && sc !== EP);
  if (isOwn && (q.d || tab === "count" || tab === "reaction")) {
    const up = tab === "count" ? sc.parent : tab === "reaction" ? null : null, info = tabInfo(tab);
    reviewBack = `<a class="back" href="${up ? modUrl(tab, up) : `#/p/${curExp}/${tab}`}">← ${info[1]} · ${up ? esc(sideLabel(up)) : "whole experiment"}</a>`;
    return viewReview(sc.level, sc.key, q, view);
  }
  return { count: viewCount, group: viewGroupFit, series: viewSeriesFit, reaction: viewReactionFit }[tab](sc, q);
}
function viewCount(sc, q) {
  cliCmd = "nerd run mut_count --dry-run";
  const f = q.f || "all", rxs = rxInScope(sc), counts = { notrun: 0, attention: 0 }, byG = new Map();
  rxs.forEach((n) => { const k = n.parent ? (n.parent === EP ? EP : n.parent) : n; (byG.get(k) || byG.set(k, []).get(k)).push(n); });
  let rows = "";
  byG.forEach((list, g) => {
    const lines = [];
    list.forEach((n) => seqOf(n).forEach((x) => {
      const k = "sample/" + n.key + (x.key === "1" ? "" : "#" + x.key), r0 = x.results[0], run = x.key === "1" && runningOn()["sample/" + n.key];
      const s = run ? "running" : r0 ? r0.qc.status : "notrun";
      if (!r0 && !run) counts.notrun++; if (r0 && r0.qc.status !== "completed") counts.attention++;
      if (f === "notrun" && (r0 || run)) return; if (f === "attention" && !(r0 && r0.qc.status !== "completed")) return;
      const rx = r0?.payload?.reactivity;
      lines.push(`<tr class="click" data-href="${nodeUrl(n, x.key === "1" ? "" : "?seq=" + x.key)}">${ckCell(k)}<td><span class="mono">${n.name.slice(0, 3)}</span> <span class="faint">${esc(n === CTRL ? n.sub : n.sub)}</span></td>
        <td>#${x.key} <span class="faint">${x.run.date} · ${x.run.sequencer}${x.topup ? " · top-up" : ""}</span></td><td>${resCell(x.results, s)}</td>
        <td class="tabnum">${rx ? Math.round(depthOf(r0)).toLocaleString() : ""}</td><td class="tabnum">${rx ? (med(rx.modrate) * 100).toFixed(2) + " %" : ""}</td><td>${qcCell(r0)}${state.sdrop.has(dkey(n, x.key)) ? ` <span class="tag drop7" title="dropped from fits">✕ ${esc(state.sdrop.get(dkey(n, x.key)))}</span>` : r0 && countAccepted(n, x.key) && r0.qc.status !== "completed" ? ` <span class="tag ok7">kept</span>` : ""}</td></tr>`);
    }));
    if (!lines.length) return;
    const keys = list.flatMap((n) => seqOf(n).map((x) => "sample/" + n.key + (x.key === "1" ? "" : "#" + x.key)));
    const lbl = g === CTRL ? CTRL.rg : sideLabel(g), sub = g === CTRL ? "a group of one" : sideSub(g);
    rows += `<tr class="grp"><td class="ck"><input type="checkbox" data-act="selmany" data-keys="${keys.join(",")}" ${keys.every((k) => selection.has(k)) ? "checked" : ""} title="Select all in ${esc(lbl)}"></td><td colspan="6"><a href="${modUrl("count", g)}"><b class="mono">${esc(lbl)}</b></a> <span class="faint">${esc(sub)} · ${list.length} reactions · ${keys.length} sequencing samples</span></td></tr>` + lines.join("");
  });
  return `<h1>Mutation count</h1><div class="muted" style="margin-bottom:12px;max-width:760px">Aligns each sequencing sample's reads to the construct and counts the mutations at every site, giving a modification rate per nucleotide${scopeNote(sc, "count")}</div>
    <p class="howto7">Select sequencing samples, then <b>Run</b> to count them. Click a row to check its alignment, depth and profile, then accept or drop it.</p>
    ${chipRow(q, counts, "")}
    <div class="tablewrap"><table class="t ptab"><thead><tr><th class="ck"></th><th>Reaction</th><th>Sequencing sample</th><th>Result</th><th>Median depth</th><th>Median mut. rate</th><th>QC</th></tr></thead><tbody>${rows || `<tr><td colspan="7"><div class="empty" style="margin:12px">Nothing here. <a href="#" data-q="f=">Show all</a></div></td></tr>`}</tbody></table></div>`;
}
function viewGroupFit(sc, q) {
  cliCmd = "nerd run timecourse --dry-run";
  const f = q.f || "all", gs = !sc ? sideGroups : sc.level === "group" || sc === EP ? [sc] : sc.level === "sample" ? [sc.parent].filter(Boolean) : sc.level === "series" ? sc.children : sideGroups;
  const counts = { notrun: 0, attention: 0 };
  const rows = gs.map((g) => {
    const s = ownStatus(g), counted = g.children.filter((c) => c.results.length).length, n = g.children.length, multi = g.children.filter((c) => seqOf(c).length > 1).length;
    const ready = counted === n && g !== EP, ex = excludedIn(g);
    if (s === "notrun" && g !== EP) counts.notrun++; if (["failed", "completed_with_warnings"].includes(s)) counts.attention++;
    if (f === "notrun" && !(s === "notrun" && g !== EP)) return ""; if (f === "attention" && !["failed", "completed_with_warnings"].includes(s)) return "";
    return `<tr class="click ${ready ? "" : "dim"}" data-href="${nodeUrl(g)}">${ckCell(g === EP ? "series/" + EP.key : "group/" + g.key, !ready, g === EP ? "No fit engine for endpoint groups yet" : `${n - counted} reactions not counted yet`)}
      <td><b class="mono">${esc(sideLabel(g))}</b> <span class="faint">${esc(sideSub(g))}</span></td><td>${g === EP ? "temperature" : "time"}</td>
      <td>${g === EP ? `<span class="faint">endpoint melt · no engine yet</span>` : "kinetic time course"}</td>
      <td class="tabnum">${counted}/${n} counted${multi ? `<div class="faint" style="font-size:11px">${multi} with 2 sequencing samples</div>` : ""}</td>
      <td>${resCell(g.results, s)}${failedOn["group/" + g.key] && g.results.length ? ` <span class="fail-t" title="${esc(failedOn["group/" + g.key].message)}">newer attempt failed</span>` : ""}</td><td>${qcCell(g.results[0])}</td><td>${ex.size ? `<span class="tag" title="left out as outliers">${ex.size} left out</span>` : ""}${stagedN(g) ? ` <span class="tag drop7">${stagedN(g)} staged · re-fit</span>` : settled(g) ? ` <span class="tag ok7">accepted</span>` : fresh(g) ? ` <span class="tag accent">to review</span>` : ""}</td></tr>`;
  }).join("");
  return `<h1>Group fit</h1><div class="muted" style="margin-bottom:12px">One fit per group of reactions that differ in one condition${scopeNote(sc, "group")}</div>
    ${chipRow(q, counts, "A group can be fitted once all its reactions are counted.")}
    <div class="tablewrap"><table class="t ptab"><thead><tr><th class="ck"></th><th>Group</th><th>Varies</th><th>Fit</th><th>Inputs</th><th>Result</th><th>QC</th><th>Outliers</th></tr></thead><tbody>${rows || `<tr><td colspan="8"><div class="empty" style="margin:12px">Nothing here. <a href="#" data-q="f=">Show all</a></div></td></tr>`}</tbody></table></div>`;
}
function viewSeriesFit(sc, q) {
  cliCmd = "nerd run tempgrad --dry-run";
  const nmr = curExp === NMRX, list = nmr ? (sc && sc.level === "reaction" ? [sc.parent] : sc && sc.level === "series" ? [sc] : NMRS) : [TS];
  const rows = list.map((s) => {
    const kids = s.children, fitted = kids.filter((c) => c.results.length).length, st = ownStatus(s);
    const modes = [...new Set(s.results.map((r) => r.settings.mode))];
    return `<tr class="click" data-href="${nodeUrl(s)}">${ckCell("series/" + s.key, fitted < 2, "Needs at least two fitted members")}<td><b>${esc(s.name)}</b></td><td>temperature</td>
      <td class="tabnum">${fitted}/${kids.length} ${nmr ? "reactions" : "groups"} fitted</td><td>${resCell(s.results, st)}</td><td>${modes.map((m) => `<span class="tag">${m}</span>`).join(" ")}</td></tr>`;
  }).join("");
  return `<div class="row between"><div><h1>Series fit</h1><div class="muted" style="margin-bottom:12px">One fit per series: ${nmr ? "NMR reactions" : "groups"} that differ in one condition, here temperature${scopeNote(sc && sc.level === "series" ? sc : null, "series")}</div></div>${nmr ? "" : `<button class="btn" data-act="mkseries">Make a series…</button>`}</div>
    <div class="tablewrap"><table class="t ptab"><thead><tr><th class="ck"></th><th>Series</th><th>Varies</th><th>Inputs</th><th>Result</th><th>Mode</th></tr></thead><tbody>${rows}</tbody></table></div>
    <div class="faint" style="margin-top:8px">A series uses one group fit per member. Pick which in the Run dialog.</div>`;
}
function viewReactionFit(sc, q) {
  cliCmd = "nerd run nmr_kinetic_fit --dry-run";
  const f = q.f || "all", list = !sc ? nmrNodes : sc.level === "series" ? sc.children : [sc], counts = { notrun: 0, attention: 0 };
  let rows = "";
  NMRS.forEach((s) => {
    const mine = list.filter((n) => n.parent === s); if (!mine.length) return;
    const lines = mine.map((n) => { const st = ownStatus(n); if (st === "notrun") counts.notrun++; if (["failed", "completed_with_warnings"].includes(st)) counts.attention++;
      if (f === "notrun" && st !== "notrun") return ""; if (f === "attention" && !["failed", "completed_with_warnings"].includes(st)) return "";
      return `<tr class="click" data-href="${nodeUrl(n)}">${ckCell("reaction/" + n.key)}<td>${esc(n.name)}</td><td>${esc(n.x.substrate)}</td><td>${resCell(n.results, st)}</td><td>${qcCell(n.results[0])}</td></tr>`; }).join("");
    rows += `<tr class="grp"><td class="ck"><input type="checkbox" data-act="selmany" data-keys="${mine.map((n) => "reaction/" + n.key).join(",")}"></td><td colspan="4"><b>${esc(s.name)}</b></td></tr>` + lines;
  });
  return `<h1>Reaction fit</h1><div class="muted" style="margin-bottom:12px">One kinetic fit per NMR reaction${scopeNote(sc, "reaction")}</div>${chipRow(q, counts, "Select reactions to fit them.")}
    <div class="tablewrap"><table class="t ptab"><thead><tr><th class="ck"></th><th>Reaction</th><th>Substrate</th><th>Result</th><th>QC</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

/* selection → action bar (Process) or compare bar (Interpret) */
function renderActionBar(parts, q) {
  const el = $("#actionbar");
  if (parts[2] === "interpret") {
    if (!state.icmp.length || q.cmp) { el.classList.remove("open"); return; }
    el.innerHTML = `<b>${state.icmp.length} selected</b><span class="faint">${state.icmp.length < 2 ? "Select one more to compare." : ""}</span>${state.icmp.length >= 2 ? `<a class="btn primary" href="#/p/${curExp}/interpret?cmp=${state.icmp.map(sid6).join(",")}">Compare</a>` : ""}<button class="btn ghost" data-act="icmpclear">Clear</button>`;
    el.classList.add("open"); return;
  }
  const info = tabInfo(parts[2]);
  if (!info || !selection.size || q.run) { el.classList.remove("open"); return; }
  const what = { count: "sequencing sample", group: "group", series: "series", reaction: "NMR reaction" }[info[0]], n = selection.size;
  el.innerHTML = `<b>${n} ${what}${n > 1 && what !== "series" ? "s" : ""}</b><button class="btn primary" data-act="openrun" data-step="${info[3]}">Run ${info[1].toLowerCase()}…</button><button class="btn ghost" data-act="clearsel">Clear</button>`;
  el.classList.add("open");
}

/* ---------- interpret views ---------- */
const savedOf = (n) => n.results.filter((r) => r.saved_to_lab);
function viewInterpret(sc, q, view) {
  cliCmd = "nerd lab list";
  if (q.cmp) return viewCompare(q);
  const proc = `#/p/${curExp}/${defaultTab(curExp)}`;
  const emptyFor = (lbl, n) => `<div class="empty"><div class="big">◆</div>Nothing from ${esc(lbl)} is in the lab yet.<br><span class="faint"><a href="${n ? modUrl(defaultTab(curExp), n) : proc}">Process it</a> and accept a result.</span></div>`;
  if (!sc) {
    const card = (r, n, lbl, sub, sp) => `<div class="icard ${state.icmp.includes(r.id) ? "on" : ""}"><label class="faint"><input type="checkbox" data-act="icmp" data-id="${r.id}" ${state.icmp.includes(r.id) ? "checked" : ""}> compare</label>
      <a href="${modUrl("interpret", n)}"><b>${esc(lbl)}</b> <span class="faint">${vlabel(r)}</span><div class="faint" style="font-size:11px">${esc(sub)}</div>${sp}</a></div>`;
    const ser = curExp === NMRX ? [] : savedOf(TS).map((r) => card(r, TS, r.settings.mode === "arrhenius" ? "Arrhenius" : "Two-state melt", `${construct.disp_name} · temperature series`, spark(r.payload.sites.map((d) => (d.tm_c ?? (d.activation_energy_kcal_per_mol ?? 0) * 3) || 0), 180, 28)));
    const grp = curExp === NMRX ? [] : sideGroups.flatMap((g) => savedOf(g).slice(0, 1).map((r) => card(r, g, sideLabel(g), g.sub, spark(r.payload.sites.map((d) => (d.log_kobs ?? -6) + 8), 180, 28))));
    const nmc = Object.values(nodes).filter((n) => n.level === "sample" && expOf(n) === curExp && savedOf(n).length).length;
    const nnmr = nmrNodes.filter((n) => savedOf(n).length).length;
    if (!ser.length && !grp.length && !nmc && !nnmr) return `<h1>Interpret</h1><div class="muted" style="margin-bottom:16px">Saved results in ${curExp}</div>` + emptyFor(curExp, null);
    return `<h1>Interpret</h1><div class="muted" style="margin-bottom:6px">Saved results in ${curExp}. They're final: to change one, process it again and save the new version.</div>
      <div class="faint" style="margin-bottom:16px;font-size:12px">Tick any two to compare them: two groups, two people's fits, or two fit modes of one series.</div>
      ${ser.length ? `<h3 class="sh">Series fits</h3><div class="igrid">${ser.join("")}</div>` : ""}
      ${grp.length ? `<h3 class="sh">Group fits</h3><div class="igrid">${grp.join("")}</div>` : ""}
      ${nmc ? `<h3 class="sh">Mut. counts</h3><div class="faint">${nmc} reactions have a saved mut count (saved with the fits that use them). Open a reaction in the sidebar to see its profile.</div>` : ""}`;
  }
  if (sc.level === "series") {
    const rs = savedOf(sc); if (!rs.length) return emptyFor(sc.name, sc);
    const modes = [...new Set(rs.map((r) => r.settings.mode))];
    const plot = (r) => (r.settings.mode === "arrhenius" ? plotArrheniusResult(r, q, null) : plotTempgrad(r, q, null));
    return `<h1>${esc(sc.name)}</h1><div class="muted" style="margin-bottom:12px">Temperature series · ${rs.length} saved fit${rs.length > 1 ? "s" : ""}</div>
      ${modes.length > 1 ? `<div class="notice" style="margin-bottom:12px">Two fit modes are saved for this series. They have different parameters, so they're shown side by side, not overlaid.</div><div class="i2">${rs.map((r) => `<div><div class="row" style="gap:8px;margin-bottom:6px"><b>${r.settings.mode}</b><span class="faint">${vlabel(r)}</span></div>${plot(r)}</div>`).join("")}</div>` : plot(rs[0])}
      <h3 class="sh">Its groups</h3><div class="igrid">${sc.children.filter((g) => savedOf(g).length).map((g) => `<a class="icard" href="${modUrl("interpret", g)}"><b class="mono">${g.name}</b> <span class="faint">${g.sub}</span>${spark(savedOf(g)[0].payload.sites.map((d) => (d.log_kobs ?? -6) + 8), 180, 24)}</a>`).join("")}</div>`;
  }
  if (sc.level === "group" || sc === EP) {
    const rs = savedOf(sc); if (!rs.length) return emptyFor(sideLabel(sc), sc);
    const cur = rs[0], other = q.with ? nodes["group/" + q.with] : null, cmpR = other ? savedOf(other)[0] : null;
    const peers = TS.children.filter((g) => g !== sc && savedOf(g).length);
    return `<h1>${esc(sideLabel(sc))} <span class="faint" style="font-weight:400">${esc(sc.sub)}</span></h1><div class="muted" style="margin-bottom:10px">Group fit · kinetic time course · ${vlabel(cur)} · accepted</div>
      <div class="row wrap" style="gap:6px;margin-bottom:12px"><span class="faint">Compare with</span>${peers.map((g) => `<button class="fchip ${other === g ? "on" : ""}" data-q="with=${other === g ? "" : g.key}">${g.name} <span class="faint">${g.sub}</span></button>`).join("")}</div>
      ${plotRates(cur, q, cmpR)}<div style="margin-top:16px">${plotTimecourse(cur, sc.g, q, cmpR)}</div>`;
  }
  if (sc.level === "sample") {
    const r = savedOf(sc)[0]; if (!r) return emptyFor(sc.name, sc);
    return `<h1 class="mono">${esc(sc.name)}</h1><div class="muted" style="margin-bottom:12px">Mut. count · ${vlabel(r)} · saved with the ${esc(sc.parent?.name || "")} group fit</div>${plotReactivity(r, q, null, null)}<div style="margin-top:16px;max-width:420px">${plotStructure(r)}</div>`;
  }
  const r = savedOf(sc)[0]; return r ? plotNmrReaction(r, sc) : emptyFor(rxLabel(sc), sc);
}
function viewCompare(q) {
  const rs = q.cmp.split(",").map((s) => results.find((r) => r.id.endsWith(s))).filter(Boolean);
  const name = (r) => { const n = nodeOf(r); return n ? (n === EP ? epGroup.label : n.level === "sample" ? n.name.slice(0, 3) : n.name) : subjectName(r); };
  const head = `<div class="row between" style="margin-bottom:12px"><div><h1>Compare</h1><div class="muted">${rs.map((r, i) => `<b>${"AB"[i] || i + 1}</b> ${esc(name(r))} · ${r.step === "tempgrad" ? r.settings.mode + " · " : ""}${vlabel(r)}`).join("&nbsp;&nbsp; ")}</div></div><a class="btn ghost" href="#/p/${curExp}/interpret" data-act="icmpclear">Done</a></div>`;
  if (rs.length < 2) return head + `<div class="empty">Pick two saved results to compare.</div>`;
  const [a, b] = rs;
  if (a.step !== b.step) return head + `<div class="notice">A ${STEPNAME[a.step].toLowerCase()} and a ${STEPNAME[b.step].toLowerCase()} can't be compared directly. Pick two of the same level.</div>`;
  const setRows = [...new Set([...Object.keys(a.settings), ...Object.keys(b.settings)])].filter((k) => typeof a.settings[k] !== "object" || Array.isArray(a.settings[k]));
  const table = `<h3 class="sh">Settings</h3><div class="tablewrap" style="max-width:640px"><table class="t"><thead><tr><th></th><th>A</th><th>B</th></tr></thead><tbody>${setRows.map((k) => { const va = String(a.settings[k] ?? "–"), vb = String(b.settings[k] ?? "–"); return `<tr><td class="muted">${k}</td><td class="mono">${esc(va)}</td><td class="mono ${va !== vb ? "diff" : ""}">${esc(vb)}</td></tr>`; }).join("")}</tbody></table></div>`;
  let body;
  if (a.step === "tempgrad" && a.settings.mode !== b.settings.mode) body = `<div class="notice" style="margin-bottom:12px">Different fit modes: shown side by side.</div><div class="i2">${[a, b].map((r) => (r.settings.mode === "arrhenius" ? plotArrheniusResult(r, q, null) : plotTempgrad(r, q, null))).join("")}</div>`;
  else if (a.step === "tempgrad") body = plotTempgrad(a, q, b);
  else if (a.step === "timecourse") { const n = nodeOf(a); body = plotRates(a, q, b) + (n?.g ? `<div style="margin-top:16px">${plotTimecourse(a, n.g, q, b)}</div>` : ""); }
  else if (a.step === "mut_count") body = plotReactivity(a, q, null, b);
  else body = `<div class="i2">${[a, b].map((r) => plotNmrReaction(r, nodeOf(r))).join("")}</div>`;
  return head + body + table;
}

/* ---------- right: this reaction (its inputs), this result, tasks, to save, activity ---------- */
function reactionPanel(sc) {
  const ro = !isOwner();
  if (sc.level === "reaction") { const x = sc.x; return kv([["type", x.reaction_type === "deg" ? "degradation" : "adduction"], ["temperature", x.temperature_c + " °C"], ["replicate", x.replicate], ["substrate", x.substrate], ["probe", probes[x.probe].disp_name + " · " + fmtConc(x.probe_concentration_m)], ["buffer", buffers[x.buffer].disp_name], ["instrument", x.nmr_machine]]); }
  const s = sc.s, seqs = seqOf(sc);
  return `${kv([["group", sc.parent ? esc(sideLabel(sc.parent)) : `${sc.rg} <span class="faint">(group of one)</span>`], ["construct", construct.disp_name], ["buffer", buffers[s.buffer].disp_name], ["probe", probes[s.probe].disp_name + " · " + fmtConc(s.probe_concentration_m)], ["temperature", s.temperature_c + " °C"], ["time", s.treated ? fmtTime(s.reaction_time_s) : "untreated (−)"], ["replicate", s.replicate], ["done by", s.done_by]])}
    <div><h4>Sequencing samples</h4>${seqs.map((x) => `<a class="kid" href="${nodeUrl(sc, x.key === "1" ? "" : "?seq=" + x.key)}">${pill([[x.results[0] ? segCls(x.results[0].qc.status) : "", x.results[0] ? "counted" : "not counted"]], ["Mut. count"])}<span>#${x.key} · ${x.run.date} ${x.run.sequencer}${x.topup ? " top-up" : ""}</span><span class="faint">${x.results[0] ? vlabel(x.results[0]) : "not counted"}</span></a>`).join("")}</div>
    <div class="row" style="gap:6px">${ro ? `<span class="faint" style="font-size:12px">Only ${people[F.inputs.owner].netid} can edit inputs.</span>` : `<button class="btn sm">Edit…</button><button class="btn sm" data-act="addseq">Add a sequencing sample…</button>`}</div>`;
}
function renderRight(ctx) {
  const el = $("#right");
  const active = tasks.filter((t) => ["running", "queued", "awaiting"].includes(t.state)).reverse();
  if (state.rightCollapsed) {
    el.innerHTML = `<div class="rail"><button class="ricon" data-act="rcol" title="Open panel  ]">⇤</button>${active.length ? `<button class="ricon" data-act="rcol" title="${active.length} running"><span class="mk run"></span></button>` : ""}</div>`;
    return;
  }
  const recent = tasks.filter((t) => !active.includes(t)).reverse().slice(0, 5);
  const picked = results.filter((r) => r.owner === state.me && r.pick === "picked" && !r.saved_to_lab && (() => { const n = nodeOf(r); return n && expOf(n) === ctx.project; })());
  const sec = (id, title, body, extra = "") => `<section class="rs"><button class="rs-h" data-act="rsec" data-id="${id}"><span>${state.rsec[id] ? "▾" : "▸"} ${title}</span>${extra}</button>${state.rsec[id] ? `<div class="rs-b">${body}</div>` : ""}</section>`;
  const row = (t) => {
    const open = state.trayTask === t.id, link = t.state === "completed" && t.result_count ? `<a href="${t.link || reviewHref(t)}">Review ${t.result_count} result${t.result_count > 1 ? "s" : ""}</a>` : "";
    return `<div class="trow ${open ? "open" : ""}" data-act="traytask" data-id="${t.id}">
      <div class="row" style="gap:6px">${mark(t.state)}<b>${STEPNAME[t.step] || t.step}</b><span class="grow ellip faint">${esc(t.scope)}</span></div>
      ${["running", "queued", "awaiting"].includes(t.state) ? `<div class="pbar"><i style="width:${progressOf(t) * 100}%"></i></div><div class="faint" style="font-size:11px">${t.state === "queued" ? "queued" : t.state === "awaiting" ? "collecting results…" : t.executor === "quest" ? "Quest jobs 4 of 7" : "fitting…"} · ${people[t.owner].netid}</div>` : ""}
      ${t.state === "failed" ? `<div class="muted" style="font-size:12px">${esc(t.message)}</div>` : ""}
      ${link ? `<div style="font-size:12px">${link} <span class="faint">· ${ago(t.created_at)}</span></div>` : ""}
      ${open ? `<pre class="log">${t.step} on ${esc(t.scope)} (${t.executor})\n${t.state === "failed" ? "ERROR " + esc(t.message) : t.state === "completed" ? "done: " + t.result_count + " results" : "…"}</pre><div class="row" style="gap:6px">${t.state === "failed" ? `<button class="btn sm primary" data-act="fixrun">Exclude 078, re-run</button>` : ""}<button class="btn sm">report.html</button></div>` : ""}</div>`;
  };
  const feed = tasks.slice().reverse().slice(0, 5).map((t) => `<li>${person(t.owner)}<span>${t.state === "running" ? "is running" : "ran"} <b>${STEPNAME[t.step] || t.step}</b> on ${esc(t.scope)}</span><span class="faint">${ago(t.created_at)}</span></li>`).join("");
  const sc = ctx.scope, rx = sc && (sc.level === "sample" || sc.level === "reaction");
  el.innerHTML = `<div class="rb-top"><span></span><button class="btn ghost sm" data-act="rcol" title="Close panel  ]">⇥</button></div>
    <div class="rb-scroll">
    ${rx ? sec("reaction", sc.level === "reaction" ? "This NMR reaction" : "This reaction", reactionPanel(sc)) : ""}
    ${reviewRightHtml ? sec("details", "This result", reviewRightHtml) : ""}
    ${sec("tasks", "Tasks", `${active.map(row).join("") || `<div class="faint" style="padding:4px 0 8px">Nothing running.</div>`}${recent.length ? `<div class="lh2">Recent</div>${recent.map(row).join("")}` : ""}`, active.length ? `<span class="tag accent">${active.length} running</span>` : "")}
    ${false ? sec("picks", "To save", `<div class="muted" style="margin-bottom:8px">⚑ ${picked.length} picked results are not in the lab yet.</div><a class="btn sm" href="#/p/${ctx.project}/save">Review and save…</a>`) : ""}
    </div>`;
}

/* Quest is checked when a run is sent there, not watched all the time */
function whereStatus(where, n) {
  if (where === "local") return `<div class="qstat faint">Runs here, ${n > 1 ? "one after another" : "now"} · 8 cores</div>`;
  if (!state.questCheck) { state.questCheck = "checking"; setTimeout(() => { state.questCheck = "ok"; state.questAt = Date.now(); if (parse().q.run) renderSheet(parse().q); }, 1100); }
  if (state.questCheck === "checking") return `<div class="qstat"><span class="mk run"></span> Checking the connection to Quest…</div>`;
  return `<div class="qstat">${mark("completed")} Quest connected · ${n} job${n > 1 ? "s" : ""} will queue on <span class="mono">normal</span> <a href="#" data-act="questrecheck">check again</a></div>`;
}
/* v6 interactions */
document.addEventListener("click", (e) => {
  if (state.igbOpen && !e.target.closest(".gsmenu") && !e.target.closest("[data-act=igbmenu]")) { state.igbOpen = false; renderLeft(lastCtx); }
  const tr = e.target.closest("tr[data-href]");
  if (tr && !e.target.closest("input,a,button,select")) { location.hash = tr.dataset.href.slice(1); return; }
  const a = e.target.closest("[data-act]"); if (!a) return;
  const act = a.dataset.act;
  if (act === "selmany") { const ks = a.dataset.keys.split(","), all = ks.every((k) => selection.has(k)); ks.forEach((k) => (all ? selection.delete(k) : selection.add(k))); render(); }
  else if (act === "icmp") { const id = a.dataset.id; state.icmp = state.icmp.includes(id) ? state.icmp.filter((x) => x !== id) : [...state.icmp, id].slice(-2); render(); }
  else if (act === "icmpclear") { state.icmp = []; if (a.tagName === "BUTTON") render(); }
  else if (act === "igbmenu") { state.igbOpen = !state.igbOpen; renderLeft(lastCtx); }
  else if (act === "igbset") { state.igb = a.dataset.v; state.igbOpen = false; renderLeft(lastCtx); }
  else if (act === "questrecheck") { e.preventDefault(); state.questCheck = null; renderSheet(parse().q); }
  else if (act === "mkseries") toast(`<span>＋</span><div>Make a series: pick groups that differ in one condition (temperature, additive…). nerd checks that everything else matches.</div>`);
});


/* ======================================================================
 * v7 (see ../ui-plan-v6.md §10)
 *   modes  : Process | Interpret, a slide switch at the top of the sidebar. The whole app changes look:
 *            Process is amber with a work-in-progress stripe; Interpret is the lab's violet.
 *   steps  : Mut. count › Group fit › Series fit (optional) › Save, a stepper with counts,
 *            plus "Next to review" (N), which walks the queue of results that need a verdict.
 *   review : Check › Drop › Re-fit › Accept, a verdict bar on every result page in Process.
 *            Mut. count: drop a whole sequencing sample, with a reason.
 *            Group fit : residual grid; drop a time point at every site, or one point; suggestions.
 *            Drops are staged until you re-fit, inline. Accept replaces pick.
 *   history: runs, drops, accepts and saves, per experiment, out of the way.
 * ====================================================================== */
const T0 = Date.parse("2024-11-30T22:30:00Z"), t0 = Date.now(), nowIso = () => new Date(T0 + Math.max(0, Date.now() - t0)).toISOString();  // the prototype's clock
people[state.me].name = "Edric Choi";  // full name in the sidebar footer
state.acc = new Map(); state.sdrop = new Map(); state.sdropDone = new Set(); state.drops = {}; state.refit = {}; state.hist = []; state.dropAsk = null;
const nkey = (n) => n.level + "/" + n.key;
const dkey = (n, seqK = "1") => "sample/" + n.key + "#" + seqK;
const nodeName = (n) => n === EP ? epGroup.label : n.level === "sample" ? n.name.slice(0, 3) : n.level === "reaction" ? rxLabel(n) : n.name;
const logH = (what, n) => state.hist.unshift({ at: nowIso(), who: state.me, what, exp: n ? expOf(n) : curExp, href: n ? nodeUrl(n) : "" });
const STEPLBL = { count: "Mutation count", group: "Group fit", series: "Series fit", reaction: "Reaction fit", save: "Save" };
const stepsOf = (exp) => (EXPS[exp]?.nmr ? ["reaction", "series"] : ["count", "group", "series"]);

/* what you've accepted: your verdict, else a saved result, else your old pick */
function accRes(n, seqK) {
  const sk = seqK && seqK !== "1" ? "#" + seqK : "";
  const id = state.acc.get(nkey(n) + sk); if (id) return resById[id] || null;
  const rs = sk ? (seqOf(n).find((x) => x.key === seqK)?.results || []) : n.results;
  return rs.find((r) => r.saved_to_lab) || rs.find((r) => r.pick === "picked" && r.owner === state.me) || null;
}
/* a mut count that passed QC is accepted without a click; warnings need you */
/* a step is done for a result only when its latest version is accepted: a new version needs a new verdict */
const settled = (n) => !!n.results.length && accRes(n) === n.results[0];
const fresh = (n) => !!n.results.length && accRes(n) !== n.results[0];
/* prototype data: newer re-fits nobody has looked at yet (after the top-up run, and two others) */
["25_4", "37_4", "52_1", "70_3"].forEach((k, i) => {
  const g = nodes["group/" + k], r0 = g?.results[0]; if (!r0) return;
  const v = Math.max(0, ...g.results.filter((x) => x.owner === state.me).map((x) => x.version)) + 1;
  const nr = { ...r0, id: r0.id.slice(0, -6) + "new" + String(100 + i), owner: state.me, version: v, created_at: new Date(T0 - (i + 1) * 3.6e6).toISOString(), pick: null, saved_to_lab: false, _deep: false,
    qc: i === 2 ? { status: "completed_with_warnings", checks: [{ name: "points_per_fit", value: 5, warn: 6, level: "warn" }] } : { ...r0.qc } };
  results.push(nr); resById[nr.id] = nr; g.results.unshift(nr);
});
const countAccepted = (n, seqK) => { const r = seqOf(n).find((s) => s.key === seqK)?.results[0]; return !!r && (r.qc.status === "completed" || !!accRes(n, seqK)); };
const dropsOf = (g) => (state.drops[g.key] = state.drops[g.key] || { rows: new Map(), pts: new Set() });
const countDropsIn = (g) => g.level !== "group" ? [] : g.children.flatMap((c) => seqOf(c).map((x) => dkey(c, x.key))).filter((k) => state.sdrop.has(k) && !state.sdropDone.has(k));
const stagedN = (g) => { if (g.level !== "group") return 0; const d = dropsOf(g); return d.rows.size + d.pts.size + countDropsIn(g).length; };
function readyToSave(exp) {
  const out = new Set();
  state.acc.forEach((id) => { const r = resById[id]; if (r && !r.saved_to_lab) out.add(r); });
  results.forEach((r) => { if (r.owner === state.me && r.pick === "picked" && !r.saved_to_lab) out.add(r); });
  return [...out].filter((r) => { const n = nodeOf(r); return r.step !== "mut_count" && n && expOf(n) === exp; });
}

/* ---------- the stepper's numbers and the review queue ---------- */
function stepStats(exp) {
  const S = {};
  if (!EXPS[exp]?.nmr) {
    let tot = 0, done = 0, check = 0, dropped = 0;
    rxInScope(null).forEach((n) => seqOf(n).forEach((x) => { tot++; const r = x.results[0]; if (r) done++; if (state.sdrop.has(dkey(n, x.key))) dropped++; else if (r && !countAccepted(n, x.key)) check++; }));
    S.count = { a: done, b: tot, verb: "counted", todo: check, todoTxt: "to check", extra: dropped ? `${dropped} dropped` : "" };
    const gs = sideGroups.filter((g) => g !== EP), stg = gs.filter((g) => stagedN(g)).length;
    S.group = { a: gs.filter(settled).length, b: gs.length, verb: "accepted", todo: gs.filter(fresh).length, todoTxt: "to review", extra: stg ? `${stg} to re-fit` : "" };
    S.series = { a: [TS].filter(settled).length, b: 1, verb: "accepted", todo: [TS].filter(fresh).length, todoTxt: "to review", opt: true };
  } else {
    S.reaction = { a: nmrNodes.filter(settled).length, b: nmrNodes.length, verb: "accepted", todo: nmrNodes.filter(fresh).length, todoTxt: "to review" };
    S.series = { a: NMRS.filter(settled).length, b: NMRS.length, verb: "accepted", todo: NMRS.filter(fresh).length, todoTxt: "to review", opt: true };
  }
  S.save = { a: readyToSave(exp).length };
  return S;
}
function queueOf(exp, step) {
  const Q = [], nmr = !!EXPS[exp]?.nmr;
  if (step === "count" && !nmr) rxInScope(null).forEach((n) => seqOf(n).forEach((x) => { if (x.key === "1" && x.results[0] && !state.sdrop.has(dkey(n, x.key)) && !countAccepted(n, x.key)) Q.push({ n, seq: "1", href: nodeUrl(n), label: `${nodeName(n)} · ${n.sub}` }); }));
  if (step === "group" && !nmr) {
    const gs = sideGroups.filter((g) => g !== EP && g.results.length);
    gs.filter((g) => stagedN(g)).concat(gs.filter((g) => !stagedN(g) && fresh(g))).forEach((g) => Q.push({ n: g, href: nodeUrl(g), label: `${g.name} · ${g.sub}` }));
  }
  if (step === "series") (nmr ? NMRS : [TS]).filter(fresh).forEach((s) => Q.push({ n: s, href: nodeUrl(s), label: s.name }));
  if (step === "reaction" && nmr) nmrNodes.filter(fresh).forEach((n) => Q.push({ n, href: nodeUrl(n), label: rxLabel(n) }));
  return Q;
}
/* the next thing that needs you: this step's queue first, then the steps after it */
function nextUp(exp, module) {
  const st = stepsOf(exp), onSave = module === "save"; let i = onSave ? 0 : st.indexOf(module); if (i < 0) i = 0;
  const seq = parse().q.seq || "1";
  for (let j = i; j < st.length; j++) {
    const k = st[j];
    if (k === "save") { const n = readyToSave(exp).length; return n && j > i && !onSave ? { href: `#/p/${exp}/save`, label: `Next: Save ${n}`, title: `${n} accepted results are ready to save` } : null; }
    const Q = queueOf(exp, k).filter((x) => !(reviewNode && x.n === reviewNode && (x.seq || "1") === seq));
    if (Q.length) return { href: Q[0].href, label: j === i && !onSave ? `Next to review · ${Q.length}` : `Next: ${STEPLBL[k]} · ${Q.length}`, title: `${STEPLBL[k]} · ${Q[0].label}` };
  }
  return null;
}

/* ---------- icons (Tabler-style strokes) ---------- */
const ICON = {
  wrench: `<path d="M7 10h3v-3l-3.5 -3.5a6 6 0 0 1 8 8l6 6a2 2 0 0 1 -3 3l-6 -6a6 6 0 0 1 -8 -8l3.5 3.5"/>`,
  brain: `<path d="M15.5 13a3.5 3.5 0 0 0 -3.5 3.5v1a3.5 3.5 0 0 0 7 0v-1.8"/><path d="M8.5 13a3.5 3.5 0 0 1 3.5 3.5v1a3.5 3.5 0 0 1 -7 0v-1.8"/><path d="M17.5 16a3.5 3.5 0 0 0 0 -7h-.5"/><path d="M19 9.3v-2.8a3.5 3.5 0 0 0 -7 0"/><path d="M6.5 16a3.5 3.5 0 0 1 0 -7h.5"/><path d="M5 9.3v-2.8a3.5 3.5 0 0 1 7 0v10"/>`,
  history: `<path d="M12 8l0 4l2 2"/><path d="M3.05 11a9 9 0 1 1 .5 4m-.5 5v-5h5"/>`,
};
const ic = (k, sz = 15) => `<svg class="ic7" viewBox="0 0 24 24" width="${sz}" height="${sz}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICON[k]}</svg>`;

/* ---------- the mode switch (sidebar) ---------- */
function modeSwitch(ctx, rail) {
  const exp = ctx.project || curExp || PROJECT, sc = ctx.scope, qs = sc ? "?" + scopeParam(sc) : "", m = ctx.mode || state.mode || "process";
  const hp = `#/p/${exp}/${defaultTab(exp)}${qs}`, hi = `#/p/${exp}/interpret${qs}`;
  if (rail) return `<a class="ricon mr ${m === "process" ? "on p" : ""}" href="${hp}" title="Process  M">${ic("wrench", 16)}</a><a class="ricon mr ${m === "interpret" ? "on i" : ""}" href="${hi}" title="Interpret  M">${ic("brain", 16)}</a><span style="height:6px"></span>`;
  return `<div class="mswitch ${m === "interpret" ? "i" : "p"}" role="tablist" aria-label="Mode"><span class="thumb"></span>
    <a href="${hp}" role="tab" aria-selected="${m === "process"}" title="Check, fix and accept results  M">${ic("wrench")} Process</a><a href="${hi}" role="tab" aria-selected="${m === "interpret"}" title="Look at saved results  M">${ic("brain")} Interpret</a></div>`;
}

/* ---------- top: where you are · the mode · the steps ---------- */
const MODEDESC = { process: "drafts · nothing is final until you accept it", interpret: "accepted results · final" };
function renderTop(ctx) {
  const active = tasks.filter((t) => ["running", "queued", "awaiting"].includes(t.state)).length;
  const loaded = !!EXPS[ctx.project]?.loaded, sc = ctx.scope, proc = ctx.mode === "process", mod = ctx.module;
  const crumb = ctx.project
    ? `<a href="#/p/${ctx.project}/${mod}">${esc(ctx.project)}</a>${sc ? pathOf(sc).filter((n) => n.level !== "series" || n === sc || n === EP).map((n) => `<span class="sep">›</span><a href="${modUrl(mod, n)}" class="${n === sc ? "cur" : ""}">${esc(n.level === "sample" ? n.name : n === EP ? epGroup.label : n.level === "reaction" ? rxLabel(n) : n.name)}</a>`).join("") : mod === "history" ? `<span class="sep">›</span><span class="cur">History</span>` : ""}${loaded && !isOwner() ? ` <span class="tag">collaborator</span>` : ""}`
    : `<span>${PLACE[ctx.module] || ""}</span>`;
  const badge = ctx.project ? `<span class="mbadge ${proc ? "p" : "i"}" title="${MODEDESC[ctx.mode]}">${proc ? ic("wrench", 13) + " Process" : ic("brain", 13) + " Interpret"}</span>` : "<span></span>";
  $("#top").innerHTML = `<div class="trow1"><div class="crumb">${crumb}</div>${badge}<div class="tright">
    ${ctx.project && loaded ? `<a class="btn ghost sm ${mod === "history" ? "on" : ""}" href="#/p/${ctx.project}/history" title="Runs, drops, accepts and saves in this experiment">${ic("history", 14)} History</a>` : ""}
    <button class="btn ghost sm mono" data-act="cli" title="Command line: ${esc(cliCmd)} (click to copy)">›_</button>
    ${state.rightCollapsed ? `<button class="btn ghost sm" data-act="rcol" title="Open panel  ]">${active ? `<span class="mk run"></span>${active} running` : "Tasks"} ⇤</button>` : ""}</div></div>
    ${proc && loaded && mod !== "import" ? stepper(ctx) : ""}`;
}
function stepper(ctx) {
  const exp = ctx.project, st = stepsOf(exp), sc = ctx.scope;
  const items = st.map((k) => { const [c, t] = stepSeg(exp, k);
    return `<a href="${k === "save" ? `#/p/${exp}/save` : modUrl(k, sc)}" class="st7 ${ctx.module === k ? "on" : ""} ${k === "series" ? "opt" : ""}" ${k === "series" ? `title="Optional: not every experiment has a series"` : ""}>${STEPLBL[k]}</a>`; }).join(`<span class="chev">›</span>`);
  return `<div class="trow2 s7"><nav class="steps7">${items}</nav></div>`;
}

/* ---------- verdict bar: Check › Drop › Re-fit › Accept ---------- */
const WHY = ["Failed sequencing run", "Odd sample", "Low depth", "Other"];
function verdictBar(n, seqK, cur) {
  const isCount = n.level === "sample", isGroup = n.level === "group" && n.step === "timecourse";
  const acc = isCount ? (accRes(n, seqK) || (cur.qc.status === "completed" ? cur : null)) : accRes(n);
  const dk = isCount ? dkey(n, seqK) : null, dropped = dk && state.sdrop.has(dk);
  const staged = isGroup ? stagedN(n) : 0, rf = state.refit[n.key], running = rf?.st === "running";
  const stage = dropped ? 2 : running || staged ? 2 : acc === cur ? 4 : rf?.st === "done" && rf.to === cur ? 3 : 0;
  const loopNames = ["Check", "Drop", "Re-fit", "Accept"];
  const loop = `<div class="loop">${loopNames.map((l, i) => `<span class="s ${i < stage || stage === 4 ? "done" : i === stage ? "on" : ""} ${i === 1 || i === 2 ? "opt" : ""}">${i < stage || stage === 4 ? "✓ " : ""}${l}</span>`).join(`<span class="faint">›</span>`)}
    <span class="grow"></span><span class="faint" style="font-size:11px">${isGroup ? "Drop and Re-fit only if something looks off" : isCount ? "Drop a sequencing sample that failed" : ""}</span></div>`;
  const warns = cur.qc.checks.filter((c) => c.level !== "ok");
  const qc = cur.qc.status === "completed" ? `${mark("completed")} QC passed${cur.qc.checks.length ? ` · ${cur.qc.checks.length} check${cur.qc.checks.length > 1 ? "s" : ""}` : ""}` : `${mark(cur.qc.status)} ${warns.map((c) => `${c.name} <b class="tabnum">${c.value}</b> <span class="faint">(warn below ${c.warn})</span>`).join(" · ") || "QC " + cur.qc.status}`;
  const sug0 = isGroup ? residModel(n, cur) : null, dd = isGroup ? dropsOf(n) : null;
  const sug = sug0 && { sugRows: sug0.sugRows.filter((k) => !dd.rows.has(k)), sugPts: sug0.sugPts.filter((k) => !dd.pts.has(k)) };
  const sugTxt = sug && (sug.sugRows.length || sug.sugPts.length)
    ? ` · <span class="sugt">suggested outliers: ${[sug.sugRows.length ? `${sug.sugRows.length} time point${sug.sugRows.length > 1 ? "s" : ""} (${sug.sugRows.map((k) => esc(nodes["sample/" + k].name.slice(0, 3))).join(", ")})` : "", sug.sugPts.length ? `${sug.sugPts.length} single point${sug.sugPts.length > 1 ? "s" : ""}` : ""].filter(Boolean).join(", ")}</span>` : isGroup ? ` · <span class="faint">no outliers suggested</span>` : "";
  const nx = nextUp(curExp, tabOf(n)), next = nx ? `<a class="btn ghost" href="${nx.href}" title="${esc(nx.title)}  ·  N">${esc(nx.label)} ›</a>` : "";
  const acceptBtn = (primary) => `<button class="btn ${primary ? "primary" : ""}" data-act="accept7" data-k="${nkey(n)}" data-seq="${seqK}" data-id="${cur.id}" title="Accepting makes it final and shows it in Interpret  ·  A">✓ Accept ${vlabel(cur)}</button>`;
  let act = "";
  if (dropped) act = `<span class="tag drop7">✕ dropped from fits</span><span>${esc(state.sdrop.get(dk))}.</span>${n.parent && n.parent.results.length ? `<span class="muted">Re-fit happens in the group: ${esc(nodeName(n.parent))} needs a re-fit without it.</span> <a href="${nodeUrl(n.parent)}">Go to ${esc(nodeName(n.parent))} ›</a>` : `<span class="muted">No group fit uses it yet, so nothing needs a re-fit.</span>`}<span class="grow"></span><button class="btn ghost sm" data-act="undrop" data-k="${dk}">Undo</button>${next}`;
  else if (running) act = `<span class="mk run"></span><b>Re-fitting ${esc(n.name)}</b><span class="muted">without ${rf.desc}…</span><div class="pbar" style="width:160px"><i style="width:60%"></i></div>`;
  else if (isGroup && staged) act = `<b>${staged} staged</b><span class="muted">${stagedDesc(n)}</span><span class="grow"></span><button class="btn ghost sm" data-act="clearstaged" data-g="${n.key}">Clear</button><button class="btn primary" data-act="refit7" data-g="${n.key}">↻ Re-fit without them</button>${acceptBtn(false).replace("Accept", "Accept as is:")}`;
  else if (acc === cur) act = `<span class="tag ok7">✓ accepted</span><span class="muted">${isCount && !accRes(n, seqK) ? "Passed QC, so it's accepted without a click." : `${vlabel(cur)} is final and shows in Interpret.`}</span><span class="grow"></span>${isCount ? `<button class="btn ghost sm" data-act="dropask" data-k="${dk}">Drop from fits…</button>` : ""}${!isCount || accRes(n, seqK) ? `<button class="btn ghost sm" data-act="unaccept7" data-k="${nkey(n)}" data-seq="${seqK}">Undo</button>` : ""}${next}`;
  else act = `${acc ? `<span class="muted">${vlabel(acc)} is accepted; this newer one is ${vlabel(cur)} and needs a verdict.</span>` : ""}<span class="grow"></span>${isCount ? `<button class="btn" data-act="dropask" data-k="${dk}">✕ Drop from fits…</button>` : ""}${acceptBtn(true)}${next}`;
  const ask = isCount && state.dropAsk === dk && !dropped ? `<div class="why"><span class="muted">Why drop this sequencing sample?</span>${WHY.map((w) => `<button class="btn sm" data-act="dropwhy" data-k="${dk}" data-why="${w}">${w}</button>`).join("")}<button class="btn ghost sm" data-act="dropask" data-k="">Cancel</button></div>` : "";
  const chg = rf?.st === "done" && rf.to === cur ? `<div class="chg"><b>What changed from ${vlabel(rf.from)}</b> · without ${rf.desc} · median R² ${rf.r2a} → <b>${rf.r2b}</b> · ${rf.moved} sites moved k<sub>obs</sub> by more than 1.5×</div>` : "";
  const kd = isGroup ? kdegFlags(n, cur) : null, kdTxt = kd ? (kd.length ? ` · <a href="#plot-kdeg" class="sugt" data-act="tokdeg">k<sub>deg</sub>: ${kd.join(", ")}</a>` : ` · <span class="faint">k<sub>deg</sub> checks pass</span>`) : "";
  return `<div class="vbar ${dropped ? "dropped" : acc === cur ? "accepted" : ""}">${loop}<div class="vrow7">${qc}${kdTxt}${sugTxt}</div>${chg}<div class="vrow7">${act}</div>${ask}</div>`;
}
function stagedDesc(g) {
  const d = dropsOf(g), cd = countDropsIn(g), parts = [];
  if (d.rows.size) parts.push(`${d.rows.size} time point${d.rows.size > 1 ? "s" : ""} (${[...d.rows.keys()].map((k) => nodes["sample/" + k].name.slice(0, 3)).join(", ")})`);
  if (cd.length) parts.push(`${cd.length} dropped in Mut. count (${cd.map((k) => k.split("/")[1].split("#")[0]).map((k) => nodes["sample/" + k].name.slice(0, 3)).join(", ")})`);
  if (d.pts.size) parts.push(`${d.pts.size} single point${d.pts.size > 1 ? "s" : ""}`);
  return parts.join(" · ");
}

/* ---------- residual grid: time points × sites ---------- */
const hz = (a, b) => { let h = Math.imul(a + 1, 73856093) ^ Math.imul(b + 1, 19349663); h = Math.imul(h ^ (h >>> 13), 1274126177); h ^= h >>> 16; return ((h >>> 0) % 10007) / 10007; };
const hstr = (s) => Math.abs([...s].reduce((a, c) => (Math.imul(a, 31) + c.charCodeAt(0)) | 0, 7));
function residModel(g, r) {  // prototype data: residuals in SDs, one bad time point in some groups, a few spikes
  const rows = g.children.filter((c) => c.s.treated), sites = r.payload.sites.map((d) => d.site), gh = hstr(g.key);
  const bad = g.key === "25_4" || gh % 3 === 0 ? 1 + (gh >> 3) % Math.max(1, rows.length - 1) : -1;
  const used = new Set(r.uses.map((u) => u.id)), out = (c) => c.results.length && !c.results.some((x) => used.has(x.id));
  const exPts = new Set(r.settings.exclude_points || []);
  const z = rows.map((c, i) => sites.map((s) => { let v = (hz(s, i + gh % 97) + hz(s + 7, i + 3) + hz(s + 13, i + 5) - 1.5) * 2; if (i === bad) v += 2.3 * (hz(s, 99) > 0.2 ? 1 : -0.3); if (hz(s * 3 + gh % 11, i * 5 + 1) > 0.99) v = (v >= 0 ? 1 : -1) * 3.3; return v; }));
  const sugRows = rows.filter((c, i) => !out(c) && z[i].reduce((a, v) => a + Math.abs(v), 0) / sites.length > 1.6).map((c) => c.key);
  const sugPts = []; rows.forEach((c, i) => { if (out(c) || sugRows.includes(c.key)) return; sites.forEach((s, j) => { if (Math.abs(z[i][j]) > 2.8 && !exPts.has(s + "|" + c.key)) sugPts.push(s + "|" + c.key); }); });
  return { rows, sites, z, sugRows, sugPts, out, exPts };
}
function residGrid(g, r) {
  const M = residModel(g, r), d = dropsOf(g), cd = new Set(countDropsIn(g).map((k) => k.split("/")[1].split("#")[0]));
  const col = (v) => `color-mix(in oklab, ${v < 0 ? "var(--s1)" : "var(--s2)"} ${Math.min(100, Math.round((Math.abs(v) / 3.3) * 100))}%, var(--surface-2))`;
  const head = `<tr><th></th>${M.sites.map((s, j) => `<th class="sx">${j % 5 === 0 ? s : ""}</th>`).join("")}<th></th></tr>`;
  const body = M.rows.map((c, i) => {
    const out = M.out(c), st = d.rows.has(c.key), viaCount = cd.has(c.key), sugR = M.sugRows.includes(c.key);
    const note = out ? `<span class="faint">left out in ${vlabel(r)}</span>` : viaCount ? `<span class="tag drop7">dropped in Mut. count</span>` : st ? `<span class="tag drop7">✕ staged</span>` : sugR ? `<span class="sugt">suggested</span>` : "";
    return `<tr class="${out ? "out" : ""} ${st || viaCount ? "strow" : ""} ${sugR && !st ? "sugrow" : ""}"><th class="rl" ${out ? "" : `data-act="droprow" data-g="${g.key}" data-c="${c.key}"`} title="${out ? "Already left out" : st ? "Put this time point back" : "Drop this time point at every site (drops reaction " + c.name.slice(0, 3) + " from this fit)"}"><span class="mono">${c.name.slice(0, 3)}</span> ${fmtTime(c.s.reaction_time_s)}</th>
      ${M.sites.map((s, j) => { const k = s + "|" + c.key, ex = M.exPts.has(k), sp = d.pts.has(k), sg = M.sugPts.includes(k), v = M.z[i][j];
        return `<td class="c ${ex ? "ex" : ""} ${sp ? "st" : ""} ${sg && !sp ? "sug" : ""}" style="background:${col(v)}" ${out || st || viaCount ? "" : `data-act="droppt" data-g="${g.key}" data-k="${k}"`} ${tipAttr(`<b>${s}</b> · ${esc(c.name.slice(0, 3))} ${fmtTime(c.s.reaction_time_s)}<br>residual ${v >= 0 ? "+" : ""}${v.toFixed(1)} SD${ex ? "<br>left out in " + vlabel(r) : sp ? "<br>staged: click to put back" : "<br>click to drop this one point"}`)}></td>`; }).join("")}
      <td class="rn">${note}</td></tr>`;
  }).join("");
  const nSug = M.sugRows.filter((k) => !d.rows.has(k)).length + M.sugPts.filter((k) => !d.pts.has(k)).length;
  return `<div class="rgrid card7"><div class="row between" style="margin-bottom:6px"><div><b>Residuals</b> <span class="faint">observed − fit, in SDs, for every site at every time point</span></div>
      <div class="row" style="gap:6px">${nSug ? `<button class="btn sm" data-act="stagesug" data-g="${g.key}">Stage ${nSug} suggestion${nSug > 1 ? "s" : ""}</button>` : ""}</div></div>
    <div class="legend" style="margin-bottom:4px;font-size:11px"><span style="--c:var(--s1)">below fit</span><span style="--c:var(--s2)">above fit</span><span><i class="sw sug"></i>suggested outlier</span><span><i class="sw st"></i>dropped</span><span class="faint">Click a time point to drop it at every site; click a cell to drop one point.</span></div>
    <div style="overflow-x:auto"><table>${head}${body}</table></div></div>`;
}

/* ---------- re-fit, inline ---------- */
function refit7(g) {
  const r0 = g.results[0], d = dropsOf(g), cd = countDropsIn(g);
  const drop = g.children.filter((c) => d.rows.has(c.key) || cd.some((k) => k.startsWith("sample/" + c.key + "#")));
  const nPts = d.pts.size, pts = [...(r0.settings.exclude_points || []), ...d.pts];
  const desc = [drop.length ? `${drop.length} time point${drop.length > 1 ? "s" : ""} (${drop.map((c) => c.name.slice(0, 3)).join(", ")})` : "", nPts ? `${nPts} single point${nPts > 1 ? "s" : ""}` : ""].filter(Boolean).join(" and ");
  state.refit[g.key] = { st: "running", from: r0, desc };
  d.rows.clear(); d.pts.clear(); cd.forEach((k) => state.sdropDone.add(k));
  logH(`Re-fit ${g.name} without ${desc}`, g); render();
  setTimeout(() => {
    const ids = new Set(drop.flatMap((c) => c.results.map((x) => x.id)));
    const v = Math.max(0, ...g.results.filter((x) => x.owner === state.me).map((x) => x.version)) + 1, gh = hstr(g.key);
    let moved = 0;
    const sites = r0.payload.sites.map((s) => { const m = hz(s.site, gh % 53 + v) > 0.92; if (m) moved++; const k = s.kobs_per_s * (m ? 0.62 : 1); return { ...s, r2: +Math.min(0.995, (+s.r2 || 0.9) + 0.02 + (drop.length ? 0.025 : 0)).toFixed(3), kobs_per_s: k, log_kobs: Math.log10(k) }; });
    const nr = { ...r0, id: r0.id.slice(0, -6) + "v7" + String(Date.now()).slice(-4), owner: state.me, version: v, created_at: nowIso(), pick: null, saved_to_lab: false, _deep: false,
      uses: r0.uses.filter((u) => !ids.has(u.id)), settings: { ...r0.settings, exclude: [...new Set([...(r0.settings.exclude || []), ...drop.map((c) => c.s.id)])], exclude_points: pts },
      qc: { status: "completed", checks: r0.qc.checks.map((c) => ({ ...c, level: "ok" })) }, payload: { ...r0.payload, sites } };
    results.push(nr); resById[nr.id] = nr; g.results.unshift(nr);
    const mr = (rs) => med(rs.map((s) => +s.r2)).toFixed(2);
    state.refit[g.key] = { st: "done", from: r0, to: nr, desc, r2a: mr(r0.payload.sites), r2b: mr(sites), moved };
    if (parse().q.r) setQ({ r: "" }); else render();
    toast(`${mark("completed")}<div><b>${esc(g.name)} re-fitted: ${vlabel(nr)}</b><br>Look at the fits, then accept.</div>`);
  }, 1400);
}

/* ---------- accept ---------- */
function accept7(n, seqK, r) {
  if (!n || !r) return;
  state.acc.set(nkey(n) + (seqK && seqK !== "1" ? "#" + seqK : ""), r.id); if (r.owner === state.me) r.pick = "picked";
  r._deep = false; saveDeep(r);  // accepting is saving: it's final and shows in Interpret, with what it uses
  logH(`Accepted ${STEPNAME[r.step] || r.step} ${vlabel(r)} on ${nodeName(n)}`, n);
  const nx = nextUp(curExp, tabOf(n));
  toast(`${mark("completed")}<div><b>Accepted ${esc(nodeName(n))} · ${vlabel(r)}</b>${nx ? `<br><span class="faint">Now: ${esc(nx.title)}</span>` : "<br>Nothing else waiting on you."}</div>`);
  if (nx) location.hash = nx.href.slice(1); else render();
}

/* ---------- Save: the last step ---------- */
function viewSave7(q) {
  cliCmd = "nerd lab save";
  const list = readyToSave(curExp), by = {}; list.forEach((r) => (by[r.step] = by[r.step] || []).push(r));
  const S = stepStats(curExp), st = stepsOf(curExp).filter((k) => k !== "save");
  const usesSummary = (rs) => { const u = rs.flatMap((r) => r.uses.filter((x) => x.kind === "result").map((x) => resById[x.id])).filter(Boolean); const n = new Set(u.map((x) => x.id)).size, inLab = u.filter((x) => x.saved_to_lab).length; return n ? `brings the ${n} result${n > 1 ? "s" : ""} it uses${inLab ? ` (${inLab} already in the lab)` : ""} and their inputs` : "brings its inputs"; };
  const status = st.map((k) => { const s = S[k], ok = s.b && s.a === s.b && !s.todo; return `<a class="svs ${ok ? "ok" : s.todo ? "todo" : ""}" href="${modUrl(k, null)}"><b>${STEPLBL[k]}</b>${s.opt ? ` <span class="optl">optional</span>` : ""}<span>${s.a}/${s.b} ${s.verb}</span>${s.todo ? `<span class="todo">${s.todo} ${s.todoTxt} ›</span>` : ok ? `<span class="okt">✓ done</span>` : ""}</a>`; }).join("");
  return `<h1>Save to lab</h1><div class="muted" style="margin-bottom:14px">The last step. What you accepted goes to the lab, with everything it uses, and becomes final. You'll find it in Interpret.</div>
    <div class="svrow">${status}</div>
    ${list.length ? `<div class="tablewrap" style="max-width:920px;margin-top:16px"><table class="t"><thead><tr><th style="width:28px"></th><th>Accepted result</th><th>Brings</th><th>QC</th></tr></thead><tbody>${Object.entries(by).map(([step, rs]) => `
      <tr class="grp"><td><input type="checkbox" checked></td><td colspan="3"><b>${rs.length} ${STEPNAME[step] || step}</b></td></tr>
      ${rs.map((r) => { const n = nodeOf(r); return `<tr><td></td><td><a href="${n ? nodeUrl(n, "?r=" + sid6(r.id)) : "#"}">${esc(n ? nodeName(n) : subjectName(r))}</a> <span class="faint">${n?.sub ? esc(n.sub) + " · " : ""}${vlabel(r)}</span>${r.settings.exclude?.length ? ` <span class="tag">${r.settings.exclude.length} left out</span>` : ""}</td><td class="muted">${usesSummary([r])}</td><td>${mark(r.qc.status)}</td></tr>`; }).join("")}`).join("")}</tbody></table></div>
      <div class="row" style="margin-top:14px;gap:10px"><button class="btn lab7" data-act="savelab7">◆ Save ${list.length} to lab</button><span class="faint">Mut. counts aren't listed: they're saved with the fits that use them.</span></div>`
    : `<div class="empty" style="margin-top:16px"><div class="big">◆</div>Nothing accepted and unsaved.<br><span class="faint">Accept results in the steps before this one (<kbd>A</kbd> on a result).</span></div>`}`;
}

/* ---------- History: out of the way, per experiment ---------- */
function viewHistory() {
  cliCmd = "nerd task list";
  const expOfTask = (t) => (t.step === "nmr_kinetic_fit" ? NMRX : PROJECT);
  const ev = [...state.hist.filter((h) => h.exp === curExp).map((h) => ({ at: h.at, who: h.who, html: `${esc(h.what)}${h.href ? ` <a href="${h.href}">open</a>` : ""}` })),
    ...tasks.filter((t) => expOfTask(t) === curExp).map((t) => ({ at: t.created_at, who: t.owner, html: `${mark(t.state)} ${t.state === "running" ? "is running" : t.state === "failed" ? "failed:" : t.state === "queued" ? "queued" : "ran"} <b>${STEPNAME[t.step] || t.step}</b> on ${esc(t.scope)}${t.state === "failed" ? ` <span class="faint">${esc(t.message)}</span>` : ""}` })),
    ...results.filter((r) => r.saved_to_lab && (() => { const n = nodeOf(r); return n && expOf(n) === curExp && r.step !== "mut_count"; })()).slice(0, 6).map((r) => ({ at: r.created_at, who: r.owner, html: `✓ accepted <b>${STEPNAME[r.step]}</b> ${esc(nodeName(nodeOf(r)))} ${vlabel(r)}` }))]
    .sort((a, b) => b.at.localeCompare(a.at));
  const day = (s) => new Date(s).toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" });
  let last = "", rows = "";
  ev.forEach((e) => { const d = day(e.at); if (d !== last) { rows += `<div class="hday">${d}</div>`; last = d; } rows += `<div class="hrow">${person(e.who)}<span class="grow">${e.html}</span><span class="faint">${ago(e.at)}</span></div>`; });
  return `<h1>History</h1><div class="muted" style="margin-bottom:14px">Runs, drops, re-fits, accepts and saves in ${curExp}, newest first.</div><div class="hist">${rows || `<div class="empty">Nothing yet.</div>`}</div>`;
}


/* ---------- the tic-tac: one segment per step, three states ----------
 *   empty : imported, no analysis run yet
 *   yellow: analysis ran, not reviewed yet
 *   green : reviewed and accepted
 *   a group's segment fills in proportion when it's partly analyzed or partly reviewed (green, then gray, then empty)
 *   two marks that aren't progress: hatched = left out on purpose; dashed = doesn't apply. Running pulses. */
const SEG7 = { "": "imported, not analyzed yet", d: "analyzed, not reviewed yet", a: "reviewed and accepted", r: "running", x: "left out", n: "doesn't apply" };
function pill(segs, names = []) {
  const rows = segs.map(([c, t, nm], i) => `<div class="pt"><b>${esc(nm || names[i] || "")}</b><span>${t || SEG7[c] || ""}</span></div>`).join("");
  return `<span class="pill" ${tipAttr(rows)}>${segs.map(([c, , , st]) => `<i class="${c}"${st ? ` style="${st}"` : ""}></i>`).join("")}</span>`;
}
const qcNote = (r) => r.qc.status === "completed_with_warnings" ? ` · QC warning: ${r.qc.checks.filter((c) => c.level !== "ok").map((c) => c.name).join(", ")}` : "";
function cntSeg(n) {
  const seqs = seqOf(n), done = seqs.filter((x) => x.results.length).length, r = n.results[0];
  if (runningOn()["sample/" + n.key]) return ["r", "running"];
  if (state.sdrop.has(dkey(n))) return ["x", `left out: ${esc(state.sdrop.get(dkey(n)))}`];
  if (!done || !r) return ["", "imported, not counted yet"];
  const ok = countAccepted(n, "1");
  if (done < seqs.length) return partSeg(ok ? 1 : 0, ok ? 0 : 1, seqs.length - 1, `${done} of ${seqs.length} sequencing samples counted`);
  return ok ? ["a", r.qc.status === "completed" ? "passed QC, accepted" : "reviewed and kept despite a QC warning"] : ["d", "counted, not reviewed yet" + qcNote(r)];
}
function fitSeg(g) {
  if (!g) return ["n", "no fit"];
  const k = nkey(g); if (runningOn()[k]) return ["r", "running"];
  if (!g.results.length) return ["", failedOn[k] ? "not analyzed yet (the last run failed)" : "not analyzed yet"];
  if (g.level === "group" && stagedN(g)) return ["d", `${stagedN(g)} drops staged; re-fit, then review`];
  const r = g.results[0];
  return settled(g) ? ["a", `reviewed and accepted · ${vlabel(r)}`] : ["d", `${vlabel(r)} · not reviewed yet${qcNote(r)}`];
}
/* a partly filled segment: green (accepted), then yellow (ran), then empty */
function partSeg(acc, ran, none, txt) {
  const tot = acc + ran + none, a = (acc / tot) * 100, b = ((acc + ran) / tot) * 100;
  const st = `border-color:${acc && !ran && !none ? "var(--ok)" : acc + ran ? "var(--warn)" : "var(--ink-3)"};background:linear-gradient(to top, var(--ok) 0 ${a}%, var(--warn) ${a}% ${b}%, transparent ${b}%)`;
  return ["p", txt, undefined, st];
}
const seriesOf = (g) => (g && g.parent && g.parent.level === "series" && g.parent !== EP ? g.parent : null);
function rxSegs(n) {
  if (n.level === "reaction") return [[...fitSeg(n), "Reaction fit"], [...fitSeg(n.parent), "Series fit"]].map(fixName);
  const g = n.parent && n.parent.level === "group" ? n.parent : null;
  const gs = !g ? ["n", n === CTRL ? "a group of one can't be fitted" : "endpoint group: no fit engine yet"]
    : state.sdrop.has(dkey(n)) && !state.sdropDone.has(dkey(n)) ? ["x", "dropped; the group needs a re-fit"]
    : excludedIn(g).has(n.key) ? ["x", `left out of ${vlabel(g.results[0])}`] : fitSeg(g);
  const ser = seriesOf(g);
  return [[...cntSeg(n), "Mut. count"], [...gs, "Group fit"], [...(ser ? fitSeg(ser) : ["n", "not in a series"]), "Series fit"]].map(fixName);
}
const fixName = (seg) => (seg.length === 5 ? [seg[0], seg[1], seg[4], seg[3]] : seg);  // [cls, text, (name), (style), name] → [cls, text, name, style]
const SHORT = { a: "accepted", d: "not reviewed", "": "not analyzed", r: "running", x: "left out", n: "n/a", p: "partly done" };
function aggSeg(segs) {
  const cs = segs.map((x) => x[0]), tally = {}; cs.forEach((c) => (tally[c] = (tally[c] || 0) + 1));
  const txt = Object.entries(tally).sort((a, b) => b[1] - a[1]).map(([c, k]) => `${k} ${SHORT[c] ?? "partly"}`).join(" · ");
  if (tally.r) return ["r", txt];
  const acc = (tally.a || 0) + (tally.x || 0), ran = (tally.d || 0) + (tally.p || 0), none = tally[""] || 0;
  if (!acc && !ran && !none) return ["n", txt];
  if (acc && !ran && !none) return ["a", txt];
  if (ran && !acc && !none) return ["d", txt];
  if (none && !acc && !ran) return ["", txt];
  return partSeg(acc, ran, none, txt);
}
function grpSegs(g) {
  const ser = seriesOf(g);
  return [[...aggSeg(g.children.map((c) => cntSeg(c))), "Mut. count"], [...(g === EP ? ["n", "no fit engine for endpoint groups yet"] : fitSeg(g)), "Group fit"], [...(ser ? fitSeg(ser) : ["n", "not in a series"]), "Series fit"]].map(fixName);
}
function stepSeg(exp, k) {
  const nmr = !!EXPS[exp]?.nmr;
  if (k === "count") return aggSeg(rxInScope(null).map(cntSeg));
  if (k === "group") return aggSeg(sideGroups.filter((g) => g !== EP).map(fitSeg));
  if (k === "reaction") return aggSeg(nmrNodes.map(fitSeg));
  if (k === "series") return nmr ? aggSeg(NMRS.map(fitSeg)) : fitSeg(TS);
  const ready = readyToSave(exp).length, saved = results.some((r) => r.saved_to_lab && r.step !== "mut_count" && (() => { const n = nodeOf(r); return n && expOf(n) === exp; })());
  return ready ? ["d", `${ready} accepted, not saved yet`] : saved ? ["l", "everything accepted is in the lab"] : ["", "nothing saved yet"];
}


/* ---------- the mutation count review page: alignment first, then depth and profile ---------- */
/* one median depth everywhere: the QC check's value when it flagged one, else the profile's */
const depthOf = (r) => { const c = r.qc.checks.find((x) => x.name === "median_depth" && x.level !== "ok"); return c ? +c.value : med(r.payload.reactivity.depth); };
function alignOf(r) {  // prototype numbers; the real ones come from the run log (read merger + aligner)
  const h = hstr(r.id), rx = r.payload.reactivity, md = depthOf(r), low = r.qc.status !== "completed";
  const pairs = Math.round(md * (2.6 + (h % 70) / 100) + 40000);
  const mergedPct = low ? 81.4 : 91 + (h % 60) / 10, merged = Math.round(pairs * mergedPct / 100);
  const alignedPct = low ? 76.2 : 94 + (h % 50) / 10, aligned = Math.round(merged * alignedPct / 100);
  const multi = +(0.4 + (h % 9) / 10).toFixed(1), usedPct = 96.5 + (h % 30) / 10, used = Math.round(aligned * usedPct / 100);
  return { pairs, merged, mergedPct, aligned, alignedPct, multi, used, usedPct, insert: 112 + (h % 14), tooShort: +(2 + (h % 40) / 10).toFixed(1), md, mr: med(rx.modrate) };
}
const k_ = (x) => x >= 1e6 ? (x / 1e6).toFixed(2) + " M" : Math.round(x / 1000).toLocaleString() + " k";
function countMain(n, cur, q) {
  const A = alignOf(cur), un = n.parent?.children?.find((c) => !c.s.treated);
  const warnAt = { mergedPct: 85, alignedPct: 85, md: 5000 };
  const stat = (lbl, v, sub, bad) => `<div class="m7 ${bad ? "bad" : ""}"><span class="faint">${lbl}</span><b class="tabnum">${v}</b><span class="faint">${sub}</span></div>`;
  const strip = `<div class="mstrip">${stat("Read pairs", k_(A.pairs), "in the FASTQ pair")}${stat("Merged", A.mergedPct.toFixed(1) + " %", k_(A.merged) + " reads", A.mergedPct < warnAt.mergedPct)}${stat("Aligned", A.alignedPct.toFixed(1) + " %", k_(A.aligned) + " reads", A.alignedPct < warnAt.alignedPct)}${stat("Median depth", Math.round(A.md).toLocaleString(), "reads per site", A.md < warnAt.md)}${stat("Median mut. rate", (A.mr * 100).toFixed(2) + " %", "treated sample")}</div>`;
  const bar = (lbl, v, of, note, bad) => `<div class="fn"><span>${lbl}</span><div class="fb"><i style="width:${(v / of) * 100}%" class="${bad ? "bad" : ""}"></i></div><span class="tabnum"><b>${k_(v)}</b> <span class="faint">${note.replace(/ (of \w+)$/, "")}</span></span></div>`;
  const funnel = `<div class="funnel">${bar("Read pairs", A.pairs, A.pairs, "100 %")}${bar("Merged", A.merged, A.pairs, A.mergedPct.toFixed(1) + " %", A.mergedPct < warnAt.mergedPct)}${bar("Aligned", A.aligned, A.pairs, A.alignedPct.toFixed(1) + " % of merged", A.alignedPct < warnAt.alignedPct)}${bar("Counted", A.used, A.pairs, A.usedPct.toFixed(1) + " % of aligned")}</div>`;
  const kvs = (rows) => `<table class="t kv">${rows.map(([k, v]) => `<tr><td class="muted">${k}</td><td class="tabnum">${v}</td></tr>`).join("")}</table>`;
  const logs = `<div><h4>Read merging</h4>${kvs([["merged", A.mergedPct.toFixed(1) + " %"], ["mean merged length", A.insert + " nt"], ["too short to merge", A.tooShort + " %"], ["not merged", k_(A.pairs - A.merged) + " pairs"]])}</div>
    <div><h4>Alignment</h4>${kvs([["overall alignment rate", A.alignedPct.toFixed(1) + " %"], ["aligned once", (A.alignedPct - A.multi).toFixed(1) + " %"], ["aligned more than once", A.multi + " %"], ["not aligned", k_(A.merged - A.aligned) + " reads"]])}</div>`;
  const alignCard = plotFrame("align", "Alignment", `reads kept at each stage, from the run log · <a href="#" data-act="runlog">open the log</a>`, `<div class="al3">${funnel}${logs}</div>`);
  const depth = plotFrame("depth", "Read depth", "reads per nucleotide", `<div style="padding:20px 0">${spark(cur.payload.reactivity.depth, 520, 120, "var(--seq-4)")}</div>`);
  return strip + `<div style="margin-bottom:16px">${alignCard}</div><div style="margin-bottom:16px">${depth}</div>` + plotReactivity(cur, q, un && un !== n ? un.results[0] : null, null);
}
document.addEventListener("click", (e) => { if (e.target.closest("[data-act=runlog]")) e.preventDefault(), toast(`<span>›_</span><div>The full log of the counting run: read merger, aligner and counter output. Not drawn in the prototype.</div>`); });


/* ---------- group fit: the global k_deg (probe degradation), checked three ways ----------
 *   1 precision: k_deg ± SE, its 95 % CI, reduced chi-square of the global round
 *   2 coverage : how many sites went into the global round
 *   3 sanity   : the same probe's degradation measured by NMR at this temperature, and the other groups' k_deg */
const KELV = (c) => c + 273.15;
let _nmrRef = null;
function nmrRef() {  // ln k = a + b/T through the NMR degradation reactions (EKC.07.00.002)
  if (_nmrRef) return _nmrRef;
  const by = {}; nmrNodes.filter((n) => n.x.reaction_type === "deg" && n.results.length).forEach((n) => (by[n.x.temperature_c] = by[n.x.temperature_c] || []).push(n.results[0].payload.k_per_s));
  const pts = Object.entries(by).map(([T, ks]) => ({ T: +T, k: ks.reduce((a, b) => a + b, 0) / ks.length }));
  const xs = pts.map((p) => 1 / KELV(p.T)), ys = pts.map((p) => Math.log(p.k)), mx = xs.reduce((a, b) => a + b, 0) / xs.length, my = ys.reduce((a, b) => a + b, 0) / ys.length;
  const b = xs.reduce((a, x, i) => a + (x - mx) * (ys[i] - my), 0) / xs.reduce((a, x) => a + (x - mx) ** 2, 0), a = my - b * mx;
  return (_nmrRef = { pts, at: (T) => Math.exp(a + b / KELV(T)) });
}
const groupT = (g) => g.g?.fixed?.temperature_c ?? g.results[0]?.payload?.temperature_c;
function kdegOf(g, r) {  // prototype numbers, built around the NMR reference
  const T = groupT(g), h = hstr(r.id), ref = nmrRef().at(T);
  const f = r.id.endsWith("new102") ? 2.4 : 0.82 + (h % 36) / 100, k = ref * f;
  const se = k * (0.05 + (h % 9) / 100) * (r.id.endsWith("new102") ? 3.2 : 1), n = r.payload.sites.length, used = Math.min(n, 48 + (h % 26));
  const free = Array.from({ length: used }, (_, i) => Math.log10(k) + (hz(i, h % 101) + hz(i + 9, h % 37) + hz(i + 17, 3) - 1.5) * 0.5);
  return { T, k, se, lo: k - 1.96 * se, hi: k + 1.96 * se, n, used, chi: +(0.92 + (h % 45) / 100).toFixed(2), ref, ratio: k / ref, free };
}
const sci = (v) => { const e = Math.floor(Math.log10(v)); return `${(v / 10 ** e).toFixed(2)}×10<sup>${e}</sup>`; };
function kdegFlags(g, r) {
  const K = kdegOf(g, r), out = [];
  if ((K.hi - K.lo) / 2 / K.k > 0.3) out.push("wide CI"); if (K.used / K.n < 0.5) out.push("few sites");
  if (K.chi > 1.5) out.push("high χ²"); if (K.ratio < 0.5 || K.ratio > 2) out.push(`${K.ratio.toFixed(1)}× NMR`);
  return out;
}
document.addEventListener("click", (e) => { if (e.target.closest("[data-act=tokdeg]")) { e.preventDefault(); document.querySelector("#plot-kdeg")?.scrollIntoView({ behavior: "smooth", block: "start" }); } });
function kdegCard(g, r) {
  const K = kdegOf(g, r), rel = (K.hi - K.lo) / 2 / K.k, cov = K.used / K.n;
  const flags = { ci: rel > 0.3, cov: cov < 0.5, ref: K.ratio < 0.5 || K.ratio > 2, chi: K.chi > 1.5 };
  const half = Math.LN2 / K.k / 60;
  const stat = (lbl, v, sub, bad, tip) => `<div class="m7 ${bad ? "bad" : ""}" ${tip ? tipAttr(tip) : ""}><span class="faint">${lbl}</span><b class="tabnum">${v}</b><span class="faint">${sub}</span></div>`;
  const strip = `<div class="mstrip">${stat("k<sub>deg</sub>", sci(K.k) + ` <span style="font-size:12px;font-weight:400">s⁻¹</span>`, `± ${sci(K.se)} · t½ ${half < 120 ? half.toFixed(0) + " min" : (half / 60).toFixed(1) + " h"}`)}
    ${stat("95 % CI", `± ${(rel * 100).toFixed(0)} %`, `${sci(Math.max(K.lo, 0))} – ${sci(K.hi)}`, flags.ci, "Warn above ± 30 %")}
    ${stat("Sites in the global fit", `${K.used} / ${K.n}`, `${(cov * 100).toFixed(0)} % of sites`, flags.cov, "Sites that passed the free round's filter. Warn below 50 %.")}
    ${stat("Reduced χ²", K.chi.toFixed(2), "global round", flags.chi, "Warn above 1.5")}
    ${stat("vs NMR", `${K.ratio.toFixed(2)}×`, `NMR at ${K.T} °C: ${sci(K.ref)}`, flags.ref, "The same probe's degradation measured by NMR (EKC.07.00.002), interpolated to this temperature. Warn outside 0.5–2×.")}</div>`;
  // plot 1: k_deg vs temperature, every time group, with the NMR line
  const W = 470, H = 210, L = 54, top = 10, bot = H - 36, xs = scale(5, 85, L, W - 12);
  const groupsK = sideGroups.filter((x) => x !== EP && x.results.length).map((x) => ({ g: x, ...kdegOf(x, x.results[0]) }));
  const allK = groupsK.map((p) => p.k).concat(nmrRef().pts.map((p) => p.k)), y0 = Math.floor(Math.log10(Math.min(...allK))) , y1 = Math.ceil(Math.log10(Math.max(...allK)));
  const ys = scale(y0, y1, bot, top), ticks = Array.from({ length: y1 - y0 + 1 }, (_, i) => y0 + i);
  let line = ""; for (let T = 5; T <= 85; T += 2) line += (line ? "L" : "M") + xs(T).toFixed(1) + "," + ys(Math.log10(nmrRef().at(T))).toFixed(1);
  const svg1 = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${yAxis(ys, ticks, L - 4, W - 12, (v) => `10<tspan dy="-5" font-size="8">${v}</tspan>`, "k_deg (s⁻¹)")}
    ${[10, 20, 30, 40, 50, 60, 70, 80].map((T) => `<text x="${xs(T)}" y="${bot + 16}" text-anchor="middle" class="tabnum">${T}</text>`).join("")}<text x="${(L + W) / 2}" y="${bot + 31}" text-anchor="middle">temperature (°C)</text>
    <path d="${line}" fill="none" stroke="var(--ink-3)" stroke-width="1.5" stroke-dasharray="4 3"/>
    ${nmrRef().pts.map((p) => `<g ${tipAttr(`<b>NMR</b> · ${p.T} °C<br>k ${sci(p.k)} s⁻¹`)}><rect x="${xs(p.T) - 4}" y="${ys(Math.log10(p.k)) - 4}" width="8" height="8" fill="var(--surface)" stroke="var(--ink-2)" stroke-width="1.5"/></g>`).join("")}
    ${groupsK.map((p) => { const me = p.g === g; const kk = me ? K.k : p.k; return `<g ${tipAttr(`<b>${esc(p.g.name)}</b> · ${p.T} °C<br>k<sub>deg</sub> ${sci(kk)} s⁻¹ · ${(kk / p.ref).toFixed(2)}× NMR`)}><circle cx="${xs(p.T)}" cy="${ys(Math.log10(kk))}" r="${me ? 6.5 : 4.5}" fill="${me ? "var(--accent)" : "var(--s1)"}" stroke="var(--surface)" stroke-width="2"/></g>`; }).join("")}</svg>`;
  // plot 2: the free round's per-site k_deg, with the global value
  const bins = 14, lo = Math.log10(K.k) - 1.2, hi = Math.log10(K.k) + 1.2, cnt = Array(bins).fill(0);
  K.free.forEach((v) => { const i = Math.floor(((v - lo) / (hi - lo)) * bins); if (i >= 0 && i < bins) cnt[i]++; });
  const W2 = 300, H2 = 210, L2 = 30, bot2 = H2 - 36, xs2 = scale(lo, hi, L2, W2 - 10), ys2 = scale(0, Math.max(...cnt) * 1.15, bot2, 10), bw = (W2 - 10 - L2) / bins;
  const svg2 = `<svg viewBox="0 0 ${W2} ${H2}" width="100%" height="${H2}"><line class="ax" x1="${L2}" x2="${W2 - 10}" y1="${bot2}" y2="${bot2}"/>
    ${cnt.map((c, i) => `<rect x="${L2 + i * bw + 1}" y="${ys2(c)}" width="${bw - 2}" height="${bot2 - ys2(c)}" rx="2" fill="var(--seq-4)" opacity=".75" ${tipAttr(`${c} sites`)}/>`).join("")}
    <line x1="${xs2(Math.log10(K.k))}" x2="${xs2(Math.log10(K.k))}" y1="6" y2="${bot2}" stroke="var(--accent)" stroke-width="2"/><text x="${xs2(Math.log10(K.k)) + 4}" y="16" font-size="10">global</text>
    ${[-1, 0, 1].map((d) => `<text x="${xs2(Math.log10(K.k) + d)}" y="${bot2 + 16}" text-anchor="middle" class="tabnum">${d === 0 ? "global" : (d > 0 ? "×10" : "÷10")}</text>`).join("")}<text x="${(L2 + W2) / 2}" y="${bot2 + 31}" text-anchor="middle">free-round k_deg per site</text></svg>`;
  const nbad = Object.values(flags).filter(Boolean).length;
  return plotFrame("kdeg", "Global fit · k<sub>deg</sub>", `probe degradation, shared by every site · ${nbad ? `<b style="color:var(--accent)">${nbad} check${nbad > 1 ? "s" : ""} to look at</b>` : "all checks pass"}`,
    strip + `<div class="kd2"><div><h4>k<sub>deg</sub> across groups <span class="faint" style="font-weight:400">· this group <span style="color:var(--accent)">●</span> · other groups <span style="color:var(--s1)">●</span> · NMR □ and its fit - -</span></h4>${svg1}</div><div><h4>Is one k<sub>deg</sub> enough? <span class="faint" style="font-weight:400">· per-site values from the free round</span></h4>${svg2}</div></div>`) + `<div style="height:16px"></div>`;
}


/* ======================================================================
 * v7.7: Create samples, five steps, built from the original nerd web UI (nerd/webui/static):
 *   1 Source            : Local | Quest (checked when chosen) · FASTQ folder · list and pair R1/R2 · or paste a listing / names / a CSV
 *   2 Extract from names: token palette · pattern · apply · overwrite hand edits · a second pattern for names that don't match
 *   3 Fill details      : set a column on all or selected rows · unresolved values and new entries
 *   4 Reaction groups   : find time courses · label pattern · time ladders (saved, or pasted for many groups)
 *   5 Create            : checks, then import into the experiment (or write config files / CSV)
 *   One sheet under every step; each cell is coloured by where its value came from.
 * ====================================================================== */
state.cr = { src: "local", quest: null, dir: { local: "~/LucksLab Dropbox/EKC/seq/240405_M05164_0164", quest: "/projects/b1044/Sequencing/240405_M05164_0164" }, listed: false, applied: false, extra: [], force: false, fills: {}, sel: new Set(), mapped: false, found: false, ladders: {}, created: false, col: "probe" };
const CR = state.cr;
const CSTEP7 = [["source", "Source"], ["names", "Extract from names"], ["details", "Fill details"], ["groups", "Reaction groups"], ["create", "Create"]];
const PAT1 = "{id}-{construct_family}-{construct_name}-{temp}c-{replicate}-{tp_num}-{treated}", PAT2 = "{id}-{construct_family}-{construct_name}-{temp}c-endpt-{treated}";
const TOKENS7 = [["id", "Leading sample or tube number. Read for context, not written to the sheet."], ["doneby", "Experimenter initials → done_by"], ["construct", "Construct name, looked up in the experiment"], ["construct_family", "Construct family, for names that split family and variant"], ["construct_name", "Construct variant, for names that split family and variant"], ["temp", "Reaction temperature; a trailing c is dropped (25c → 25)"], ["replicate", "Replicate label (a, b, 1, 2…)"], ["tp_num", "Time-point index within a group (1, 2, 3…). Not seconds: the seconds come from the group's time ladder."], ["reaction_time", "Reaction time in seconds"], ["time_min", "Reaction time in minutes, converted to seconds"], ["time_hr", "Reaction time in hours, converted to seconds"], ["treated", "p / plus / t = treated (1) · m / minus / u = untreated (0)"], ["buffer", "Buffer name, looked up in the experiment"], ["probe", "Probe reagent (dms, …)"], ["probe_conc", "Probe concentration"], ["rt", "RT protocol"]];
const TOKCOL = { id: "#8f8f8f", construct_family: "#00b894", construct_name: "#00b894", temp: "#f47230", replicate: "#257de0", tp_num: "#9b59b6", treated: "#c0392b" };
const FILLS7 = [["probe", "dms"], ["probe_concentration", "15.9 mM"], ["buffer", "Schwalbe BisTris"], ["RT", "MRT"], ["done_by", "ekc"], ["sequencing_run", "240405_M05164_0164"]];
function crParse(name) {
  let m = name.match(/^(\d+)-([^-]+)-([^-]+)-(\d+)c-([^-]+)-(\d+)-([pm])$/);
  if (m) return { pat: 1, id: m[1], construct: m[2] + "_" + m[3], temp: m[4], replicate: m[5], tp: m[6], treated: m[7] === "p" ? 1 : 0, parts: m };
  for (const i of CR.extra) { const r = extraParse(i, name); if (r) return r; }
  return null;
}
/* More patterns for names the first one doesn't read. Each is suggested from the first name still unread. */
const EXTRA7 = [
  { pat: PAT2, note: "endpoint names", re: /^(\d+)-([^-]+)-([^-]+)-(\d+)c-endpt-([pm])$/, f: (m) => ({ construct: m[2] + "_" + m[3], temp: m[4], replicate: "–", tp: "–", treated: m[5] }) },
  { pat: "{id}_{construct_family}_{construct_name}_{temp}c_{replicate}_{tp_num}_{treated}", note: "underscore names", re: /^(\d+)_([^_]+)_([^_]+)_(\d+)c_([^_]+)_(\d+)_([pm])$/, f: (m) => ({ construct: m[2] + "_" + m[3], temp: m[4], replicate: m[5], tp: m[6], treated: m[7] }) },
  { pat: "{id}_{construct_family}_{construct_name}{temp}c_{replicate}_{tp_num}_{treated}", note: "no gap before the temperature", re: /^(\d+)_([^_]+)_([A-Za-z]+)(\d+)c_([^_]+)_(\d+)_([pm])$/, f: (m) => ({ construct: m[2] + "_" + m[3], temp: m[4], replicate: m[5], tp: m[6], treated: m[7] }) },
];
function extraParse(i, name) { const m = name.match(EXTRA7[i].re); if (!m) return null; const v = EXTRA7[i].f(m); return { pat: i + 2, id: m[1], ...v, treated: v.treated === "p" ? 1 : 0, parts: m }; }
const crGroups = () => [...timeGroups, epGroup];
const ladderOf = (g) => [...new Set(g.sample_ids.map((i) => samples[i]).filter((s) => s.treated).map((s) => s.reaction_time_s))].sort((a, b) => a - b);
const LADDERS = [["DMS long (10–20 °C)", ladderOf(timeGroups[0])], ["DMS mid (25–45 °C)", ladderOf(timeGroups.find((g) => g.fixed.temperature_c >= 25) || timeGroups[0])], ["DMS short (52–80 °C)", ladderOf(timeGroups[timeGroups.length - 1])]];
const ladderFor = (g) => (g.fixed.temperature_c < 25 ? 0 : g.fixed.temperature_c < 50 ? 1 : 2);
function crRows() {
  return F.inputs.samples.map((s) => {
    const p = CR.applied ? crParse(s.name) : null, g = groups.find((x) => x.sample_ids.includes(s.id)), lad = g && CR.ladders[g.label] != null;
    const con = p ? (p.construct === "fourU_WT" ? [construct.disp_name, "pt"] : CR.mapped ? [construct.disp_name, "h"] : [p.construct, "bad"]) : ["", ""];
    const fill = (k) => (CR.fills[k] ? [CR.fills[k], "b"] : ["", ""]);
    return { s, g, cells: {
      sample: [s.name, "f"], construct: con, temperature: p ? [p.temp, "pt"] : ["", ""], replicate: p ? [p.replicate, "pt"] : ["", ""], tp: p ? [p.tp, "pt"] : ["", ""],
      treated: p ? [String(p.treated), "pt"] : ["", ""], reaction_time: !CR.found ? ["", ""] : s.treated && g?.varies === "time" ? (lad ? [fmtTime(s.reaction_time_s), "g"] : ["", ""]) : g?.varies !== "time" ? ["10 min", "g"] : ["0 s", "g"],
      probe: fill("probe"), probe_concentration: fill("probe_concentration"), buffer: fill("buffer"), RT: fill("RT"), done_by: fill("done_by"), sequencing_run: fill("sequencing_run"), r1: [s.r1, "f"], r2: [s.r2, "f"] } };
  });
}
const SHEETCOLS = [["sample", "sample_name"], ["construct", "construct"], ["temperature", "temperature"], ["replicate", "replicate"], ["tp", "time point"], ["treated", "treated"], ["reaction_time", "reaction_time"], ["probe", "probe"], ["probe_concentration", "probe_conc"], ["buffer", "buffer"], ["RT", "RT"], ["done_by", "done_by"], ["sequencing_run", "sequencing_run"], ["r1", "r1_file"], ["r2", "r2_file"]];
const STEPCOLS = { source: ["sample", "r1", "r2"], names: ["construct", "temperature", "replicate", "tp", "treated"], details: ["probe", "probe_concentration", "buffer", "RT", "done_by", "sequencing_run", "construct"], groups: ["reaction_time"] };
function crIssues() {
  const rows = crRows(), out = [];
  const unread = F.inputs.samples.filter((s) => !crParse(s.name)).length;
  if (!CR.listed) out.push(["source", "No FASTQ folder listed yet"]);
  if (!CR.applied) out.push(["names", "Names not read yet"]); else if (unread) out.push(["names", `${unread} names don't match the pattern`]);
  if (CR.applied && rows.some((r) => r.cells.construct[1] === "bad")) out.push(["details", `Construct "EKC_WT" isn't in the experiment`]);
  const empty = FILLS7.filter(([k]) => !CR.fills[k]).length; if (empty) out.push(["details", `${empty} column${empty > 1 ? "s" : ""} still empty`]);
  const nolad = timeGroups.filter((g) => CR.ladders[g.label] == null).length; if (!CR.found) out.push(["groups", "Reaction groups not found yet"]); else if (nolad) out.push(["groups", `${nolad} groups need reaction times`]);
  return out;
}
function crSheet(step) {
  const rows = CR.listed ? crRows() : [], hi = new Set(STEPCOLS[step] || []);
  return `<div class="row between" style="margin:18px 0 6px"><b>Sample sheet <span class="faint" style="font-weight:400">· ${rows.length} rows</span></b>
      <div class="legend7"><span><i class="f"></i>from FASTQ</span><span><i class="pt"></i>from the name</span><span><i class="b"></i>filled in bulk</span><span><i class="g"></i>from the group</span><span><i class="h"></i>typed by hand</span><span><i class="bad"></i>needs a fix</span></div></div>
    <div class="tablewrap sheet7"><table class="t"><thead><tr><th class="ck"><input type="checkbox" data-act="crselall" ${rows.length && CR.sel.size === rows.length ? "checked" : ""}></th>${SHEETCOLS.map(([k, l]) => `<th class="${hi.has(k) ? "hi" : ""}">${l}</th>`).join("")}</tr></thead><tbody>
    ${rows.map((r, i) => `<tr class="${CR.sel.has(i) ? "sel" : ""}"><td class="ck"><input type="checkbox" data-act="crsel" data-i="${i}" ${CR.sel.has(i) ? "checked" : ""}></td>${SHEETCOLS.map(([k]) => { const [v, c] = r.cells[k]; return `<td class="c7 ${c} ${hi.has(k) ? "hi" : ""} ${k === "sample" || k === "r1" || k === "r2" ? "mono" : ""}">${v ? esc(v) : `<span class="faint">–</span>`}</td>`; }).join("")}</tr>`).join("")}
    </tbody></table></div>${rows.length ? "" : `<div class="empty7">No rows yet. <a href="#/p/${curExp}/import?step=source">List the FASTQ folder</a> in step 1 to fill the sheet: one row per R1/R2 pair.</div>`}`;
}
function viewCreate(q) {
  const step = CSTEP7.some((s) => s[0] === q.step) ? q.step : "source", ro = !isOwner(), iss = crIssues();
  cliCmd = step === "source" ? `nerd samples infer ${CR.dir[CR.src]} -o samples.csv` : step === "names" ? `nerd samples tokens` : step === "create" ? "nerd run create samples.csv --dry-run" : "nerd samples check samples.csv";
  const done = { source: CR.listed, names: CR.applied && !iss.some((x) => x[0] === "names"), details: CR.applied && !iss.some((x) => x[0] === "details"), groups: CR.found && !iss.some((x) => x[0] === "groups"), create: CR.created };
  const bar = `<nav class="steps7 cr7">${CSTEP7.map(([k, l], i) => `<a href="#/p/${curExp}/import?step=${k}" class="st7 ${step === k ? "on" : ""}"><span class="n7 ${done[k] ? "ok" : ""}">${done[k] ? "✓" : i + 1}</span>${l}</a>`).join(`<span class="chev">›</span>`)}</nav>`;
  let body = "";
  if (step === "source") {
    const qs = CR.quest, ok = CR.src === "local" || qs === "ok";
    body = `<h2>Where are the reads?</h2><p class="muted">Point nerd at the FASTQ folder. It lists the files and pairs R1 with R2, which fills sample_name, fq_dir, r1_file and r2_file.</p>
      <div class="srcseg"><button class="${CR.src === "local" ? "on" : ""}" data-act="crsrc" data-v="local">Local <span class="faint">this computer</span></button>
        <button class="${CR.src === "quest" ? "on" : ""}" data-act="crsrc" data-v="quest"><i class="qdot ${qs === "ok" ? "ok" : qs === "checking" ? "chk" : ""}"></i>Quest <span class="faint">${qs === "ok" ? "connected" : qs === "checking" ? "checking…" : "HPC over SSH"}</span></button>
        <button disabled title="Coming soon">SRA <span class="faint">coming soon</span></button></div>
      ${CR.src === "quest" ? `<div class="qline ${qs === "ok" ? "ok" : ""}">${qs === "ok" ? `${mark("completed")} Connected to <span class="mono">quest-login</span> as ${people[state.me].netid} · ${"/projects/b1044"} is readable <a href="#" data-act="crrecheck">check again</a>` : `<span class="mk run"></span> Checking the connection to Quest…`}</div>` : ""}
      <label class="srow" style="margin-top:14px"><span class="k">FASTQ folder <span class="faint mono">fq_dir</span></span><span class="row" style="gap:6px"><input class="input mono grow" value="${esc(CR.dir[CR.src])}" ${ro ? "disabled" : ""}>${CR.src === "local" ? `<button class="btn">Choose…</button>` : ""}<button class="btn primary" data-act="crlist" ${ok && !ro ? "" : "disabled"}>List folder and pair reads</button></span></label>
      ${CR.listed ? `<div class="notice" style="margin-top:12px">${mark("completed")} 168 files · <b>84 pairs</b>, R1 and R2 paired automatically · 0 files without a mate${CR.src === "quest" ? " · listed on Quest" : ""}</div>` : ""}
      <details class="fold7"><summary>Can't list the folder? Paste its listing</summary><p class="faint">The output of <span class="mono">ls</span>, local or on Quest.</p><textarea class="input mono" rows="3" placeholder="001_fourU_WT_18c_a_1_p_S97_R1.fastq.gz&#10;001_fourU_WT_18c_a_1_p_S97_R2.fastq.gz"></textarea><button class="btn sm" style="margin-top:6px" data-act="crlist">Pair reads and build rows</button></details>
      <details class="fold7"><summary>No FASTQ files yet? Paste sample names</summary><textarea class="input mono" rows="3" placeholder="one sample name per line"></textarea><button class="btn sm" style="margin-top:6px" data-act="crlist">Build rows from names</button></details>
      <div class="faint" style="margin-top:10px">Or start from <a href="#">a sample sheet (CSV)</a>.</div>`;
  } else if (step === "names") {
    const parsed = F.inputs.samples.map((s) => [s.name, crParse(s.name)]), ok = parsed.filter((p) => p[1]).length, ex = F.inputs.samples[3].name, exP = crParse(ex) || (CR.applied ? null : { parts: ex.match(/^(\d+)-([^-]+)-([^-]+)-(\d+)c-([^-]+)-(\d+)-([pm])$/) });
    const tk = ["id", "construct_family", "construct_name", "temp", "replicate", "tp_num", "treated"];
    const colored = exP?.parts ? (() => { const m = exP.parts; return [`<b style="color:${TOKCOL.id}">${m[1]}</b>`, `<b style="color:${TOKCOL.construct_family}">${m[2]}</b>`, `<b style="color:${TOKCOL.construct_name}">${m[3]}</b>`, `<b style="color:${TOKCOL.temp}">${m[4]}</b>c`, `<b style="color:${TOKCOL.replicate}">${m[5]}</b>`, `<b style="color:${TOKCOL.tp_num}">${m[6]}</b>`, `<b style="color:${TOKCOL.treated}">${m[7]}</b>`].join("-"); })() : esc(ex);
    const patHtml = (p) => esc(p).replace(/\{(\w+)\}/g, (_, t) => `<span class="tok" style="--tc:${TOKCOL[t] || "var(--ink-2)"}">{${t}}</span>`);
    const bad = parsed.filter((p) => !p[1]);
    body = `<h2>Read the details out of the names</h2><p class="muted">Click tokens to build a pattern, typing your own delimiters between them. A token takes everything up to the next delimiter.</p>
      <div class="tokpal">${TOKENS7.map(([t, d]) => `<button class="tokb" ${tipAttr(`<b>{${t}}</b><br>${esc(d)}`)} data-act="crtok" style="--tc:${TOKCOL[t] || "var(--ink-3)"}">${t}</button>`).join("")}<button class="tokb add" data-act="crnewtok">＋ Token</button></div>
      <div class="patrow"><div class="patin mono">${patHtml(PAT1)}</div><button class="btn primary" data-act="crapply" ${ro ? "disabled" : ""}>Apply to table</button></div>
      ${CR.extra.map((i) => { const n = F.inputs.samples.filter((s) => extraParse(i, s.name)).length; return `<div class="patrow"><div class="patin mono">${patHtml(EXTRA7[i].pat)}</div><span class="faint" style="font-size:12px;width:150px">${EXTRA7[i].note} · ${n}<a href="#" data-act="crunpat" data-i="${i}" title="Remove this pattern" style="margin-left:8px">✕</a></span></div>`; }).join("")}
      <label class="checkline"><input type="checkbox" ${CR.force ? "checked" : ""} data-act="crforce"> overwrite cells I edited by hand</label>
      <div class="exname">e.g. <span class="mono">${colored}</span></div>
      ${CR.applied ? `<div class="row" style="margin-top:10px;gap:10px">${ok === parsed.length ? mark("completed") : mark("completed_with_warnings")}<b>${ok} of ${parsed.length} names read</b>
        ${bad.length ? `<span class="muted">${bad.length} don't match, e.g. <span class="mono">${esc(bad[0][0])}</span></span>${EXTRA7.some((x, i) => !CR.extra.includes(i) && x.re.test(bad[0][0])) ? `<button class="btn sm" data-act="crpat2">Add a pattern for names like this</button>` : ""}<a href="#" data-act="crhand">fill them by hand</a>` : ""}</div>` : ""}`;
  } else if (step === "details") {
    const unresolved = crRows().some((r) => r.cells.construct[1] === "bad"), cur = FILLS7.find((f) => f[0] === CR.col) || FILLS7[0];
    body = `<h2>Fill the other details</h2><p class="muted">Most of these are the same for a whole run: probe, concentration, buffer, RT, who did it, the sequencing run. Set a column on every row at once, or on the rows you select.</p>
      <div class="fillbar"><select class="input" data-act="crcol">${FILLS7.map(([k]) => `<option ${k === CR.col ? "selected" : ""}>${k}</option>`).join("")}</select><input class="input" value="${esc(CR.fills[cur[0]] || cur[1])}" style="width:220px"><button class="btn primary" data-act="crfill" data-sel="">Set on all rows</button><button class="btn" data-act="crfill" data-sel="1" ${CR.sel.size ? "" : "disabled"}>Set on ${CR.sel.size || "selected"} rows</button></div>
      <div class="row wrap" style="gap:6px;margin-top:8px"><span class="faint">Still empty:</span>${FILLS7.filter(([k]) => !CR.fills[k]).map(([k, v]) => `<button class="fchip" data-act="crfill1" data-k="${k}" data-v="${esc(v)}">${k} = <b>${esc(v)}</b></button>`).join("") || `<span class="faint">nothing ✓</span>`}${FILLS7.some(([k]) => !CR.fills[k]) ? `<button class="btn ghost sm" data-act="crfillall">Fill all suggested</button>` : ""}</div>
      ${unresolved ? `<div class="notice warn" style="margin-top:14px"><b>Construct "EKC_WT" isn't in this experiment</b> (6 endpoint samples). <button class="btn sm" data-act="crmap">Use ${esc(construct.disp_name)}</button> <button class="btn sm" data-act="crnewent" data-k="construct">＋ New construct…</button></div>` : ""}
      <div class="newents"><span class="faint">New entries:</span> <button class="btn ghost sm" data-act="crnewent" data-k="construct">＋ Construct</button><button class="btn ghost sm" data-act="crnewent" data-k="buffer">＋ Buffer</button><button class="btn ghost sm" data-act="crnewent" data-k="sequencing run">＋ Sequencing run</button></div>`;
  } else if (step === "groups") {
    const rows = crGroups().map((g) => { const tps = g.sample_ids.map((i) => samples[i]).filter((s) => s.treated).length, lad = CR.ladders[g.label], ep = g.varies !== "time";
      return `<tr><td class="mono"><b>${g.label}</b></td><td class="muted">${ep ? "endpoint · varies temperature · 10 min" : `${g.fixed.temperature_c} °C · ${esc(construct.disp_name)} · ${esc(buffers[g.fixed.buffer]?.disp_name || "")} · rep a`}</td><td class="tabnum">${g.sample_ids.length}</td><td class="tabnum">${ep ? "–" : tps}</td>
        <td>${ep ? `<span class="faint">fixed: 10 min</span>` : lad != null ? `<span class="ladder">${LADDERS[lad][1].map(fmtTime).join(" · ")}</span> <a href="#" data-act="crlad" data-g="${g.label}" data-v="">change</a>` : `<select class="input sm" data-act="crladsel" data-g="${g.label}"><option value="">choose a ladder…</option>${LADDERS.map(([n], i) => `<option value="${i}">${n}</option>`).join("")}</select> <span class="faint" style="font-size:11px">needs ${tps} times</span>`}</td></tr>`; }).join("");
    body = `<h2>Group the reactions</h2><p class="muted">A group is one set of conditions (construct, buffer, temperature, replicate) measured over time. Time points in the names are indexes, so each group needs its reaction times: pick a saved time ladder.</p>
      <div class="row" style="gap:8px;margin-bottom:12px"><button class="btn ${CR.found ? "" : "primary"}" data-act="crfind" ${CR.applied ? "" : "disabled"}>${CR.found ? "Find again" : "Find time courses"}</button><span class="faint">label pattern</span><input class="input mono sm" value="{temperature}_{n}" style="width:150px"><button class="btn ghost sm">Re-label all</button>${CR.applied ? "" : `<span class="faint">Read the names first.</span>`}</div>
      ${CR.found ? `<div class="grp7"><div class="tablewrap"><table class="t"><thead><tr><th>Label</th><th>Conditions</th><th>Samples</th><th>Time points</th><th>Reaction times</th></tr></thead><tbody>${rows}</tbody></table></div>
        <aside class="ladders"><h4>Saved time ladders</h4>${LADDERS.map(([n, t], i) => `<div class="lad"><b>${n}</b><span class="faint">${t.map(fmtTime).join(" · ")}</span></div>`).join("")}
          <button class="btn sm primary" data-act="crladall" style="margin-top:6px">Use by temperature for all ${timeGroups.length}</button>
          <details class="fold7"><summary>New ladder</summary><input class="input sm" placeholder="name, e.g. 45C standard"><textarea class="input sm mono" rows="2" placeholder="30, 60, 120, 300 · or 3min, 6min"></textarea><button class="btn sm">Save ladder</button></details>
          <details class="fold7"><summary>Paste times for many groups</summary><p class="faint">One line per group, in table order. Bare numbers are seconds.</p><textarea class="input sm mono" rows="3"></textarea><button class="btn sm">Apply to listed groups</button></details></aside></div>` : ""}`;
  } else {
    const blocking = iss;
    body = CR.created ? `<div class="empty" style="text-align:left;padding:24px 0"><div style="font-size:24px;font-weight:600">${mark("completed")} 84 samples created in ${crGroups().length} reaction groups</div><div class="muted" style="margin:6px 0 16px">They're in the sidebar, not counted yet.</div><a class="btn primary" href="#/p/${curExp}/count?f=notrun">Count them →</a></div>`
      : `<h2>Check and create</h2>
      <div class="checks7">${[["source", `84 FASTQ pairs found${CR.src === "quest" ? " on Quest" : ""}`], ["names", "Every name read"], ["details", "Every column filled, every value known"], ["groups", `${crGroups().length} reaction groups, every time point has a time`]].map(([k, t]) => { const bad = blocking.filter((b) => b[0] === k); return `<a href="#/p/${curExp}/import?step=${k}" class="${bad.length ? "bad" : "ok"}">${bad.length ? mark("completed_with_warnings") : mark("completed")}<span>${bad.length ? bad.map((b) => esc(b[1])).join(" · ") : t}</span>${bad.length ? `<b>Fix ›</b>` : ""}</a>`; }).join("")}</div>
      <div style="font-size:24px;font-weight:600;margin-top:18px">84 samples in ${crGroups().length} reaction groups</div>
      <div class="muted">into ${curExp} · one construct, one buffer, DMS · one sequencing run</div>
      <div class="row" style="margin-top:16px;gap:10px"><button class="btn primary" data-act="crcreate" ${blocking.length || ro ? "disabled" : ""}>Import into ${curExp}</button><button class="btn" ${blocking.length ? "disabled" : ""}>Write config files</button><label class="checkline" style="margin:0"><input type="checkbox"> write every table as CSV instead</label></div>
      <div class="faint" style="margin-top:6px">${ro ? `Only ${people[F.inputs.owner].netid} can create samples in this experiment.` : blocking.length ? "Fix the items above first." : "All or nothing. The same import runs from a terminal with nerd run create."}</div>`;
  }
  const i = CSTEP7.findIndex((s) => s[0] === step);
  const nav = `<div class="row between" style="margin-top:18px">${i > 0 ? `<a class="btn ghost" href="#/p/${curExp}/import?step=${CSTEP7[i - 1][0]}">← ${CSTEP7[i - 1][1]}</a>` : "<span></span>"}${i < CSTEP7.length - 1 ? `<a class="btn" href="#/p/${curExp}/import?step=${CSTEP7[i + 1][0]}">${CSTEP7[i + 1][1]} →</a>` : ""}</div>`;
  return `<h1>New samples <span class="faint" style="font-size:13px;font-weight:400">in ${curExp} · draft saved</span></h1><div style="margin:12px 0 18px">${bar}</div>
    ${ro ? `<div class="notice lock" style="margin-bottom:14px">Only ${people[F.inputs.owner].netid} can create samples in this experiment.</div>` : ""}
    <div class="crbody">${body}${nav}</div>${crSheet(step)}`;
}
document.addEventListener("click", (e) => {
  const a = e.target.closest("[data-act]"); if (!a || !a.dataset.act.startsWith("cr")) return;
  const act = a.dataset.act;
  if (["crlad", "crrecheck", "crhand", "crtok", "crnewtok", "crnewent"].includes(act)) e.preventDefault();
  if (act === "crsrc") { CR.src = a.dataset.v; CR.listed = false; if (CR.src === "quest" && CR.quest !== "ok") { CR.quest = "checking"; setTimeout(() => { CR.quest = "ok"; render(); }, 1100); } render(); }
  else if (act === "crrecheck") { CR.quest = "checking"; render(); setTimeout(() => { CR.quest = "ok"; render(); }, 900); }
  else if (act === "crlist") { CR.listed = true; render(); }
  else if (act === "crapply") { CR.applied = true; render(); }
  else if (act === "crpat2") { const b = F.inputs.samples.find((s) => !crParse(s.name)), i = b && EXTRA7.findIndex((x, j) => !CR.extra.includes(j) && x.re.test(b.name)); if (i >= 0) CR.extra.push(i); render(); }
  else if (act === "crunpat") { e.preventDefault(); CR.extra = CR.extra.filter((i) => i !== +a.dataset.i); render(); }
  else if (act === "crforce") { CR.force = !CR.force; }
  else if (act === "crtok") toast(`<span>{}</span><div>Adds <span class="mono">${esc(a.textContent)}</span> at the cursor in the pattern.</div>`);
  else if (act === "crnewtok") toast(`<span>＋</span><div>A new token: a name, the column it fills, and its type (text, whole number, number). Saved with the experiment.</div>`);
  else if (act === "crhand") toast(`<span>✎</span><div>Fill the cells in the sheet below; hand-typed cells are protected from later fills.</div>`);
  else if (act === "crselall") { const n = F.inputs.samples.length; if (CR.sel.size === n) CR.sel.clear(); else for (let i = 0; i < n; i++) CR.sel.add(i); render(); }
  else if (act === "crsel") { const i = +a.dataset.i; CR.sel.has(i) ? CR.sel.delete(i) : CR.sel.add(i); render(); }
  else if (act === "crfill") { const inp = a.parentElement.querySelector("input"); CR.fills[CR.col] = inp.value; render(); }
  else if (act === "crfill1") { CR.fills[a.dataset.k] = a.dataset.v; render(); }
  else if (act === "crfillall") { FILLS7.forEach(([k, v]) => (CR.fills[k] = CR.fills[k] || v)); render(); }
  else if (act === "crmap") { CR.mapped = true; render(); }
  else if (act === "crnewent") toast(`<span>＋</span><div>New ${esc(a.dataset.k)}: a short form. A construct takes its sequence, and nerd labels the primer sites from the case (lowercase primers, UPPERCASE target).</div>`);
  else if (act === "crfind") { CR.found = true; render(); }
  else if (act === "crlad") { delete CR.ladders[a.dataset.g]; render(); }
  else if (act === "crladall") { timeGroups.forEach((g) => (CR.ladders[g.label] = ladderFor(g))); render(); }
  else if (act === "crcreate") { CR.created = true; logH("Created 84 samples in " + crGroups().length + " reaction groups", null); render(); }
});
document.addEventListener("change", (e) => {
  const t = e.target;
  if (t.dataset.act === "crcol") { CR.col = t.value; render(); }
  if (t.dataset.act === "crladsel" && t.value !== "") { CR.ladders[t.dataset.g] = +t.value; render(); }
});

/* ---------- v7 interactions ---------- */
document.addEventListener("click", (e) => {  // the switch slides before the page changes
  const a = e.target.closest(".mswitch a"); if (!a) return;
  e.preventDefault(); e.stopPropagation();
  const sw = a.parentElement, to = a.getAttribute("href"), interp = to.includes("/interpret");
  if (sw.classList.contains(interp ? "i" : "p")) return;
  sw.classList.toggle("i", interp); sw.classList.toggle("p", !interp);
  setTimeout(() => { location.hash = to.slice(1); }, 190);
}, true);
document.addEventListener("click", (e) => {
  const a = e.target.closest("[data-act]"); if (!a) return;
  const act = a.dataset.act, g = a.dataset.g ? nodes["group/" + a.dataset.g] : null;
  if (act === "accept7") accept7(nodes[a.dataset.k], a.dataset.seq, resById[a.dataset.id]);
  else if (act === "unaccept7") { const k = a.dataset.k + (a.dataset.seq && a.dataset.seq !== "1" ? "#" + a.dataset.seq : ""), r = resById[state.acc.get(k)] || accRes(nodes[a.dataset.k], a.dataset.seq); state.acc.delete(k); if (r && r.pick === "picked" && r.owner === state.me) r.pick = null; if (r && r.owner === state.me) r.saved_to_lab = false; logH(`Took back the accept on ${nodeName(nodes[a.dataset.k])}`, nodes[a.dataset.k]); render(); }
  else if (act === "dropask") { state.dropAsk = a.dataset.k || null; render(); }
  else if (act === "dropwhy") { const k = a.dataset.k, n = nodes[k.split("#")[0]]; state.sdrop.set(k, a.dataset.why); state.sdropDone.delete(k); state.dropAsk = null; logH(`Dropped ${nodeName(n)} #${k.split("#")[1]} from fits: ${a.dataset.why}`, n); toast(`<span>✕</span><div><b>Dropped ${esc(nodeName(n))} from fits</b>${n.parent?.results.length ? `<br>${esc(nodeName(n.parent))} needs a re-fit without it.` : ""}</div>`); render(); }
  else if (act === "undrop") { const k = a.dataset.k, n = nodes[k.split("#")[0]]; state.sdrop.delete(k); logH(`Put ${nodeName(n)} back`, n); render(); }
  else if (act === "droprow" && g) { const d = dropsOf(g), c = a.dataset.c; d.rows.has(c) ? d.rows.delete(c) : d.rows.set(c, "time point"); [...d.pts].filter((k) => k.endsWith("|" + c)).forEach((k) => d.pts.delete(k)); render(); }
  else if (act === "droppt" && g) { const d = dropsOf(g), k = a.dataset.k; d.pts.has(k) ? d.pts.delete(k) : d.pts.add(k); render(); }
  else if (act === "stagesug" && g) { const M = residModel(g, g.results[0]), d = dropsOf(g); M.sugRows.forEach((k) => d.rows.set(k, "suggested")); M.sugPts.forEach((k) => d.pts.add(k)); render(); }
  else if (act === "clearstaged" && g) { const d = dropsOf(g); d.rows.clear(); d.pts.clear(); countDropsIn(g).forEach((k) => state.sdrop.delete(k)); render(); }
  else if (act === "refit7" && g) refit7(g);
  else if (act === "savelab7") {
    const list = readyToSave(curExp); list.forEach((r) => { r._deep = false; saveDeep(r); });
    logH(`Saved ${list.length} result${list.length > 1 ? "s" : ""} to the lab`, null);
    toast(`◆<div><b>Saved ${list.length} to the lab</b><br><a href="#/p/${curExp}/interpret">See them in Interpret →</a></div>`, 6000); render();
  }
});
document.addEventListener("keydown", (e) => {
  if (e.target.matches?.("input, textarea, select, [contenteditable=true]") || state.searchOpen || e.metaKey || e.ctrlKey || e.altKey) return;
  const { parts, q } = parse(); if (parts[0] !== "p" || !EXPS[parts[1]]?.loaded || q.run) return;
  const k = e.key.toLowerCase();
  if (k === "m") { const sc = scopeOf(q); location.hash = (state.mode === "interpret" ? `/p/${parts[1]}/${defaultTab(parts[1])}` : `/p/${parts[1]}/interpret`) + (sc ? "?" + scopeParam(sc) : ""); return; }
  if (state.mode !== "process") return;
  if (k === "n") { const nx = nextUp(parts[1], parts[2]); if (nx) location.hash = nx.href.slice(1); return; }
  if (k === "a" && reviewNode && reviewCurrent) accept7(reviewNode, q.seq || "1", reviewCurrent);
});

if (!location.hash) location.hash = `#/p/${PROJECT}/group?g=25_4&d=1`;
render();
