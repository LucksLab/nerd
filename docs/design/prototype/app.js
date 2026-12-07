/* nerd web UI prototype (wave 4.6 design).
 * Plain JS so it opens from file:// with no build. The real UI is Svelte 5; this file
 * shows layout, navigation, states and interactions, not production structure.
 * The URL hash is the state: every view, filter and selection is in it. */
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
  return d < 60 ? `${Math.round(d)} min ago` : d < 1440 ? `${Math.round(d / 60)} h ago` : `${Math.round(d / 1440)} d ago`;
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
window.addEventListener("hashchange", render);

function render() {
  const { parts, q } = parse();
  document.documentElement.dataset.theme = state.theme;
  const view = $("#view");
  view.className = "";
  hideTip();
  if (!state.firstRunDone && parts[0] !== "setup") return go("/setup");
  let html = "", ctx = { module: null, project: null };
  if (parts[0] === "setup") { html = viewSetup(q); }
  else if (parts[0] === "p") {
    ctx.project = parts[1]; ctx.module = parts[2] || "overview";
    if (parts[1] !== PROJECT) html = viewOtherProject(parts[1]);
    else html = ({ overview: viewOverview, create: viewCreate, run: viewRun, review: viewReview, lab: viewLab })[ctx.module](q, view);
  } else if (parts[0] === "lab") { ctx.module = "lab"; html = viewLab(q, view); }
  else if (parts[0] === "settings") { ctx.module = "settings"; html = viewSettings(q); }
  else { html = viewHome(q); }
  renderBar(ctx, parts[0] === "setup");
  view.innerHTML = html;
  afterRender.splice(0).forEach((f) => f());
}
const afterRender = [];

/* ---------------- app bar ---------------- */
function renderBar(ctx, setup) {
  const running = tasks.filter((t) => t.state === "running" || t.state === "queued").length;
  const p = ctx.project;
  const mod = (id, label) => `<a href="#/p/${p}/${id === "overview" ? "" : id}" class="${ctx.module === id ? "on" : ""}">${label}</a>`;
  const projOwner = p === PROJECT ? F.inputs.owner : (F.projects.projects.find((x) => x.id === p) || {}).owner;
  $("#bar").innerHTML = setup ? `<span class="logo">nerd</span><span class="crumb">first run</span>` : `
    <a class="logo" href="#/">nerd</a>
    <span class="crumb"><a href="#/">Projects</a>${p ? ` / <a href="#/p/${p}/">${esc(p)}</a> <span class="role">${projOwner === state.me ? "owner" : "collaborator · owner " + esc(people[projOwner]?.netid)}</span>` : ctx.module === "lab" ? " / Lab" : ctx.module === "settings" ? " / Settings" : ""}</span>
    <nav id="modules">${p ? mod("overview", "Overview") + `<span class="sep">·</span>` + mod("create", "Create") + mod("run", "Run") + mod("review", "Review") + mod("lab", "Lab") : `<a href="#/" class="${!ctx.module ? "on" : ""}">Projects</a><a href="#/lab" class="${ctx.module === "lab" ? "on" : ""}">Lab</a>`}</nav>
    <span class="right">
      <button class="chip" data-act="tasks" title="Tasks"><span class="dot" style="background:${running ? "var(--running)" : "#666"}"></span>${running ? running + " running" : "no tasks running"}</button>
      <button class="chip" data-act="quest" title="Quest connection"><span class="dot" style="background:var(--ok)"></span>Quest</button>
      <select data-act="viewas" title="Prototype only: switch user to see the collaborator view">${["ppl_ekc", "ppl_smf"].map((id) => `<option value="${id}" ${state.me === id ? "selected" : ""}>you: ${people[id].netid}</option>`).join("")}</select>
      <button class="chip" data-act="theme">${state.theme === "light" ? "☾" : "☀"}</button>
      <a class="chip" href="#/settings" style="text-decoration:none">⚙</a>
    </span>`;
}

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
  return `<div class="row between" style="margin-bottom:20px"><div><h1>Projects</h1><div class="muted">A project is a folder. Open one to work in it.</div></div>
    <div class="row"><button class="btn" data-act="openfolder">Open folder…</button><button class="btn primary" data-act="newproject">New project</button></div></div>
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
      <div class="card"><h3>Empty state</h3><div class="muted" style="font-size:12px">With no projects yet, this list becomes:</div>
        <div class="empty" style="padding:20px;margin-top:8px"><div class="big">📁</div>No projects on this computer yet.<br><span class="faint">Open a project folder someone shared, or start a new one.</span></div></div>
      <div class="card"><h3>Before first run</h3><a href="#/setup" data-act="resetsetup">See the first-run screens</a></div>
    </div></div>`;
}

function viewOtherProject(id) {
  const p = F.projects.projects.find((x) => x.id === id);
  return `<h1>${esc(id)}</h1><div class="muted">${esc(p?.title)}</div><br>
    <div class="notice lock">Only ${esc(people[p?.owner]?.netid)} can change inputs in this project. You can run steps and review results.</div><br>
    <div class="empty"><div class="big">∅</div>The prototype has example data only for <a href="#/p/${PROJECT}/">${PROJECT}</a>.<br><span class="faint">This frame doubles as the "project folder not readable" error state:</span><br><br>
    <div class="notice fail" style="display:inline-flex">Can't read <span class="mono">${esc(p?.path)}/.nerd/nerd.sqlite</span>: Dropbox has not finished syncing this folder. <button class="btn sm">Retry</button></div></div>`;
}

/* ---------------- 5.3 project overview ---------------- */
function groupStatus(g, step) {
  if (step === "mut_count") {
    const per = g.sample_ids.map((sid) => latest(sid, "mut_count"));
    const runningSid = g.label === "70_3" ? g.sample_ids : [];
    return { per, done: per.filter(Boolean).length, n: per.length, running: runningSid.length > 0 };
  }
  const rs = resultsFor(g.id, step);
  return { rs, failed: g.label === "80_3" && step === "timecourse" };
}
function seriesOf(gid) {
  return results.filter((r) => r.step === "tempgrad" && r.uses.some((u) => resById[u.id]?.subject.id === gid));
}
function vchips(rs) {
  const by = {};
  rs.forEach((r) => (by[r.owner] = by[r.owner] || []).push(r));
  // "×N" = the most versions this person has of any one subject (quiet when everyone has only v1)
  const maxV = (list) => Math.max(...Object.values(list.reduce((a, r) => ((a[r.subject.id] = (a[r.subject.id] || 0) + 1), a), {})));
  return `<span class="vers">${Object.entries(by).map(([o, list]) => `<span class="vchip ${o === state.me ? "mine" : ""} ${list.some((r) => r.saved_to_lab) ? "saved" : ""}" title="${list.length} result(s) by ${people[o].netid}">${people[o].netid}${maxV(list) > 1 ? ` v1–v${maxV(list)}` : ""}</span>`).join("")}</span>`;
}
function viewOverview() {
  const counts = { s: F.inputs.samples.length, g: groups.length, r: results.length };
  const rows = groups.map((g) => {
    const m = groupStatus(g, "mut_count"), t = groupStatus(g, "timecourse"), tg = seriesOf(g.id);
    const mrs = g.sample_ids.flatMap((sid) => resultsFor(sid, "mut_count"));
    const tcState = t.failed && !t.rs.length ? st("fail", "failed") : t.rs.length ? st(t.rs[0].qc.status) : g.varies === "time" ? st("notrun") : `<span class="faint">n/a: endpoint group</span>`;
    return `<tr>
      <td><a href="#/p/${PROJECT}/review?group=${g.label}"><b>${esc(g.label)}</b></a></td>
      <td class="muted">${g.varies === "time" ? `time · ${g.fixed.temperature_c} °C` : "temperature (endpoint)"}</td>
      <td class="num">${g.sample_ids.length}</td>
      <td class="cell" data-go="#/p/${PROJECT}/review?group=${g.label}&step=mut_count"><div class="row"><span class="dots">${m.per.map((r) => `<b class="${m.running ? "running" : r ? dotCls(r.qc.status) : ""}"></b>`).join("")}</span><span class="tabnum muted">${m.done}/${m.n}</span>${vchips(mrs)}</div></td>
      <td class="cell" data-go="#/p/${PROJECT}/${t.rs.length ? "review" : "run"}?group=${g.label}&step=timecourse"><div class="row">${tcState}${vchips(t.rs)}</div></td>
      <td class="cell" data-go="#/p/${PROJECT}/review?group=${g.label}&step=tempgrad">${tg.length ? `<div class="row">${tg.map((r) => `<span class="tag">${esc(r.subject.id.split("|").pop().replace("-", "–").replace("C", " °C"))} · ${vlabel(r)}</span>`).join("")}</div>` : `<span class="faint">not in a series</span>`}</td></tr>`;
  }).join("");
  const feed = tasks.slice().reverse().map((t) => `<li><span>${person(t.owner).replace(/<\/span>[^<]*<\/span>$/, "</span></span>")}</span>
      <div><b>${people[t.owner].netid}</b> ${t.state === "running" ? "started" : "ran"} <b>${t.step}</b> on ${esc(t.scope)} <span class="faint">· ${t.executor === "quest" ? "Quest" : "this computer"}</span><br>${st(t.state)}${t.result_count ? ` <span class="muted">→ ${t.result_count} results</span>` : ""}${t.message ? `<div class="muted" style="font-size:12px">${esc(t.message)}</div>` : ""}</div>
      <span class="faint" style="font-size:11px">${ago(t.created_at)}</span></li>`).join("");
  return `<div class="row between" style="margin-bottom:18px"><div><h1>${PROJECT}</h1><div class="muted">fourU thermometer, DMS temperature series · ${counts.s} samples · ${counts.g} reaction groups · ${counts.r} results</div></div>
    <div class="row muted">Owner ${person(F.inputs.owner)} · you are <b>${isOwner() ? "owner" : "collaborator"}</b> · lab LucksLab · Quest ${st("completed", "reachable")}</div></div>
    <div style="display:grid;grid-template-columns:1fr 360px;gap:24px;align-items:start">
    <div class="col">
      <div class="card" style="padding:0"><div class="row between" style="padding:12px 16px"><h2 style="margin:0">Status</h2>
        <div class="row muted" style="font-size:12px">${st("completed", "done")}${st("completed_with_warnings", "warnings")}${st("failed", "failed")}${st("notrun")}<span class="vchip saved">saved to lab</span></div></div>
      <table class="t matrix"><thead><tr><th>Reaction group</th><th>Varies</th><th class="num">Samples</th><th>mut_count <span class="faint">(per sample)</span></th><th>timecourse</th><th>tempgrad <span class="faint">(series)</span></th></tr></thead><tbody>${rows}</tbody></table></div>
      <div class="card" style="padding:0"><div style="padding:12px 16px"><h2 style="margin:0">NMR reactions</h2></div>
      <table class="t matrix"><thead><tr><th>Reaction type</th><th>Temperatures</th><th class="num">Reactions</th><th>nmr_kinetic_fit</th></tr></thead><tbody>
      ${["deg", "add"].map((type) => { const rx = nmrRx.filter((r) => r.reaction_type === type); const temps = [...new Set(rx.map((r) => r.temperature_c))].sort((a, b) => a - b);
        return `<tr><td><b>${type === "deg" ? "degradation" : "adduction"}</b></td><td class="muted">${temps.join(", ")} °C</td><td class="num">${rx.length}</td><td class="cell" data-go="#/p/${PROJECT}/review?step=nmr_kinetic_fit&nmr=${type}"><div class="row"><span class="dots">${rx.map((r) => `<b class="${latest(r.id) ? dotCls(latest(r.id).qc.status) : ""}"></b>`).join("")}</span>${vchips(rx.map((r) => latest(r.id)).filter(Boolean))}</div></td></tr>`; }).join("")}
      </tbody></table></div>
    </div>
    <div class="col">
      <div class="card"><div class="row between"><h2 style="margin:0">Next</h2></div>
        <div class="col" style="margin-top:8px;gap:8px">
        <a class="btn" href="#/p/${PROJECT}/run?filter=failed&step=timecourse">Re-run 1 failed timecourse (80_3)</a>
        <a class="btn" href="#/p/${PROJECT}/run?filter=notfit&step=timecourse">Fit 1 group counted but not fit</a>
        <a class="btn" href="#/p/${PROJECT}/lab?tab=save">Save ${results.filter((r) => r.owner === state.me && r.pick === "picked" && !r.saved_to_lab).length} picked results to lab</a></div></div>
      <div class="card"><h2>Activity</h2><ul class="feed">${feed}</ul></div>
    </div></div>`;
}

/* ---------------- 5.4 create ---------------- */
const CREATE_STEPS = [["load", "Load", "FASTQ folder or sheet"], ["names", "Read names", "76/78 matched"], ["fill", "Fill columns", "probe, buffer, run…"], ["groups", "Reaction groups", "12 proposed"], ["registry", "Registry check", "1 to add"], ["check", "Check", "2 problems"], ["create", "Preview and create", ""]];
const draft = { pattern: "{num}-{construct}-{temp}c-{group}-{tp}-{treated}", reg_added: false, fixed: {} };
function parseName(n) {
  const m = n.replace(/_/g, "-").match(/^(\d+)-(fourU|EKC)-(WT)-?(\d+)c-([a-z]+|endpt)-?(\d)?-?([pm])$/i) || n.match(/^(\d+)-(fourU)-(WT)(\d+)c-([a-z])-(\d)-([pm])$/i);
  return m ? { num: m[1], construct: m[3], temp: m[4], group: m[5], tp: m[6] || "–", treated: m[7] } : null;
}
function viewCreate(q) {
  const step = q.step || "names";
  const ro = !isOwner();
  const names = F.inputs.samples.map((s) => s.name).concat(["078-fourU-WT-80c-c-7-p", "fourU_WT_80c_ctrl.fastq.gz"]);
  const stepState = (id) => (id === "registry" && !draft.reg_added) || id === "check" ? "issue" : ["load", "names", "fill", "groups"].includes(id) ? "done" : "";
  let body = "";
  if (step === "load") body = `<h2>Load</h2><div class="grid2">
      <div class="card"><h3>FASTQ folder on this computer</h3><div class="row"><input class="input grow mono" value="~/LucksLab Dropbox/EKC/seq/fourU_DMS" ${ro ? "disabled" : ""}><button class="btn">Choose…</button></div><div class="muted" style="margin-top:6px">${names.length * 2} FASTQ files found (${names.length} pairs)</div></div>
      <div class="card"><h3>Quest path</h3><div class="row"><input class="input grow mono" placeholder="/projects/p31234/seq/…" ${ro ? "disabled" : ""}><button class="btn">List</button></div></div>
      <div class="card"><h3>Sample sheet (CSV)</h3><button class="btn">Choose a CSV…</button><div class="faint" style="margin-top:6px">Same columns as <span class="mono">nerd samples infer</span> writes.</div></div>
      <div class="card"><h3>An earlier recipe</h3><select class="input"><option>fourU_DMS (2024-04-24)</option><option>fourU_DMS (2024-04-05)</option></select></div></div>`;
  else if (step === "names") {
    const parsed = names.map((n) => [n, parseName(n)]);
    const ok = parsed.filter((p) => p[1]).length;
    body = `<h2>Read names</h2><p class="muted">nerd proposes a pattern from the file names. Edit it; the table updates as you type.</p>
      <div class="row"><input class="input grow mono" style="font-size:14px" value="${esc(draft.pattern)}" ${ro ? "disabled" : ""}><button class="btn" title="nerd samples tokens">Tokens…</button></div>
      <div class="row" style="margin:6px 0 12px;gap:6px">${["{num}", "{construct}", "{temp}", "{group}", "{tp}", "{treated}", "{rep}", "{*}"].map((t) => `<span class="tag mono">${t}</span>`).join("")}</div>
      <div class="row" style="margin-bottom:8px">${st(ok === names.length ? "completed" : "completed_with_warnings", `matched ${ok}/${names.length}, ${names.length - ok} unmatched`)}<span class="grow"></span><div class="seg"><button class="on">All</button><button>Unmatched</button></div></div>
      <div class="tablewrap" style="max-height:520px"><table class="t"><thead><tr><th>File name (R1)</th>${["num", "construct", "temp", "group", "tp", "treated"].map((c) => `<th>{${c}}</th>`).join("")}</tr></thead><tbody>
      ${parsed.map(([n, p]) => `<tr${p ? "" : ` style="background:color-mix(in srgb,var(--fail) 8%,transparent)"`}><td class="mono">${esc(n)}</td>${p ? ["num", "construct", "temp", "group", "tp", "treated"].map((c) => `<td class="mono">${esc(p[c])}</td>`).join("") : `<td colspan="6" class="muted">${st("failed", "no match")}: ${n.includes("_") ? "uses _ where the pattern expects -" : "token {temp} not found"}</td>`}</tr>`).join("")}
      </tbody></table></div>`;
  } else if (step === "fill") {
    const cols = ["name", "probe", "conc", "rt_protocol", "buffer", "additives", "sequencing run", "time"];
    body = `<h2>Fill columns</h2><p class="muted">Select rows, then set a value for all of them. Click a cell to edit one. Values come from the registry.</p>
      <div class="card row" style="padding:8px 12px;margin-bottom:10px;background:var(--surface-2)"><b>Set for 12 selected rows</b>
        <select class="input"><option>probe</option><option>probe concentration</option><option>buffer</option><option>additive</option><option>sequencing run</option></select>
        <select class="input"><option>DMS (registry)</option><option>1M7 (registry)</option></select><button class="btn primary sm">Apply</button><span class="grow"></span><span class="faint">⌘A select all · ⇧-click range · ⌘V paste a column</span></div>
      <div class="tablewrap" style="max-height:560px"><table class="t sheet"><thead><tr><th style="width:24px"><input type="checkbox"></th>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>
      ${F.inputs.samples.slice(0, 24).map((s, i) => `<tr class="${i < 12 ? "sel" : ""}"><td style="padding:0 6px"><input type="checkbox" ${i < 12 ? "checked" : ""}></td>
        <td><div class="mono">${esc(s.name)}</div></td><td class="${i < 12 ? "filled" : ""}"><div contenteditable="${!ro}">${probes[s.probe].disp_name}</div></td><td><div contenteditable="${!ro}" class="tabnum">${fmtConc(s.probe_concentration_m)}</div></td>
        <td><div contenteditable="${!ro}">${s.rt_protocol}</div></td><td><div contenteditable="${!ro}">${buffers[s.buffer].disp_name}</div></td><td class="${i === 5 ? "bad" : ""}"><div contenteditable="${!ro}">${i === 5 ? "Mg2+" : "–"}</div></td>
        <td><div contenteditable="${!ro}" class="mono" style="font-size:11px">${runs[s.sequencing_run].name}</div></td><td><div class="tabnum">${fmtTime(s.reaction_time_s)}</div></td></tr>`).join("")}
      </tbody></table></div><div class="muted" style="margin-top:6px">Showing 24 of ${F.inputs.samples.length}. Cell in red: "Mg2+" is not in the registry (did you mean <b>MgCl2</b>?).</div>`;
  } else if (step === "groups") {
    body = `<h2>Reaction groups</h2><p class="muted">Proposed from the names. Each group declares what varies; the ladder shows its values.</p>
      <div class="row" style="margin-bottom:10px"><button class="btn sm" ${ro ? "disabled" : ""}>Merge selected</button><button class="btn sm" ${ro ? "disabled" : ""}>Split…</button><span class="faint">Drag a sample between groups to move it.</span></div>
      <div class="col">${groups.map((g) => { const ss = g.sample_ids.map((i) => samples[i]);
        return `<div class="card row" style="padding:10px 14px"><input type="checkbox"><input class="input mono" style="width:90px" value="${g.label}" ${ro ? "disabled" : ""}>
        <select class="input" ${ro ? "disabled" : ""}><option ${g.varies === "time" ? "selected" : ""}>varies: time</option><option ${g.varies === "temperature" ? "selected" : ""}>varies: temperature</option><option>varies: probe concentration</option><option>varies: additive</option></select>
        <span class="muted" style="width:110px">${g.varies === "time" ? `at ${g.fixed.temperature_c} °C` : "endpoint, 600 s"}</span>
        <span class="row wrap" style="gap:4px">${ss.map((s) => `<span class="tag tabnum" title="${esc(s.name)}" style="${s.treated ? "" : "border:1px dashed var(--line-2);background:transparent"}">${g.varies === "time" ? fmtTime(s.reaction_time_s) : s.temperature_c + " °C"}${s.treated ? "" : " (−)"}</span>`).join("")}</span></div>`; }).join("")}</div>`;
  } else if (step === "registry") {
    body = `<h2>Registry check</h2><p class="muted">Everything the samples name must be in the lab registry before they can be created.</p>
      <table class="t" style="margin-bottom:16px"><tr><td>${st("completed")}</td><td>construct <b>4U_wt</b></td><td class="muted">in registry (v2, 80 nt)</td></tr>
      <tr><td>${st("completed")}</td><td>buffer <b>pH6.5_A</b></td><td class="muted">in registry</td></tr>
      <tr><td>${draft.reg_added ? st("completed") : st("completed_with_warnings", "missing")}</td><td>additive <b>MgCl2</b></td><td class="muted">${draft.reg_added ? "added just now by you" : "not in registry: used by 1 sample"}</td></tr></table>
      ${draft.reg_added ? "" : `<div class="card"><h3>Add additive to the lab registry</h3><div class="grid2"><label class="f"><span>Name</span><input class="input" value="MgCl2"></label>
      <label class="f"><span>Kind</span><select class="input"><option>metal</option><option>ligand</option><option>other</option></select></label>
      <label class="f"><span>Default unit</span><select class="input"><option>M (shown as mM)</option></select></label></div>
      <div class="row" style="margin-top:12px"><button class="btn primary" data-act="addreg">Add to registry</button><span class="faint">Anyone in the lab can add. CLI: <span class="mono">nerd lab add additive</span></span></div></div>`}`;
  } else if (step === "check") {
    body = `<h2>Check</h2><table class="t"><thead><tr><th></th><th>Row</th><th>Problem</th><th>Fix</th></tr></thead><tbody>
      <tr><td>${st("failed", "")}</td><td class="mono">fourU_WT_80c_ctrl</td><td>name does not match the pattern, so it has no group</td><td><button class="btn sm">Leave it out</button> <button class="btn sm">Fill by hand</button></td></tr>
      <tr><td>${st("failed", "")}</td><td class="mono">078-fourU-WT-80c-c-7-p</td><td>R2 file not found next to R1</td><td><button class="btn sm">Choose R2…</button></td></tr>
      <tr><td>${st("completed_with_warnings", "")}</td><td class="mono">053_fourU_WT10c_a_6_m</td><td>untreated sample shares reaction time with 054 (expected for a −)</td><td class="faint">no action needed</td></tr></tbody></table>`;
  } else {
    body = `<h2>Preview and create</h2><div class="grid2"><div class="card"><div style="font-size:28px;font-weight:600">${F.inputs.samples.length} samples</div><div class="muted">in ${groups.length} reaction groups · 3 sequencing runs · both FASTQ files found for every sample</div></div>
      <div class="card"><h3>Time ladders</h3>${groups.slice(0, 4).map((g) => `<div class="row"><b class="mono" style="width:50px">${g.label}</b><span class="muted tabnum" style="font-size:12px">${g.sample_ids.map((i) => fmtTime(samples[i].reaction_time_s)).join(" · ")}</span></div>`).join("")}<div class="faint">+ ${groups.length - 4} more</div></div></div>
      <div class="row" style="margin-top:18px"><button class="btn primary" ${ro ? "disabled" : ""} data-act="createall">Create ${F.inputs.samples.length} samples and ${groups.length} groups</button><span class="muted">All or nothing. CLI: <span class="mono">nerd create samples DIR</span></span></div>`;
  }
  return `<div class="split" style="margin:-24px"><aside class="side">
    <div class="row between"><h3 style="margin:0">New samples</h3><span class="tag" title="Shared with nerd create samples in the terminal">draft saved · 2 min ago</span></div>
    <div class="faint" style="font-size:11px;margin:4px 0 12px">Continue this draft in a terminal with <span class="mono">nerd create samples</span>.</div>
    <nav class="stepper">${CREATE_STEPS.map(([id, t, sub], i) => `<a href="#/p/${PROJECT}/create?step=${id}" class="${step === id ? "on" : ""} ${stepState(id)}"><span class="n">${stepState(id) === "done" ? "✓" : stepState(id) === "issue" ? "!" : i + 1}</span><span>${t}<small>${sub}</small></span></a>`).join("")}</nav>
    <hr class="sep"><div class="navlist"><div class="h">Also under Create</div><a href="#/p/${PROJECT}/create?step=load">NMR reactions</a><a href="#/p/${PROJECT}/create?step=fill">Existing inputs</a></div>
    </aside><section class="pane">${ro ? `<div class="notice lock" style="margin-bottom:14px">Only ${people[F.inputs.owner].netid} can change inputs in this project. You are viewing them read-only.</div>` : ""}${body}
    <div class="row between" style="margin-top:20px">${(() => { const i = CREATE_STEPS.findIndex((s) => s[0] === step); return `${i > 0 ? `<a class="btn" href="#/p/${PROJECT}/create?step=${CREATE_STEPS[i - 1][0]}">← ${CREATE_STEPS[i - 1][1]}</a>` : "<span></span>"}${i < CREATE_STEPS.length - 1 ? `<a class="btn primary" href="#/p/${PROJECT}/create?step=${CREATE_STEPS[i + 1][0]}">${CREATE_STEPS[i + 1][1]} →</a>` : ""}`; })()}</div></section></div>`;
}

/* ---------------- 5.5 run ---------------- */
const SPECS = {
  mut_count: { subject: "samples", fields: [["plugin", "engine", "shapemapper", "", "Counting tool."], ["dms_mode", "bool", true, "", "Count DMS-specific mutations (A, C)."], ["amplicon", "bool", true, "", "Reads are amplicons with primer sites trimmed."], ["min_depth", "int", 5000, "reads", "Sites below this depth are masked."], ["n_proc", "int", 8, "cores", "Cores per ShapeMapper job."]] },
  timecourse: { subject: "reaction groups", fields: [["engine", "engine", "python_baseline", "", "Fitting engine."], ["rounds", "list", "free, global, constrained", "", "Fit rounds, in order."], ["min_points", "int", 6, "points", "Fewer points than this gives a QC warning."], ["kdeg_s", "float", "", "1/s", "Probe degradation rate; blank = from NMR result."]] },
  tempgrad: { subject: "temperature series", fields: [["mode", "enum", "two_state_melt", "", "two_state_melt or arrhenius."], ["model", "enum", "free_kadd", "", "How k_add is treated across temperature."], ["t_min_c", "float", 10, "°C", "Lowest temperature to include."], ["t_max_c", "float", 80, "°C", "Highest temperature to include."]] },
  nmr_kinetic_fit: { subject: "NMR reactions", fields: [["model", "enum", "exponential", "", "Decay model."], ["baseline", "enum", "arpls", "", "Baseline correction."]] },
};
const runSel = new Set(["80_3"]);
const runOverrides = {};
function viewRun(q) {
  const step = q.step || "timecourse", where = q.where || (step === "mut_count" ? "quest" : "local"), filter = q.filter || "all", view = q.view || "setup";
  if (q.group && !runSel.has(q.group) && !q._kept) { runSel.clear(); runSel.add(q.group); }
  if (view === "tasks") return runTasksView(q);
  const spec = SPECS[step];
  const filters = { all: "All", notcounted: "Not yet counted", notfit: "Counted but not fit", failed: "Failed" };
  const rowsG = groups.filter((g) => {
    const t = resultsFor(g.id, "timecourse");
    if (filter === "failed") return g.label === "80_3";
    if (filter === "notfit") return g.varies === "time" && !t.length;
    if (filter === "notcounted") return g.sample_ids.some((s) => !latest(s, "mut_count"));
    return true;
  });
  const sel = [...runSel].map((l) => groupByLabel[l]).filter(Boolean);
  const defaults = { min_points: 6, n_proc: 8 };
  const formVals = { ...(q.set ? Object.fromEntries(q.set.split(",").map((kv) => kv.split(":"))) : {}) };
  const field = ([k, type, def, unit, help]) => {
    const v = formVals[k] ?? def, differs = formVals[k] !== undefined && String(formVals[k]) !== String(def);
    const src = k === "min_depth" || k === "n_proc" ? "lab" : k === "min_points" ? "project" : "built-in";
    return `<label class="f"><span><b>${k}</b>${differs ? ` <span class="diffmark" title="differs from default ${esc(def)}">● changed</span>` : ""} <span class="src ${src === "lab" ? "lab" : src === "project" ? "project" : ""}" title="where the default comes from">${src}</span></span>
      ${type === "bool" ? `<select class="input" data-set="${k}"><option ${v === true || v === "true" ? "selected" : ""}>true</option><option ${v === false || v === "false" ? "selected" : ""}>false</option></select>`
      : type === "enum" || type === "engine" ? `<select class="input" data-set="${k}"><option>${esc(v)}</option></select>`
      : `<div class="row" style="gap:6px"><input class="input grow ${type === "int" || type === "float" ? "tabnum" : ""}" data-set="${k}" value="${esc(v)}">${unit ? `<span class="muted" style="width:40px">${unit}</span>` : ""}</div>`}
      <span class="faint" style="font-size:11px">${esc(help)}</span></label>`;
  };
  const usesRows = sel.map((g) => {
    if (step === "timecourse") {
      return g.sample_ids.map((sid) => { const s = samples[sid], vs = resultsFor(sid, "mut_count"), chosen = runOverrides[sid] || vs[0]?.id;
        return `<tr><td class="mono" style="font-size:11px">${g.label}</td><td class="mono" style="font-size:11px">${esc(s.name)}</td><td><input type="checkbox" ${q.exclude?.split(",").includes(s.name.slice(0, 3)) ? "" : "checked"} data-act="exclude" data-s="${s.name.slice(0, 3)}" title="Uncheck to exclude this sample from this run"></td>
        <td>${vs.length ? `<select class="input" style="padding:2px 6px" data-act="override" data-sid="${sid}">${vs.map((r, i) => `<option value="${r.id}" ${r.id === chosen ? "selected" : ""}>mut_count ${vlabel(r)}${i === 0 ? " (most recent)" : ""}</option>`).join("")}</select>` : `<span class="faint">none yet: counts will be missing</span>`}</td>
        <td>${vs[0] ? st(resById[chosen].qc.status) : ""}</td></tr>`; }).join("");
    }
    return `<tr><td class="mono">${g.label}</td><td colspan="4" class="muted">${step === "mut_count" ? g.sample_ids.length + " samples · FASTQ pairs" : "uses most recent results"}</td></tr>`;
  }).join("");
  const nSamples = sel.reduce((a, g) => a + g.sample_ids.length, 0) - (q.exclude ? q.exclude.split(",").length : 0);
  return `<div class="row between" style="margin-bottom:14px"><div class="row"><h1>Run</h1><div class="seg" style="margin-left:12px"><button class="on">Set up</button><button data-q="view=tasks">Tasks <span class="tag">${tasks.length}</span></button></div></div>
    <div class="row"><span class="muted">Step</span><div class="seg">${STEPS.map((s) => `<button class="${s === step ? "on" : ""}" data-q="step=${s}">${s}</button>`).join("")}</div></div></div>
    <div style="display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:20px;align-items:start">
    <div class="col">
      <div class="card" style="padding:0">
        <div class="row" style="padding:10px 14px"><h3 style="margin:0">1 · Pick ${spec.subject}</h3><span class="grow"></span>${Object.entries(filters).map(([k, l]) => `<button class="btn sm ${filter === k ? "primary" : ""}" data-q="filter=${k}">${l}</button>`).join("")}</div>
        ${step === "nmr_kinetic_fit" ? `<div class="empty" style="margin:0 14px 14px">Pick NMR reactions: ${nmrRx.length} in this project, all fit once.</div>` : rowsG.length ? `<table class="t"><thead><tr><th style="width:28px"></th><th>Reaction group</th><th>Varies</th><th>mut_count</th><th>timecourse</th><th>tempgrad</th></tr></thead><tbody>
        ${rowsG.map((g) => { const m = groupStatus(g, "mut_count"), t = resultsFor(g.id, "timecourse");
          return `<tr class="click ${runSel.has(g.label) ? "sel" : ""}" data-act="togglerun" data-l="${g.label}"><td><input type="checkbox" ${runSel.has(g.label) ? "checked" : ""}></td><td><b>${g.label}</b></td><td class="muted">${g.varies === "time" ? g.fixed.temperature_c + " °C" : "endpoint"}</td>
          <td><span class="dots">${m.per.map((r) => `<b class="${m.running ? "running" : r ? dotCls(r.qc.status) : ""}"></b>`).join("")}</span></td>
          <td>${g.label === "80_3" && !t.length ? st("failed") : t.length ? st(t[0].qc.status, vlabel(t[0])) : st("notrun")}</td><td>${seriesOf(g.id).length ? st("completed", "in series") : st("notrun")}</td></tr>`; }).join("")}</tbody></table>`
          : `<div class="empty" style="margin:0 14px 14px">Nothing matches "${filters[filter]}". <a href="#" data-q="filter=all">Show all</a></div>`}
      </div>
      ${sel.length ? `<div class="card" style="padding:0"><div style="padding:10px 14px"><h3 style="margin:0">3 · What it uses${step === "timecourse" ? " · exclude samples" : ""}</h3>
        <div class="faint" style="font-size:12px">Default: the most recent result for each sample. Change one to use another version. Uncheck a sample to leave it out of this run only.</div></div>
        <table class="t"><thead><tr><th>Group</th><th>Sample</th><th>Use</th><th>Result</th><th>QC</th></tr></thead><tbody>${usesRows}</tbody></table></div>` : ""}
    </div>
    <div class="col" style="position:sticky;top:64px">
      <div class="card"><h3>2 · Settings for ${step}</h3><div class="faint" style="font-size:12px;margin-bottom:10px">Generated from the step's spec. Defaults come from the lab and the project.</div>
        <div class="col">${spec.fields.map(field).join("")}</div>
        <div class="row" style="margin-top:12px"><label class="row" style="gap:5px"><input type="radio" name="scope" checked> this run only</label><label class="row" style="gap:5px"><input type="radio" name="scope"> save as project default</label></div></div>
      <div class="card"><h3>4 · Where it runs</h3><div class="seg"><button class="${where === "local" ? "on" : ""}" data-q="where=local">This computer</button><button class="${where === "quest" ? "on" : ""}" data-q="where=quest">Quest</button></div></div>
      <div class="card"><h3>5 · Dry run</h3>
        ${sel.length ? `<table class="t"><tr><td class="muted">${spec.subject}</td><td class="num">${sel.length}</td></tr><tr><td class="muted">samples</td><td class="num">${nSamples}</td></tr>
        <tr><td class="muted">results it will make</td><td class="num">${step === "mut_count" ? nSamples : sel.length}</td></tr><tr><td class="muted">${where === "quest" ? "Quest jobs" : "local processes"}</td><td class="num">${step === "mut_count" ? nSamples : 1}</td></tr>
        <tr><td class="muted">version</td><td class="num">${sel.map((g) => `${people[state.me].netid} v${resultsFor(g.id, step).filter((r) => r.owner === state.me).length + 1}`).join(", ")}</td></tr></table>
        <details style="margin-top:8px"><summary class="muted">CLI command</summary><pre class="log">nerd run ${step} --groups ${[...runSel].join(",")}${q.exclude ? " --exclude " + q.exclude : ""}${Object.keys(runOverrides).length ? " --uses …" : ""} --on ${where}</pre></details>
        <button class="btn primary" style="width:100%;margin-top:10px" data-act="submit" data-step="${step}" data-where="${where}">Submit ${sel.length} ${step}</button>`
        : `<div class="empty" style="padding:16px">Select ${spec.subject} on the left.</div>`}</div>
    </div></div>`;
}
function runTasksView(q) {
  return `<div class="row between" style="margin-bottom:14px"><div class="row"><h1>Run</h1><div class="seg" style="margin-left:12px"><button data-q="view=setup">Set up</button><button class="on">Tasks <span class="tag">${tasks.length}</span></button></div></div>
    <div class="row muted">CLI: <span class="mono">nerd task list</span></div></div>
    <div class="tablewrap"><table class="t"><thead><tr><th>State</th><th>Step</th><th>Scope</th><th>By</th><th>Where</th><th class="num">Results</th><th>Started</th><th></th></tr></thead><tbody>
    ${tasks.slice().reverse().map((t) => `<tr class="click" data-act="taskdrawer" data-id="${t.id}"><td>${st(t.state)}</td><td><b>${t.step}</b></td><td>${esc(t.scope)}${t.message ? `<div class="muted" style="font-size:12px">${esc(t.message)}</div>` : ""}</td><td>${person(t.owner)}</td><td>${t.executor === "quest" ? "Quest" : "this computer"}</td><td class="num">${t.result_count || "–"}</td><td class="faint">${ago(t.created_at)}</td><td><button class="btn sm">Logs</button></td></tr>`).join("")}
    </tbody></table></div>`;
}
function taskDrawer(id) {
  const t = tasks.find((x) => x.id === id);
  const made = results.filter((r) => r.task === id);
  $("#drawer").innerHTML = `<div class="row between"><h2 style="margin:0">${t.step} · ${esc(t.scope)}</h2><button class="btn ghost" data-act="closedrawer">✕</button></div>
    <div class="row" style="margin:8px 0 16px">${st(t.state)} ${person(t.owner)} <span class="faint">${t.executor === "quest" ? "Quest" : "this computer"} · ${ago(t.created_at)}</span></div>
    ${t.state === "failed" ? `<div class="notice fail" style="margin-bottom:12px">${esc(t.message)}</div><div class="row" style="margin-bottom:12px"><a class="btn primary" href="#/p/${PROJECT}/run?step=timecourse&group=80_3&exclude=078">Exclude 078 and re-run</a><a class="btn" href="#/p/${PROJECT}/run?step=timecourse&group=80_3&set=rounds:global">Re-run with global round</a></div>` : ""}
    ${t.state === "running" ? `<div class="notice" style="margin-bottom:12px">7 Quest jobs: 4 finished, 3 running. nerd collects the results when all finish; you can close this.</div>` : ""}
    <h3>Logs</h3><pre class="log">[${t.created_at}] task ${t.id}
[..] ${t.step} on ${t.scope} (${t.executor})
${t.executor === "quest" ? "[..] sbatch --partition=short … shapemapper --dms …\n[..] job 4419823 queued\n" : ""}[..] ${t.state === "failed" ? "ERROR " + t.message : t.state === "running" ? "waiting for jobs…" : "done: " + t.result_count + " results"}</pre>
    ${made.length ? `<h3 style="margin-top:16px">Results it made (${made.length})</h3><div class="col" style="gap:4px">${made.slice(0, 8).map((r) => `<a href="${reviewLink(r)}">${r.step} · ${subjectName(r)} · ${vlabel(r)}</a>`).join("")}${made.length > 8 ? `<span class="faint">+ ${made.length - 8} more</span>` : ""}</div>` : ""}
    <div class="row" style="margin-top:16px"><button class="btn">report.html</button><button class="btn">qc.json</button></div>`;
  $("#drawer").classList.add("open");
}
const subjectName = (r) => r.subject.kind === "sample" ? samples[r.subject.id].name : r.subject.kind === "reaction_group" ? groupById[r.subject.id].label : r.subject.kind === "series" ? r.subject.id.replace(/\|/g, " · ") : `NMR ${r.subject.id.slice(-6)}`;
function reviewLink(r) {
  if (r.step === "mut_count") { const s = samples[r.subject.id]; return `#/p/${PROJECT}/review?group=${groupById[s.reaction_group].label}&step=mut_count&sample=${s.name.slice(0, 3)}&r=${r.id.slice(-6)}`; }
  if (r.step === "timecourse") return `#/p/${PROJECT}/review?group=${groupById[r.subject.id].label}&step=timecourse&r=${r.id.slice(-6)}`;
  if (r.step === "tempgrad") return `#/p/${PROJECT}/review?step=tempgrad&r=${r.id.slice(-6)}`;
  return `#/p/${PROJECT}/review?step=nmr_kinetic_fit`;
}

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
    <span class="tools"><button class="btn ghost sm" data-act="copy" data-what="data" title="Copy data (CSV)">⧉ data</button><button class="btn ghost sm" data-act="copy" data-what="SQL" title="Copy the SQL that reproduces this plot">SQL</button><button class="btn ghost sm" data-act="copy" data-what="Python">Py</button><button class="btn ghost sm" data-act="copy" data-what="image (SVG/PNG)" title="Save image">⤓</button></span></header>${body}</div>`;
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
  const rows = nmrRx.map((x) => ({ x, r: latest(x.id) })).filter((d) => d.r);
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
  const max = Math.max(...vals) || 1;
  return `<svg width="${w}" height="${h}">${vals.map((v, i) => `<rect x="${(i * w) / vals.length}" y="${h - (v / max) * h}" width="${Math.max(1, w / vals.length - 0.5)}" height="${(v / max) * h}" fill="${col}"/>`).join("")}</svg>`;
}

/* ---------------- 5.6 review ---------------- */
let reviewCurrent = null, reviewNav = null;
function viewReview(q, view) {
  view.className = "full";
  const step = q.step || "timecourse";
  const g = groupByLabel[q.group || (step === "tempgrad" ? "" : "25_4")] || (step === "tempgrad" ? null : groupByLabel["25_4"]);
  // subjects + results for the current view
  let subjectRs = [], film = "", main = "", subj = "";
  if (step === "nmr_kinetic_fit") {
    const rs = nmrRx.map((x) => latest(x.id)).filter(Boolean);
    subjectRs = rs; subj = "NMR reactions";
    main = plotNmr(q) + `<div class="tablewrap" style="margin-top:16px;max-height:340px"><table class="t"><thead><tr><th></th><th>Type</th><th class="num">T (°C)</th><th class="num">Rep</th><th>Substrate</th><th class="num">k (1/s)</th><th>Result</th><th>QC</th></tr></thead><tbody>
      ${nmrRx.map((x) => { const r = latest(x.id); return `<tr><td>${flag(r)}</td><td>${x.reaction_type}</td><td class="num">${x.temperature_c}</td><td class="num">${x.replicate}</td><td>${esc(x.substrate)}</td><td class="num">${r.payload.k_per_s.toExponential(2)}</td><td>${vlabel(r)}</td><td>${st(r.qc.status)}</td></tr>`; }).join("")}</tbody></table></div>`;
  } else if (step === "tempgrad" && (!g || g.varies === "time")) {
    subjectRs = results.filter((r) => r.step === "tempgrad");
    subj = "Temperature series 4U_wt · pH6.5_A · DMS";
  } else if (step === "tempgrad" && g.varies !== "time") {
    subj = `${g.label} (endpoint)`; main = plotEndpoint(g, q);
  } else if (step === "mut_count") {
    const sid = (g.sample_ids.find((s) => samples[s].name.startsWith(q.sample || "~")) || g.sample_ids[0]);
    subjectRs = resultsFor(sid, "mut_count"); subj = samples[sid].name;
    film = g.sample_ids.map((s) => { const sm = samples[s], lr = latest(s, "mut_count");
      return `<a href="#/p/${PROJECT}/review?group=${g.label}&step=mut_count&sample=${sm.name.slice(0, 3)}" class="${s === sid ? "on" : ""}" data-film><span class="lbl">${sm.name.slice(0, 3)}</span> <span class="faint" style="font-size:11px">${sm.treated ? fmtTime(sm.reaction_time_s) : "(−)"}</span>${lr ? `<span class="fl">${lr.pick === "picked" ? "⚑" : ""}</span>${spark(lr.payload.reactivity.modrate.slice(19))}<div style="margin-top:2px">${st(lr.qc.status, resultsFor(s, "mut_count").length > 1 ? resultsFor(s, "mut_count").length + " versions" : "")}</div>` : `<div class="faint" style="height:40px;padding-top:8px">not counted</div>`}</a>`; }).join("");
  } else {
    subjectRs = resultsFor(g.id, "timecourse"); subj = `${g.label} · ${g.fixed.temperature_c} °C`;
    film = groups.filter((x) => x.varies === "time").map((x) => { const lr = latest(x.id, "timecourse");
      return `<a href="#/p/${PROJECT}/review?group=${x.label}&step=timecourse${q.site ? "&site=" + q.site : ""}" class="${x === g ? "on" : ""}" data-film><span class="lbl">${x.label}</span>${lr ? `<span class="fl">${lr.pick === "picked" ? "⚑" : lr.pick === "rejected" ? "✕" : ""}</span>${spark(lr.payload.sites.map((d) => d.log_kobs + 20))}<div style="margin-top:2px">${st(lr.qc.status, resultsFor(x.id, "timecourse").length > 1 ? resultsFor(x.id, "timecourse").length + " versions" : "")}</div>` : `<div style="height:40px;padding-top:8px">${x.label === "80_3" ? st("failed") : st("notrun")}</div>`}</a>`; }).join("");
  }
  const cur = subjectRs.find((r) => r.id.endsWith(q.r || "~")) || subjectRs[0];
  const cmpR = q.cmp ? results.find((r) => r.id.endsWith(q.cmp)) : null;
  reviewCurrent = cur; reviewNav = [...(film.matchAll(/href="([^"]+)"/g))].map((m) => m[1].replace(/&amp;/g, "&"));
  if (!main && cur) {
    if (step === "mut_count") { const s = samples[cur.subject.id]; const un = g.sample_ids.map((x) => samples[x]).find((x) => !x.treated); main = plotReactivity(cur, q, un && un.id !== s.id ? latest(un.id, "mut_count") : null, cmpR) + `<div style="display:grid;grid-template-columns:340px 1fr;gap:16px;margin-top:16px">${plotStructure(cur)}${plotFrame("depth", "Read depth", "per nucleotide", `<div style="padding:20px 0">${spark(cur.payload.reactivity.depth, 520, 120, "var(--seq-4)")}</div>`)}</div>`; }
    else if (step === "timecourse") main = plotRates(cur, q, cmpR) + `<div style="margin-top:16px">${plotTimecourse(cur, g, q, cmpR)}</div>`;
    else if (step === "tempgrad") main = plotTempgrad(cur, q, cmpR);
  }
  if (!main) main = `<div class="empty"><div class="big">∅</div>No ${step} result for ${esc(subj)} yet.<br><br><a class="btn primary" href="#/p/${PROJECT}/run?step=${step}&group=${g?.label || ""}">Run ${step} on ${esc(g?.label || "it")}</a></div>
    ${g?.label === "80_3" ? `<div class="notice fail" style="margin-top:12px">The last attempt failed (jdl, 8 min ago): fit did not converge for 31 of 82 sites. <a href="#" data-act="taskdrawer" data-id="${tasks.find((t) => t.state === "failed").id}">Logs</a></div>` : ""}`;

  // left: subjects list
  const left = `<div class="navlist">
    <div class="h">Step</div>${["mut_count", "timecourse", "tempgrad", "nmr_kinetic_fit"].map((s) => `<a href="#/p/${PROJECT}/review?step=${s}${g && s !== "nmr_kinetic_fit" ? "&group=" + g.label : ""}" class="${s === step ? "on" : ""}">${s}</a>`).join("")}
    <div class="h">Reaction groups</div>${groups.map((x) => { const lr = latest(x.id, "timecourse"); return `<a href="#/p/${PROJECT}/review?group=${x.label}&step=${step === "nmr_kinetic_fit" ? "timecourse" : step}" class="${x === g ? "on" : ""}"><span>${x.label} <span class="faint" style="font-weight:400">${x.varies === "time" ? x.fixed.temperature_c + " °C" : "endpoint"}</span></span>${lr ? (lr.pick === "picked" ? "⚑" : "") : x.label === "80_3" ? st("failed", "") : ""}</a>`; }).join("")}
    <div class="h">Temperature series</div><a href="#/p/${PROJECT}/review?step=tempgrad" class="${step === "tempgrad" && !g ? "on" : ""}">4U_wt · pH6.5_A · DMS</a></div>`;

  // right: versions, QC, settings, uses, actions
  const byOwner = {}; subjectRs.forEach((r) => (byOwner[r.owner] = byOwner[r.owner] || []).push(r));
  const single = subjectRs.length === 1;
  const right = cur ? `<h3>Results for ${esc(subj)}</h3>
    ${single ? `<div class="row between"><span>${person(cur.owner)} · v${cur.version}</span>${flag(cur)}</div><div class="faint" style="font-size:12px;margin-top:4px">Only one result. Re-running makes v2.</div>`
      : `<div class="col" style="gap:4px">${Object.entries(byOwner).map(([o, rs]) => `<div><div class="faint" style="font-size:11px;margin:4px 0 2px">${person(o, true)}</div>${rs.map((r, i) => `<div class="row" style="gap:6px;padding:3px 6px;border-radius:6px;${r === cur ? "background:var(--accent-wash)" : ""}">
        <a href="#" data-q="r=${r.id.slice(-6)}" style="color:var(--ink);flex:1">v${r.version}${r === subjectRs[0] ? ` <span class="tag">most recent</span>` : ""}${r.saved_to_lab ? ` <span class="tag accent">◆ in lab</span>` : ""}</a>
        <span title="QC">${st(r.qc.status, "")}</span>
        ${r !== cur ? `<button class="btn sm ${cmpR === r ? "primary" : ""}" data-q="cmp=${cmpR === r ? "" : r.id.slice(-6)}" title="Overlay with the selected result">${cmpR === r ? "comparing" : "compare"}</button>` : `<span class="tag">viewing</span>`}${flag(r)}</div>`).join("")}</div>`).join("")}</div>`}
    <div class="faint" style="font-size:11px;margin-top:6px">${step === "tempgrad" ? "" : `<a href="#" data-act="cmpother">Compare with a result from another ${step === "mut_count" ? "sample" : "group"}…</a>`}</div>
    <hr class="sep"><h3>QC</h3>${st(cur.qc.status)}<table class="t" style="margin-top:6px">${cur.qc.checks.map((c) => `<tr><td>${c.level === "ok" ? st("completed", "") : st("completed_with_warnings", "")}</td><td>${c.name}</td><td class="num">${c.value}${c.warn != null ? ` <span class="faint">(warn ${c.level === "warn" && c.value < c.warn ? "&lt;" : "&lt;"} ${c.warn})</span>` : ""}</td></tr>`).join("") || `<tr><td class="muted">no checks</td></tr>`}</table>
    <hr class="sep"><h3>Settings</h3><table class="t">${Object.entries(cur.settings).flatMap(([k, v]) => typeof v === "object" && !Array.isArray(v) ? Object.entries(v).map(([k2, v2]) => [k2, v2]) : [[k, v]]).map(([k, v]) => `<tr><td class="muted">${k}</td><td class="mono" style="max-width:150px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(Array.isArray(v) ? v.join(", ") : v)}">${esc(Array.isArray(v) ? v.join(", ") : v)}</td></tr>`).join("")}</table>
    <hr class="sep"><h3>Uses</h3><div class="col" style="gap:3px;font-size:12px">${cur.uses.slice(0, 8).map((u) => u.kind === "result" && resById[u.id] ? `<a href="${reviewLink(resById[u.id])}">${resById[u.id].step} · ${esc(subjectName(resById[u.id]))} · ${vlabel(resById[u.id])}</a>` : `<span class="muted">${u.kind} ${u.kind === "sample" ? esc(samples[u.id]?.name) : esc(u.id.slice(0, 16))}</span>`).join("")}${cur.uses.length > 8 ? `<span class="faint">+ ${cur.uses.length - 8} more</span>` : ""}</div>
    <hr class="sep"><h3>Act</h3><div class="col" style="gap:6px">
      <a class="btn" href="#/p/${PROJECT}/run?step=${step}${g ? "&group=" + g.label : ""}&set=${step === "timecourse" ? "min_points:5" : ""}">Re-run with changed settings…</a>
      ${step === "timecourse" ? `<a class="btn" href="#/p/${PROJECT}/run?step=timecourse&group=${g.label}&exclude=${samples[g.sample_ids[6]].name.slice(0, 3)}">Exclude a sample and re-run…</a>` : ""}
      <div class="faint" style="font-size:11px">Makes ${people[state.me].netid} v${subjectRs.filter((r) => r.owner === state.me).length + 1}. Mark with <kbd>P</kbd> <kbd>X</kbd> <kbd>U</kbd>.</div></div>
    <div class="faint" style="font-size:11px;margin-top:14px">CLI: <span class="mono">nerd results show ${cur.id.slice(0, 14)}…</span></div>` : `<div class="faint">No result selected.</div>`;

  return `<div style="display:grid;grid-template-columns:220px minmax(0,1fr) 310px;height:calc(100vh - 48px)">
    <aside class="side">${left}</aside>
    <section style="display:flex;flex-direction:column;min-width:0;overflow:hidden">
      <div style="padding:16px 24px 8px" class="row between"><div><h1>${esc(subj)}</h1><div class="muted">${step}${cur ? ` · ${vlabel(cur)} · ${ago(cur.created_at)}` : ""}${cmpR ? ` · compared with <b>${vlabel(cmpR)}</b> <a href="#" data-q="cmp=">clear</a>` : ""}</div></div>
      ${cur ? `<div class="row">${st(cur.qc.status)}${flag(cur)}</div>` : ""}</div>
      <div class="pane" style="padding-top:8px;flex:1">${main}</div>
      ${film ? `<div class="film">${film}</div>` : ""}
    </section>
    <aside class="side r">${right}</aside></div>`;
}

/* ---------------- 5.7 lab ---------------- */
const otherSaved = [
  { id: "res_ext_smf_tg1", step: "tempgrad", owner: "ppl_smf", version: 2, project: "SMF.03.002", subject: "ZTP_wt · pH7.5_B · DMS · 10–60 °C", construct: "ZTP_wt", buffer: "pH7.5_B", additive: "ZTP 1 mM", probe: "DMS", temps: "10–60", saved: "2024-11-21" },
  { id: "res_ext_jdl_nmr", step: "nmr_kinetic_fit", owner: "ppl_jdl", version: 1, project: "JDL.01.004", subject: "DMS degradation, 25 °C", construct: "–", buffer: "pH6.5_A", additive: "–", probe: "DMS", temps: "25", saved: "2024-11-18" },
];
function viewLab(q) {
  const tab = q.tab || "save";
  const mine = results.filter((r) => r.owner === state.me && r.pick === "picked" && !r.saved_to_lab);
  const tabs = `<div class="seg">${[["save", `Save to lab <span class="tag">${mine.length}</span>`], ["saved", "Saved results"], ["registry", "Registry"]].map(([k, l]) => `<button class="${tab === k ? "on" : ""}" data-q="tab=${k}">${l}</button>`).join("")}</div>`;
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
      <div class="tablewrap"><table class="t"><thead><tr><th></th><th class="sortable">Step</th><th>Subject</th><th>Project</th><th>Construct</th><th>Buffer</th><th>Additive</th><th>T (°C)</th><th>By</th><th>Saved</th><th></th></tr></thead><tbody>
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
    ["Project defaults", [["mut_count.min_depth", "5000", "lab", "built-in 1000"], ["mut_count.n_proc", "16", "project", "lab 8"], ["timecourse.min_points", "6", "project", "built-in 4"], ["timecourse.engine", "python_baseline", "built-in"]]],
    ["Quest (executor)", [["executor.quest.ssh_alias", "quest", "you"], ["executor.quest.account", "p31234", "lab"], ["executor.quest.partition", "short", "you", "lab normal"], ["executor.quest.scratch", "/scratch/ekc/nerd", "you"]]],
  ];
  return `<div class="row between" style="margin-bottom:16px"><div><h1>Settings</h1><div class="muted">The same key can be set at several levels. Each value shows where it comes from; the higher level wins: you › project › lab › built-in.</div></div>
    <div class="row"><button class="btn" data-act="sshtest2">Test Quest</button><span id="sshres2" class="muted"></span></div></div>
    <div class="col">${rows.map(([h, rs]) => `<div class="card" style="padding:0"><div style="padding:10px 16px"><h3 style="margin:0">${h}</h3></div><table class="t"><thead><tr><th style="width:34%">Key</th><th>Value</th><th>From</th><th>Overrides</th><th></th></tr></thead><tbody>
      ${rs.map(([k, v, src, over]) => `<tr><td class="mono">${k}</td><td><input class="input mono" value="${esc(v)}" style="width:280px"></td><td><span class="src ${src === "you" ? "you" : src}">${src === "you" ? "your settings" : src}</span></td><td class="faint">${over || ""}</td><td class="faint" style="font-size:11px">nerd config where ${k}</td></tr>`).join("")}</tbody></table></div>`).join("")}</div>`;
}

/* ---------------- interactions ---------------- */
function toast(html, ms = 4200) {
  const el = document.createElement("div"); el.className = "toast"; el.innerHTML = html; $("#toasts").append(el);
  setTimeout(() => el.remove(), ms);
}
function setPick(r, v) {
  if (!r) return;
  if (r.owner !== state.me) return toast(`<span>🔒</span><div>Only <b>${people[r.owner].netid}</b> can mark this result.</div>`);
  r.pick = v; render();
}
function hideTip() { $("#tip").style.display = "none"; }
document.addEventListener("mouseover", (e) => {
  const t = e.target.closest("[data-tip]"); const tip = $("#tip");
  if (!t) return hideTip();
  tip.innerHTML = t.getAttribute("data-tip"); tip.style.display = "block";
});
document.addEventListener("mousemove", (e) => { const tip = $("#tip"); if (tip.style.display === "block") { tip.style.left = Math.min(e.clientX + 14, innerWidth - 270) + "px"; tip.style.top = e.clientY + 14 + "px"; } });

document.addEventListener("click", (e) => {
  const qEl = e.target.closest("[data-q]");
  if (qEl) { e.preventDefault(); const [k, v] = qEl.dataset.q.split("="); setQ({ [k]: v }); return; }
  const goEl = e.target.closest("[data-go]");
  if (goEl && !e.target.closest("a")) { location.hash = goEl.dataset.go.slice(1); return; }
  const a = e.target.closest("[data-act]"); if (!a) return;
  const act = a.dataset.act, { q } = parse();
  if (act === "theme") { state.theme = state.theme === "light" ? "dark" : "light"; render(); }
  else if (act === "cyclepick") { const r = resById[a.dataset.id] || reviewCurrent; setPick(r, r.pick === "picked" ? "rejected" : r.pick === "rejected" ? null : "picked"); }
  else if (act === "togglebase") { const h = new Set((q.hide || "").split(",").filter(Boolean)); h.has(a.dataset.b) ? h.delete(a.dataset.b) : h.add(a.dataset.b); setQ({ hide: [...h].join(",") }); }
  else if (act === "site") setQ({ site: a.dataset.site });
  else if (act === "togglerun") { e.preventDefault(); runSel.has(a.dataset.l) ? runSel.delete(a.dataset.l) : runSel.add(a.dataset.l); setQ({ group: "", _kept: 1 }); render(); }
  else if (act === "copy") toast(`<span>⧉</span><div>Copied ${a.dataset.what} for this plot.<div class="faint mono" style="font-size:11px">${a.dataset.what === "SQL" ? "SELECT site, base, kobs_per_s FROM v_probe_site_rates WHERE …" : a.dataset.what === "Python" ? "nerd.query(\"SELECT …\").to_pandas()" : "the URL of this view is embedded in the file"}</div></div>`);
  else if (act === "tasks") go(`/p/${PROJECT}/run`, { view: "tasks" });
  else if (act === "quest") toast(`${st("completed", "")}<div><b>Quest reachable</b><br><span class="muted">ssh quest · last checked 1 min ago · 1 task running</span></div>`);
  else if (act === "taskdrawer") { e.preventDefault(); taskDrawer(a.dataset.id); }
  else if (act === "closedrawer") $("#drawer").classList.remove("open");
  else if (act === "submit") {
    const t = { id: "tsk_new" + Date.now(), step: a.dataset.step, owner: state.me, executor: a.dataset.where, state: "queued", scope: [...runSel].join(", "), result_count: 0, message: "", created_at: "2024-11-30T22:29:00Z" };
    tasks.push(t); toast(`${st("queued", "")}<div><b>${t.step}</b> submitted on ${esc(t.scope)}<br><span class="muted">It runs in the background. You'll get a notice when it finishes.</span></div>`);
    render();
    setTimeout(() => { t.state = "running"; render(); }, 1500);
    setTimeout(() => { t.state = "completed"; t.result_count = runSel.size; render(); toast(`${st("completed", "")}<div><b>${t.step} finished</b> on ${esc(t.scope)}<br><a href="#/p/${PROJECT}/review?step=${t.step}&group=${[...runSel][0]}">Review ${t.result_count} result${t.result_count > 1 ? "s" : ""}</a></div>`, 8000); }, 6000);
  }
  else if (act === "savelab") { const mine = results.filter((r) => r.owner === state.me && r.pick === "picked" && !r.saved_to_lab); mine.forEach((r) => (r.saved_to_lab = true)); toast(`${st("completed", "")}<div><b>Saved ${mine.length} results to lab</b><br><span class="muted">with what they use. <a href="#/lab?tab=saved">See them</a></span></div>`); render(); }
  else if (act === "remove") {
    const m = document.createElement("div"); m.className = "modal-bg";
    m.innerHTML = `<div class="modal"><h2>Remove from lab?</h2><p>Other saved results use this one:</p><ul><li>tempgrad · 4U_wt · pH6.5_A · 10–80 °C · ekc v1</li></ul><p class="muted">You can remove it together with the results that use it. This cannot be undone; the working copies in the project stay.</p>
      <div class="row" style="justify-content:flex-end"><button class="btn" data-act="closemodal">Cancel</button><button class="btn danger" data-act="closemodal">Remove with 1 dependent</button></div></div>`;
    document.body.append(m);
  }
  else if (act === "closemodal") a.closest(".modal-bg").remove();
  else if (act === "addreg") { draft.reg_added = true; toast(`${st("completed", "")}<div>Added <b>MgCl2</b> to the lab registry.</div>`); render(); }
  else if (act === "createall") toast(`${st("completed", "")}<div><b>Created ${F.inputs.samples.length} samples and ${groups.length} groups</b><br><a href="#/p/${PROJECT}/run?step=mut_count&filter=notcounted">Count them →</a></div>`, 7000);
  else if (act === "finishsetup") { state.firstRunDone = true; go("/"); }
  else if (act === "resetsetup") { state.firstRunDone = false; }
  else if (act === "sshtest" || act === "sshtest2") {
    const id = act === "sshtest" ? "#sshres" : "#sshres2"; $(id).innerHTML = st("running", "connecting…");
    setTimeout(() => { $(id).innerHTML = act === "sshtest" ? st("failed", "Needs a one-time login") : st("completed", "ok · 0.8 s"); if (act === "sshtest") $("#sshhelp").innerHTML = `<div class="notice warn" style="margin-top:8px">Quest asks for Duo the first time. Open Terminal, run <span class="mono">ssh quest</span>, approve the push, then test again. nerd reuses that connection.</div>`; }, 1100);
  }
  else if (act === "openfolder" || act === "newproject") toast(`<span>📁</span><div>${act === "newproject" ? "Pick an empty folder and give the project a name. You will be its owner." : "Pick a folder that contains <span class=mono>.nerd/</span>."}<br><span class="faint">CLI: nerd project ${act === "newproject" ? "new" : "open"}</span></div>`);
  else if (act === "cmpother") { e.preventDefault(); toast(`<span>⇄</span><div>Opens a picker of ${parse().q.step || "timecourse"} results from any group, person or version.</div>`); }
});
document.addEventListener("change", (e) => {
  const a = e.target.closest("[data-act]"), { q } = parse();
  if (e.target.matches("[data-set]")) { const set = q.set ? Object.fromEntries(q.set.split(",").map((kv) => kv.split(":"))) : {}; set[e.target.dataset.set] = e.target.value; setQ({ set: Object.entries(set).map(([k, v]) => k + ":" + v).join(",") }); return; }
  if (!a) return;
  if (a.dataset.act === "viewas") { state.me = a.value; render(); }
  else if (a.dataset.act === "pick-site") setQ({ site: a.value });
  else if (a.dataset.act === "override") { runOverrides[a.dataset.sid] = a.value; setQ({ uses: Object.keys(runOverrides).length }); }
  else if (a.dataset.act === "exclude") { const ex = new Set((q.exclude || "").split(",").filter(Boolean)); a.checked ? ex.delete(a.dataset.s) : ex.add(a.dataset.s); setQ({ exclude: [...ex].join(",") }); }
  else if (a.dataset.act === "fstep") setQ({ fstep: a.value });
  else if (a.dataset.act === "labsel") { const s = new Set((q.sel || "").split(",").filter(Boolean)); a.checked ? s.add(a.dataset.id) : s.delete(a.dataset.id); setQ({ sel: [...s].join(",") }); }
});
document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, textarea, select, [contenteditable=true]")) return;
  const k = e.key.toLowerCase(), { parts } = parse();
  if (parts[2] === "review" && reviewCurrent) {
    if (k === "p") return setPick(reviewCurrent, "picked");
    if (k === "x") return setPick(reviewCurrent, "rejected");
    if (k === "u") return setPick(reviewCurrent, null);
    if ((k === "arrowright" || k === "arrowleft") && reviewNav?.length) {
      const i = reviewNav.indexOf("#" + location.hash.slice(1).replace(/&site=\d+/, "")) ;
      const cur = reviewNav.findIndex((h) => location.hash.startsWith(h) || h === location.hash);
      const j = Math.max(0, Math.min(reviewNav.length - 1, (cur >= 0 ? cur : i) + (k === "arrowright" ? 1 : -1)));
      e.preventDefault(); location.hash = reviewNav[j].slice(1); return;
    }
  }
  if (k === "/") { e.preventDefault(); toast(`<span>⌕</span><div>Search samples, groups, results, people… <span class="faint">(prototype: not wired)</span></div>`); }
  if (k === "escape") { $("#drawer").classList.remove("open"); document.querySelector(".modal-bg")?.remove(); }
  if (e.key === "?") toast(`<div><b>Keys</b><br><kbd>P</kbd> pick · <kbd>X</kbd> reject · <kbd>U</kbd> unmark<br><kbd>←</kbd> <kbd>→</kbd> previous / next in the filmstrip<br><kbd>/</kbd> search · <kbd>Esc</kbd> close</div>`, 6000);
});

/* the running Quest task finishes after a while: background work reports when done */
setTimeout(() => {
  const t = tasks.find((x) => x.state === "running" && x.id.startsWith("tsk_0193"));
  if (!t) return; t.state = "awaiting"; render();
  toast(`${st("queued", "")}<div><b>mut_count on 70_3</b>: Quest jobs finished, collecting results…</div>`);
  setTimeout(() => { t.state = "completed"; t.result_count = 7; render(); toast(`${st("completed", "")}<div><b>jdl's mut_count finished</b> on 70_3 (re-count)<br><a href="#/p/${PROJECT}/review?group=70_3&step=mut_count">Review 7 results</a></div>`, 8000); }, 3000);
}, 25000);

if (!location.hash) location.hash = "/";
render();
