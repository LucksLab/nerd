/* nerd sample-input helper - frontend.
 *
 * The table is the centre of gravity: everything else (fastq ingest,
 * pattern extraction, bulk fill, the entity wizards) is a way of filling
 * it in. Server state is authoritative -- every mutation returns the whole
 * new state and we re-render from that, so the UI can never drift out of
 * sync with what will actually be written.
 */
const $ = (id) => document.getElementById(id);

let S = null;             // last server state
let table = null;
let tokens = {};
let entitySchema = { fields: {}, lookup_fields: {} };
let queue = [];           // pending unresolved entities
let queueIndex = 0;
let selectedRowUids = new Set();
let databaseEntities = {};
let databaseReactionGroups = [];
let databaseType = "construct";
let selectedDatabaseId = null;
let databaseModeInitialized = false;
let probeSampleTable = null;
let dirtyProbeSampleIds = new Set();
let pendingCreateCellEdits = new Map();
let createCellEditTimer = null;
let createCellEditInFlight = false;
let analysisCatalog = { constructs: [], fmod_runs: [], reaction_groups: [] };
let timecourseSites = [];
let selectedRunIds = [];
let selectedKobsGroupIds = [];
let modificationRateData = null;
let kineticRateData = null;
let timecourseData = null;
let timecourseKineticRateData = null;
let timecourseKineticRateRequest = 0;
let timecourseKineticRateKey = null;
let structureViewer = null;
let structurePredictionRequest = 0;
const structurePredictionCache = new Map();

const SVG_NS = "http://www.w3.org/2000/svg";
const PLOT_COLORS = ["#4338ca", "#0891b2", "#b45309"];

function plotColor(index) {
  if (index < PLOT_COLORS.length) return PLOT_COLORS[index];
  return `hsl(${Math.round((index * 137.508) % 360)} 62% 42%)`;
}

function csvCell(value) {
  if (value === null || value === undefined) return "";
  const text = String(value);
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

function exportCsv(filename, columns, rows) {
  if (!rows.length) return;
  const csv = [columns.join(","), ...rows.map((row) => columns.map((column) => csvCell(row[column])).join(","))].join("\r\n");
  const url = URL.createObjectURL(new Blob(["\uFEFF", csv], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

function exportName(kind, valtype) {
  const safeValtype = String(valtype || "data").replace(/[^a-z0-9_.-]+/gi, "-");
  return `nerd-${kind}-${safeValtype}.csv`;
}

function setExportEnabled(id, enabled) {
  $(id).disabled = !enabled;
}

/* ---------------------------------------------------------------- util */

function toast(msg, kind = "info") {
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), 5000);
}

async function api(path, options = {}) {
  const resp = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.detail || `${resp.status} ${resp.statusText}`);
  return data;
}

async function post(path, body) {
  return api(path, { method: "POST", body: JSON.stringify(body || {}) });
}

window.addEventListener("beforeunload", (event) => {
  if (!dirtyProbeSampleIds.size && !pendingCreateCellEdits.size) return;
  event.preventDefault();
  event.returnValue = "";
});

// Editing inputs in place is not designed for the 0.3 stores yet: `webui edit`
// browses them read-only, like `webui view`, until a later release.
function editingEnabled() {
  return false;
}

function configureMode(mode = "create") {
  const isCreate = mode === "create";
  const isDatabase = mode === "edit" || mode === "view";
  const isAnalyze = mode === "analyze";
  const labels = {
    create: ["sample creation", "create"],
    edit: ["input browser", "read only"],
    view: ["experiment browser", "view only"],
    analyze: ["interactive analysis", "read only"],
  };
  const [subtitle, badge] = labels[mode] || labels.create;
  if (isDatabase && !databaseModeInitialized) {
    databaseType = mode === "edit" ? "probe_sample" : "construct";
    document.querySelectorAll("[data-db-type]").forEach((button) => {
      button.classList.toggle("active", button.dataset.dbType === databaseType);
    });
    databaseModeInitialized = true;
  }
  $("modeLabel").textContent = subtitle;
  $("modeBadge").textContent = badge;
  $("modeBadge").className = `pill ${["view", "analyze", "edit"].includes(mode) ? "pill-idle" : "pill-ok"}`;
  $("readOnlyNotice").classList.toggle("hidden", mode !== "edit");
  document.title = `nerd · ${subtitle}`;
  $("stepBar").classList.toggle("hidden", !isCreate);
  $("createWorkspace").classList.toggle("hidden", !isCreate);
  $("databaseBar").classList.toggle("hidden", !isDatabase);
  $("databaseWorkspace").classList.toggle("hidden", !isDatabase);
  $("analyzeBar").classList.toggle("hidden", !isAnalyze);
  $("analyzeWorkspace").classList.toggle("hidden", !isAnalyze);
  $("labelInput").classList.toggle("hidden", !isCreate);
  $("topShutdownBtn").classList.toggle("hidden", isCreate);
  document.querySelectorAll("section.panel").forEach((panel) => {
    if (!isCreate) panel.classList.remove("open");
  });
}

async function loadDatabaseEntities() {
  const data = await api("/api/database/entities");
  databaseEntities = data.entities || {};
  databaseReactionGroups = data.reaction_groups || [];
  renderDatabaseList();
}

function databaseDisplayName(type, record) {
  if (type === "probe_sample") return record.sample_name || `probe reaction ${record.reaction_id}`;
  if (type === "sequencing_run") return record.run_name || `run ${record.id}`;
  return record.disp_name || record.name || `${type} ${record.id}`;
}

function databaseRecordId(type, record) {
  return type === "probe_sample" ? record.reaction_id : record.id;
}

function probeSpreadsheetMode() {
  return databaseType === "probe_sample" && editingEnabled();
}

function databaseChoiceValues(type, nameField) {
  return (databaseEntities[type] || []).map((record) => record[nameField]).filter(Boolean);
}

function probeSampleColumns() {
  const list = (values) => ({ editor: "list", editorParams: { values, autocomplete: true } });
  return [
    { title: "sequencing_run_name", field: "sequencing_run_name", width: 180, ...list(databaseChoiceValues("sequencing_run", "run_name")) },
    { title: "sample_name", field: "sample_name", width: 250 },
    { title: "fq_source", field: "fq_source", width: 120 },
    { title: "fq_dir", field: "fq_dir", width: 260 },
    { title: "r1_file", field: "r1_file", width: 240 },
    { title: "r2_file", field: "r2_file", width: 240 },
    { title: "reaction_group", field: "reaction_group", width: 170, ...list(databaseReactionGroups.map((group) => group.rg_label).filter(Boolean)) },
    { title: "temperature", field: "temperature", width: 125, hozAlign: "right" },
    { title: "replicate", field: "replicate", width: 100, hozAlign: "right" },
    { title: "reaction_time", field: "reaction_time", width: 130, hozAlign: "right" },
    { title: "probe", field: "probe", width: 110 },
    { title: "probe_concentration", field: "probe_concentration", width: 165, hozAlign: "right" },
    { title: "RT", field: "RT", width: 110 },
    { title: "treated", field: "treated", width: 105, hozAlign: "right", ...list([0, 1, 2]) },
    { title: "buffer", field: "buffer", width: 165, ...list(databaseChoiceValues("buffer", "disp_name")) },
    { title: "construct", field: "construct", width: 165, ...list(databaseChoiceValues("construct", "disp_name")) },
    { title: "done_by", field: "done_by", width: 110 },
    { title: "to_drop", field: "to_drop", width: 100, hozAlign: "right", ...list([0, 1]) },
  ].map((column) => ({ editor: "input", headerSort: false, resizable: "header", ...column }));
}

function updateProbeSpreadsheetDirtyState() {
  const count = dirtyProbeSampleIds.size;
  $("probeDirtyCount").textContent = count
    ? `${count} changed sample${count === 1 ? "" : "s"}`
    : "No unsaved changes";
  $("probeSaveBtn").disabled = !count;
  $("probeDiscardBtn").disabled = !count;
  probeSampleTable?.getRows().forEach((row) => {
    row.getElement().classList.toggle("probe-row-dirty", dirtyProbeSampleIds.has(row.getData().reaction_id));
  });
}

function markProbeSampleDirty(rowOrCell) {
  const row = rowOrCell?.getRow ? rowOrCell.getRow() : rowOrCell;
  const record = row?.getData?.();
  if (record) dirtyProbeSampleIds.add(record.reaction_id);
  updateProbeSpreadsheetDirtyState();
}

function applyProbeSpreadsheetFilter() {
  if (!probeSampleTable) return;
  const query = $("databaseSearch").value.trim().toLowerCase();
  if (!query) probeSampleTable.clearFilter();
  else probeSampleTable.setFilter((record) =>
    Object.values(record).some((value) => String(value ?? "").toLowerCase().includes(query))
  );
}

function renderProbeSampleSpreadsheet() {
  const data = (databaseEntities.probe_sample || []).map((record) => ({ ...record }));
  $("probeSpreadsheetCount").textContent = `${data.length} probe sample${data.length === 1 ? "" : "s"}`;
  if (probeSampleTable && dirtyProbeSampleIds.size) {
    applyProbeSpreadsheetFilter();
    updateProbeSpreadsheetDirtyState();
    return;
  }
  dirtyProbeSampleIds = new Set();
  if (probeSampleTable) {
    probeSampleTable.setColumns(probeSampleColumns());
    probeSampleTable.replaceData(data).then(() => {
      applyProbeSpreadsheetFilter();
      updateProbeSpreadsheetDirtyState();
    });
    return;
  }
  probeSampleTable = new Tabulator("#probeSampleGrid", {
    data,
    index: "reaction_id",
    height: "100%",
    layout: "fitDataFill",
    renderVertical: "virtual",
    history: true,
    placeholder: "No probe samples are in this database.",
    selectableRange: 1,
    selectableRangeClearCells: true,
    editTriggerEvent: "dblclick",
    clipboard: true,
    clipboardCopyStyled: false,
    clipboardCopyConfig: { rowHeaders: false, columnHeaders: false },
    clipboardCopyRowRange: "range",
    clipboardPasteParser: "range",
    clipboardPasteAction: "range",
    rowHeader: {
      resizable: false, frozen: true, width: 44, hozAlign: "center",
      formatter: "rownum", editor: false,
    },
    columns: probeSampleColumns(),
  });
  probeSampleTable.on("cellEdited", markProbeSampleDirty);
  probeSampleTable.on("clipboardPasted", (_text, _rows, rowComponents) => {
    (rowComponents || []).forEach(markProbeSampleDirty);
  });
  probeSampleTable.on("tableBuilt", () => {
    applyProbeSpreadsheetFilter();
    updateProbeSpreadsheetDirtyState();
  });
}

function renderDatabaseList() {
  const spreadsheet = probeSpreadsheetMode();
  $("databaseList").closest(".database-list-pane").classList.toggle("hidden", spreadsheet);
  $("databaseDetail").classList.toggle("hidden", spreadsheet);
  $("probeSampleSpreadsheet").classList.toggle("hidden", !spreadsheet);
  if (spreadsheet) {
    renderProbeSampleSpreadsheet();
    return;
  }
  const list = $("databaseList");
  const query = $("databaseSearch").value.trim().toLowerCase();
  const records = (databaseEntities[databaseType] || []).filter((record) =>
    !query || Object.values(record).some((value) => String(value ?? "").toLowerCase().includes(query))
  );
  list.replaceChildren();
  $("databaseCount").textContent = `${records.length} ${databaseType.replace("_", " ")}${records.length === 1 ? "" : "s"}`;
  records.forEach((record) => {
    const button = document.createElement("button");
    button.className = `database-item${databaseRecordId(databaseType, record) === selectedDatabaseId ? " active" : ""}`;
    const name = document.createElement("b");
    name.textContent = databaseDisplayName(databaseType, record);
    const meta = document.createElement("span");
    meta.textContent = databaseType === "probe_sample"
      ? `${record.reaction_group || "no group"} · ${record.treated == 0 ? "untreated" : record.treated == 1 ? "treated" : record.treated == 2 ? "mixed" : `invalid treated: ${record.treated}`}`
      : `${record.reference_count || 0} reference${record.reference_count === 1 ? "" : "s"}`;
    button.append(name, meta);
    button.onclick = () => showDatabaseRecord(databaseType, record);
    list.appendChild(button);
  });
  if (!records.length) {
    const empty = document.createElement("span");
    empty.className = "hint";
    empty.textContent = "No matching entries.";
    list.appendChild(empty);
  }
}

async function showDatabaseRecord(type, record) {
  databaseType = type;
  selectedDatabaseId = databaseRecordId(type, record);
  renderDatabaseList();
  const detail = $("databaseDetail");
  detail.replaceChildren();

  const title = document.createElement("div");
  title.className = "database-title";
  const heading = document.createElement("h2");
  heading.textContent = databaseDisplayName(type, record);
  const refs = document.createElement("span");
  refs.className = "pill pill-idle";
  refs.textContent = `${record.reference_count || 0} references`;
  title.append(heading, refs);
  detail.appendChild(title);

  if (type === "probe_sample" && editingEnabled()) {
    renderProbeSampleEditor(record);
    return;
  }

  const fields = document.createElement("div");
  fields.className = "database-fields";
  Object.entries(record).filter(([key]) => key !== "reference_count").forEach(([key, value]) => {
    const field = document.createElement("div");
    field.className = "database-field";
    const label = document.createElement("span");
    label.className = "key";
    label.textContent = key;
    const contents = document.createElement("span");
    contents.className = "value";
    contents.textContent = value ?? "";
    field.append(label, contents);
    fields.appendChild(field);
  });
  detail.appendChild(fields);

  if (type !== "construct") return;
  try {
    const data = await api(`/api/constructs/nt_rows?construct_id=${record.id}`);
    renderDatabaseNtRows(record, data.nt_rows || []);
  } catch (e) {
    const error = document.createElement("div");
    error.className = "form-error";
    error.textContent = e.message;
    detail.appendChild(error);
  }
}

function renderProbeSampleEditor(record) {
  const detail = $("databaseDetail");
  const form = document.createElement("form");
  form.className = "database-edit-form form-grid";

  function field(labelText, name, options = {}) {
    const label = document.createElement("label");
    if (options.full) label.className = "full";
    label.textContent = labelText;
    let input;
    if (options.choices) {
      input = document.createElement("select");
      options.choices.forEach((choice) => input.add(new Option(choice.label, choice.value)));
      if (![...input.options].some((option) => String(option.value) === String(record[name]))) {
        input.add(new Option(`Invalid current value: ${record[name]}`, record[name]), 0);
      }
    } else {
      input = document.createElement("input");
      input.type = options.type || "text";
      if (options.step) input.step = options.step;
    }
    input.name = name;
    input.value = record[name] ?? "";
    input.required = options.required !== false;
    label.appendChild(input);
    form.appendChild(label);
  }

  const sequencingRuns = (databaseEntities.sequencing_run || []).map((item) => ({
    value: item.id, label: item.run_name || `run ${item.id}`,
  }));
  const reactionGroups = databaseReactionGroups.map((item) => ({
    value: item.rg_id, label: item.rg_label || `group ${item.rg_id}`,
  }));
  const buffers = (databaseEntities.buffer || []).map((item) => ({
    value: item.id, label: item.disp_name || item.name || `buffer ${item.id}`,
  }));
  const constructs = (databaseEntities.construct || []).map((item) => ({
    value: item.id, label: item.disp_name || item.name || `construct ${item.id}`,
  }));

  field("Sample name", "sample_name", { full: true });
  field("Sequencing run", "seqrun_id", { choices: sequencingRuns });
  field("Reaction group", "rg_id", { choices: reactionGroups });
  field("Construct", "construct_id", { choices: constructs });
  field("Buffer", "buffer_id", { choices: buffers });
  field("Temperature", "temperature", { type: "number", step: "any" });
  field("Replicate", "replicate", { type: "number", step: "1" });
  field("Reaction time", "reaction_time", { type: "number", step: "any" });
  field("Probe", "probe");
  field("Probe concentration", "probe_concentration", { type: "number", step: "any" });
  field("RT protocol", "RT");
  field("Treated", "treated", { choices: [
    { value: 0, label: "0 — untreated" },
    { value: 1, label: "1 — treated" },
    { value: 2, label: "2 — mixed / legacy" },
  ] });
  field("Done by", "done_by");
  field("FASTQ source", "fq_source");
  field("FASTQ folder", "fq_dir", { full: true });
  field("R1 file", "r1_file", { full: true });
  field("R2 file", "r2_file", { full: true });
  field("Drop sample", "to_drop", { choices: [
    { value: 0, label: "0 — keep" }, { value: 1, label: "1 — drop" },
  ] });

  const actions = document.createElement("div");
  actions.className = "panel-actions full";
  const save = document.createElement("button");
  save.type = "submit";
  save.className = "btn btn-primary";
  save.textContent = "Save sample corrections";
  const note = document.createElement("span");
  note.className = "hint";
  note.textContent = "Updates the existing sample and probe reaction; their IDs and analysis results are preserved.";
  actions.append(save, note);
  form.appendChild(actions);

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    save.disabled = true;
    const payload = { reaction_id: record.reaction_id, sample_id: record.sample_id };
    new FormData(form).forEach((value, key) => { payload[key] = value; });
    ["seqrun_id", "rg_id", "construct_id", "buffer_id", "replicate", "treated", "to_drop"].forEach((key) => {
      payload[key] = Number(payload[key]);
    });
    ["temperature", "reaction_time", "probe_concentration"].forEach((key) => {
      payload[key] = Number(payload[key]);
    });
    try {
      const data = await api("/api/database/probe-samples", {
        method: "PATCH", body: JSON.stringify(payload),
      });
      toast(`${data.changed} field${data.changed === 1 ? "" : "s"} updated.`, "ok");
      if (!data.audit_logged) toast("Saved, but the maintenance log could not be written.", "info");
      await loadDatabaseEntities();
      const saved = (databaseEntities.probe_sample || []).find(
        (item) => item.reaction_id === record.reaction_id
      );
      if (saved) showDatabaseRecord("probe_sample", saved);
    } catch (e) {
      toast(e.message, "err");
    } finally {
      save.disabled = false;
    }
  });
  detail.appendChild(form);
}

function renderDatabaseNtRows(record, rows) {
  const detail = $("databaseDetail");
  const head = document.createElement("div");
  head.className = "database-nt-head";
  const title = document.createElement("h3");
  title.textContent = `Nucleotide annotations · ${rows.length} positions`;
  head.appendChild(title);
  detail.appendChild(head);

  const wrap = document.createElement("div");
  wrap.className = "nt-grid-wrap";
  const grid = document.createElement("table");
  grid.innerHTML = "<thead><tr><th>site</th><th>base</th><th>base region</th></tr></thead>";
  const body = document.createElement("tbody");
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    [row.site, row.base].forEach((value) => {
      const td = document.createElement("td");
      td.className = "readonly-cell";
      td.textContent = value;
      tr.appendChild(td);
    });
    const regionCell = document.createElement("td");
    if (editingEnabled()) {
      const select = document.createElement("select");
      select.className = "region-select";
      ["0", "1", "2"].forEach((region) => select.add(new Option(region, region)));
      select.value = String(row.base_region);
      select.onchange = () => { row.base_region = select.value; };
      regionCell.appendChild(select);
    } else {
      regionCell.className = "readonly-cell";
      regionCell.textContent = row.base_region;
    }
    tr.appendChild(regionCell);
    body.appendChild(tr);
  });
  grid.appendChild(body);
  wrap.appendChild(grid);
  detail.appendChild(wrap);

  if (editingEnabled()) {
    const actions = document.createElement("div");
    actions.className = "panel-actions";
    const save = document.createElement("button");
    save.className = "btn btn-primary";
    save.textContent = "Save region corrections";
    const note = document.createElement("span");
    note.className = "hint";
    note.textContent = "Sites, bases, construct identity, and nucleotide IDs are preserved.";
    save.onclick = async () => {
      save.disabled = true;
      try {
        const data = await api("/api/database/constructs/base-regions", {
          method: "PATCH",
          body: JSON.stringify({
            construct_id: record.id,
            rows: rows.map((row) => ({ site: row.site, base_region: row.base_region })),
          }),
        });
        toast(`${data.changed} region label${data.changed === 1 ? "" : "s"} updated.`, "ok");
        if (!data.audit_logged) toast("Saved, but the maintenance log could not be written.", "info");
        renderDatabaseNtRowsInPlace(record, data.nt_rows || rows);
      } catch (e) {
        toast(e.message, "err");
      } finally {
        save.disabled = false;
      }
    };
    actions.append(save, note);
    detail.appendChild(actions);
  }
}

function renderDatabaseNtRowsInPlace(record, rows) {
  showDatabaseRecord("construct", record);
}

document.querySelectorAll("[data-db-type]").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll("[data-db-type]").forEach((item) => item.classList.remove("active"));
    button.classList.add("active");
    databaseType = button.dataset.dbType;
    selectedDatabaseId = null;
    $("databaseDetail").innerHTML = '<div class="database-empty">Select an entry to inspect it.</div>';
    renderDatabaseList();
  });
});
$("databaseSearch").addEventListener("input", () => {
  if (probeSpreadsheetMode()) applyProbeSpreadsheetFilter();
  else renderDatabaseList();
});

function findDatabaseId(records, idField, nameField, value, label) {
  const match = records.find((record) =>
    String(record[nameField] ?? "").toLowerCase() === String(value ?? "").trim().toLowerCase()
  );
  if (!match) throw new Error(`${label} “${value}” is not in the database.`);
  return Number(match[idField]);
}

function probeSamplePayload(record) {
  const payload = { ...record };
  payload.seqrun_id = findDatabaseId(
    databaseEntities.sequencing_run || [], "id", "run_name",
    record.sequencing_run_name, "Sequencing run",
  );
  payload.rg_id = findDatabaseId(
    databaseReactionGroups, "rg_id", "rg_label", record.reaction_group, "Reaction group",
  );
  payload.buffer_id = findDatabaseId(
    databaseEntities.buffer || [], "id", "disp_name", record.buffer, "Buffer",
  );
  payload.construct_id = findDatabaseId(
    databaseEntities.construct || [], "id", "disp_name", record.construct, "Construct",
  );
  ["replicate", "treated", "to_drop", "temperature", "reaction_time", "probe_concentration"].forEach((key) => {
    const value = Number(payload[key]);
    if (!Number.isFinite(value)) throw new Error(`${key} must be numeric for ${record.sample_name}.`);
    payload[key] = value;
  });
  return payload;
}

$("probeFillDownBtn").addEventListener("click", () => {
  const range = probeSampleTable?.getRanges()?.[0];
  const rows = range?.getStructuredCells?.() || [];
  if (rows.length < 2) return toast("Select at least two rows to fill down.", "err");
  rows.slice(1).forEach((cells) => cells.forEach((cell, columnIndex) => {
    const source = rows[0][columnIndex];
    if (source && cell.getColumn().getDefinition().editor !== false) {
      cell.setValue(source.getValue());
    }
  }));
});

$("probeUndoBtn").addEventListener("click", () => probeSampleTable?.undo());
$("probeRedoBtn").addEventListener("click", () => probeSampleTable?.redo());

$("probeDiscardBtn").addEventListener("click", () => {
  dirtyProbeSampleIds = new Set();
  probeSampleTable.replaceData((databaseEntities.probe_sample || []).map((record) => ({ ...record })))
    .then(() => {
      applyProbeSpreadsheetFilter();
      updateProbeSpreadsheetDirtyState();
    });
});

$("probeSaveBtn").addEventListener("click", async () => {
  const changed = probeSampleTable.getData().filter((record) =>
    dirtyProbeSampleIds.has(record.reaction_id)
  );
  if (!changed.length) return;
  const button = $("probeSaveBtn");
  button.disabled = true;
  try {
    const result = await api("/api/database/probe-samples/bulk", {
      method: "PATCH",
      body: JSON.stringify({ records: changed.map(probeSamplePayload) }),
    });
    toast(
      `Saved ${result.changed_records} sample${result.changed_records === 1 ? "" : "s"} (${result.changed_fields} fields).`,
      "ok",
    );
    if (!result.audit_logged) toast("Saved, but the maintenance log could not be written.", "info");
    dirtyProbeSampleIds = new Set();
    await loadDatabaseEntities();
  } catch (e) {
    toast(e.message, "err");
    button.disabled = false;
  }
});

$("topShutdownBtn").addEventListener("click", async () => {
  try {
    await post("/api/shutdown", {});
    $("topShutdownBtn").disabled = true;
    $("topShutdownBtn").textContent = "Closed — return to the terminal";
  } catch (e) { toast(e.message, "err"); }
});

/* ---------------------------------------------------------------- analysis */

function orderedValtypes(values) {
  const preferred = ["modrate", "GAmodrate"];
  return [...new Set(values || [])].sort((a, b) => {
    const ai = preferred.indexOf(a);
    const bi = preferred.indexOf(b);
    if (ai >= 0 || bi >= 0) return (ai < 0 ? 99 : ai) - (bi < 0 ? 99 : bi);
    return a.localeCompare(b);
  });
}

function setSelectOptions(select, values, selected = null, placeholder = null) {
  const previous = selected ?? select.value;
  select.replaceChildren();
  if (placeholder !== null) select.add(new Option(placeholder, ""));
  values.forEach((value) => select.add(new Option(value.label ?? value, value.value ?? value)));
  if ([...select.options].some((option) => option.value === String(previous))) {
    select.value = String(previous);
  }
}

function fmtValue(value, digits = 3) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toLocaleString(undefined, { maximumFractionDigits: digits }) : "—";
}

function analysisBaseIsVisible(row) {
  return !$("acOnlyToggle").checked || ["A", "C"].includes(String(row.base || "").toUpperCase());
}

function runConditions(run) {
  const parts = [run.construct_name, run.buffer_name];
  if (run.temperature !== null) parts.push(`${fmtValue(run.temperature)}°C`);
  if (run.replicate !== null) parts.push(`rep ${run.replicate}`);
  parts.push(Number(run.treated) === 0 ? "control" : `${fmtValue(run.reaction_time)} s`);
  if (run.probe) parts.push(`${run.probe}${run.probe_concentration !== null ? ` ${fmtValue(run.probe_concentration)}` : ""}`);
  return parts.filter(Boolean).join(" · ");
}

function groupLabel(group) {
  const parts = [group.rg_label || `group ${group.rg_id}`, group.construct_name, group.buffer_name];
  if (group.temperature !== null) parts.push(`${group.temperature}°C`);
  if (group.replicate !== null) parts.push(`rep ${group.replicate}`);
  if (group.probe) parts.push(group.probe);
  return parts.filter(Boolean).join(" · ");
}

async function loadAnalysisCatalog() {
  analysisCatalog = await api("/api/analyze/catalog");
  renderStructureConstructChoices();
  renderFmodRunChoices();
  renderKobsGroupChoices();
  const groups = analysisCatalog.reaction_groups || [];
  setSelectOptions(
    $("reactionGroupSelect"),
    groups.map((group) => ({ value: group.rg_id, label: groupLabel(group) })),
    $("reactionGroupSelect").value,
    groups.length ? "Choose a reaction group…" : "No reaction groups with data",
  );
  if (groups.length && !$("reactionGroupSelect").value) $("reactionGroupSelect").value = String(groups[0].rg_id);
  if (groups.length) await selectReactionGroup();
}

function ensureStructureViewer() {
  if (structureViewer) return structureViewer;
  if (typeof RFviewJS !== "function") {
    throw new Error("RFviewJS could not be loaded.");
  }
  structureViewer = new RFviewJS($("rfviewHost"), {
    toolbarPosition: "top",
    statusBar: true,
    canvasDrop: false,
    showColors: false,
    buttons: {
      upload: false,
      rfam: false,
      cleanOne: false,
      cleanAll: false,
      manualInput: false,
      colorMap: false,
      pairAnnotations: false,
    },
  });
  return structureViewer;
}

function selectedStructureConstruct() {
  const constructId = Number($("structureConstruct").value);
  return (analysisCatalog.constructs || []).find((construct) => construct.construct_id === constructId);
}

function activeAnalysisView() {
  return document.querySelector("[data-analysis-view].active")?.dataset.analysisView || "modrateView";
}

function syncStructureConstruct(constructId) {
  const normalizedId = Number(constructId);
  if (!normalizedId || selectedStructureConstruct()?.construct_id === normalizedId) return;
  if (!(analysisCatalog.constructs || []).some((construct) => construct.construct_id === normalizedId)) return;
  $("structureConstruct").value = String(normalizedId);
  updateStructureSequence();
}

function syncStructureConstructFromItems(items) {
  const constructIds = [...new Set(items.map((item) => Number(item?.construct_id)).filter(Boolean))];
  if (constructIds.length === 1) syncStructureConstruct(constructIds[0]);
}

function renderStructureConstructChoices() {
  const select = $("structureConstruct");
  const constructs = analysisCatalog.constructs || [];
  setSelectOptions(
    select,
    constructs.map((construct) => ({ value: construct.construct_id, label: construct.disp_name })),
    select.value,
    constructs.length ? "Choose a construct…" : "No constructs in this experiment",
  );
  select.disabled = !constructs.length;
  if (constructs.length && !select.value) select.value = String(constructs[0].construct_id);
  updateStructureSequence();
}

function updateStructureSequence() {
  const requestId = ++structurePredictionRequest;
  const construct = selectedStructureConstruct();
  const sequence = String(construct?.sequence || "").replace(/\s/g, "");
  $("structureSequence").textContent = sequence || "Choose a construct to view its sequence.";
  $("structureSequenceLength").textContent = sequence ? `${sequence.length} nt` : "";
  $("structureDotBracket").value = "";
  $("structureDotBracket").dataset.custom = "false";
  $("structureDotBracket").placeholder = sequence ? ".".repeat(Math.min(sequence.length, 60)) : "(((...)))";
  $("renderStructureBtn").disabled = !sequence;
  $("predictMfeBtn").disabled = !sequence;
  $("structurePredictionStatus").textContent = sequence ? "Loading ViennaRNA MFE…" : "";
  $("structurePrototypeError").textContent = "";
  $("structureSetupSummary").textContent = construct
    ? `${construct.disp_name} · ${sequence.length} nt`
    : "Choose a construct and enter a structure";
  $("structureSetup").open = true;
  structureViewer?.clear();
  refreshStructureColorSources();
  if (construct && sequence) loadMfeStructure(construct, requestId);
}

async function loadMfeStructure(construct = selectedStructureConstruct(), requestId = ++structurePredictionRequest) {
  if (!construct) return;
  const field = $("structureDotBracket");
  const button = $("predictMfeBtn");
  const status = $("structurePredictionStatus");
  const error = $("structurePrototypeError");
  button.disabled = true;
  status.textContent = "Loading ViennaRNA MFE…";
  error.textContent = "";
  try {
    let prediction = structurePredictionCache.get(construct.construct_id);
    if (!prediction) {
      prediction = await api(`/api/analyze/structures/${construct.construct_id}/mfe`);
      structurePredictionCache.set(construct.construct_id, prediction);
    }
    if (requestId !== structurePredictionRequest || selectedStructureConstruct()?.construct_id !== construct.construct_id) return;
    field.value = prediction.structure;
    field.dataset.custom = "false";
    field.dataset.energy = String(prediction.energy_kcal_mol);
    status.textContent = `ViennaRNA MFE · ${Number(prediction.energy_kcal_mol).toFixed(2)} kcal/mol`;
    renderStructurePrototype(false);
  } catch (exception) {
    if (requestId !== structurePredictionRequest) return;
    status.textContent = "MFE unavailable; enter a dot-bracket structure to continue.";
    error.textContent = exception.message;
    $("structureSetup").open = true;
  } finally {
    if (requestId === structurePredictionRequest) button.disabled = false;
  }
}

function structureColorSources() {
  const construct = selectedStructureConstruct();
  const sources = [{ value: "none", label: "None" }];
  if (!construct) return sources;
  const view = activeAnalysisView();
  if (view === "modrateView" && modificationRateData) {
    selectedRunIds.forEach((runId) => {
      const run = analysisCatalog.fmod_runs.find((item) => item.fmod_run_id === runId);
      if (run?.construct_id !== construct.construct_id) return;
      sources.push({
        value: `raw:${runId}`,
        label: `Raw reactivities · ${run.sample_name} · ${modificationRateData.valtype}`,
      });
    });
  }
  if (view === "kobsView" && kineticRateData) {
    const logged = $("logKobsToggle").checked;
    selectedKobsGroupIds.forEach((groupId) => {
      const group = analysisCatalog.reaction_groups.find((item) => item.rg_id === groupId);
      if (Number(group?.construct_count) !== 1 || group?.construct_id !== construct.construct_id) return;
      sources.push({
        value: `kobs:${groupId}`,
        label: `Fitted rates · ${group.rg_label || `group ${groupId}`} · ${logged ? "−ln(k_obs)" : "k_obs"}`,
      });
    });
  }
  const timecourseRateKey = `${Number($("reactionGroupSelect").value)}:${$("timecourseValtype").value}`;
  if (view === "timecourseView"
      && timecourseKineticRateKey === timecourseRateKey
      && (timecourseKineticRateData?.values || []).length) {
    const groupId = Number($("reactionGroupSelect").value);
    const group = analysisCatalog.reaction_groups.find((item) => item.rg_id === groupId);
    if (Number(group?.construct_count) === 1 && Number(group?.construct_id) === construct.construct_id) {
      sources.push({
        value: `timefit:${groupId}`,
        label: `Fitted rates · ${group.rg_label || `group ${groupId}`} · −ln(k_obs)`,
      });
    }
  }
  return sources;
}

function refreshStructureColorSources() {
  const select = $("structureColorSource");
  const view = activeAnalysisView();
  const headings = {
    modrateView: "Color by Raw reactivities",
    kobsView: "Color by Fitted rates",
    timecourseView: "Color by Fitted rates",
  };
  $("structureColorHeading").textContent = headings[view] || "Color by selected data";
  const sources = structureColorSources();
  setSelectOptions(select, sources, select.value);
  select.disabled = sources.length === 1;
  if (![...select.options].some((option) => option.value === select.value)) select.value = "none";
  const emptyMessages = {
    modrateView: "Select raw-reactivity runs for this construct to enable coloring.",
    kobsView: "Select fitted-rate groups for this construct to enable coloring.",
    timecourseView: "Choose a time-course group with stored fitted rates.",
  };
  $("structureColorStatus").textContent = sources.length === 1
    ? emptyMessages[view]
    : "Choose one selected data series; missing positions remain gray.";
}

function structureColorBounds(values) {
  const finite = values.filter((value) => Number.isFinite(value));
  if (!finite.length) throw new Error("The selected data does not contain finite values.");
  let autoMin = Math.min(...finite);
  let autoMax = Math.max(...finite);
  if (autoMin === autoMax) {
    const padding = Math.max(Math.abs(autoMin) * .05, .01);
    autoMin -= padding;
    autoMax += padding;
  }
  const minText = $("structureColorMin").value.trim();
  const maxText = $("structureColorMax").value.trim();
  const min = minText === "" ? autoMin : Number(minText);
  const max = maxText === "" ? autoMax : Number(maxText);
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    throw new Error("Color scale bounds must be finite numbers.");
  }
  if (min >= max) throw new Error("Color scale minimum must be less than its maximum.");
  $("structureColorMin").placeholder = `min: ${fmtValue(autoMin, 4)}`;
  $("structureColorMax").placeholder = `max: ${fmtValue(autoMax, 4)}`;
  return { min, max };
}

function continuousStructureColorMap(values, title) {
  const { min, max } = structureColorBounds(values);
  return {
    type: "gradient",
    min,
    max,
    nanColor: "#9ca3af",
    title,
    stops: [
      { value: min, color: "#2563eb" },
      { value: min + (max - min) / 2, color: "#facc15" },
      { value: max, color: "#dc2626" },
    ],
  };
}

function shapeStructureColorMap(values, title) {
  const { min, max } = structureColorBounds(values);
  const range = max - min;
  return {
    type: "discrete",
    min,
    max,
    nanColor: "#9ca3af",
    title,
    stops: [
      { value: min + range * .3, color: "#111827" },
      { value: min + range * .7, color: "#f5c518" },
      { value: max, color: "#cc0000" },
    ],
  };
}

function selectedStructureColorData(construct) {
  const source = $("structureColorSource").value || "none";
  if (source === "none") return { values: null, colorMap: null, measured: 0, label: "No color" };
  const [kind, idText] = source.split(":");
  const sourceId = Number(idText);
  let rows = [];
  let valueField;
  let valueTransform = (value) => value;
  let label;
  if (kind === "raw") {
    rows = (modificationRateData?.values || []).filter((row) => row.fmod_run_id === sourceId);
    valueField = "fmod_val";
    const run = analysisCatalog.fmod_runs.find((item) => item.fmod_run_id === sourceId);
    label = `${run?.sample_name || `run ${sourceId}`} · ${modificationRateData?.valtype || "reactivity"}`;
  } else if (kind === "kobs" || kind === "timefit") {
    const rateData = kind === "timefit" ? timecourseKineticRateData : kineticRateData;
    rows = (rateData?.values || []).filter((row) => row.rg_id === sourceId);
    const logged = kind === "timefit" || $("logKobsToggle").checked;
    valueField = logged ? "log_kobs" : "kobs";
    if (logged) valueTransform = (value) => -value;
    const group = analysisCatalog.reaction_groups.find((item) => item.rg_id === sourceId);
    label = `${group?.rg_label || `group ${sourceId}`} · ${logged ? "−ln(k_obs)" : "k_obs"}`;
  }
  rows = rows.filter(analysisBaseIsVisible);
  if (!rows.length) throw new Error("The selected coloring data is no longer available.");
  if ((construct.nucleotide_ids || []).length !== String(construct.sequence || "").replace(/\s/g, "").length) {
    throw new Error("This construct does not have one ordered nucleotide record per sequence position.");
  }
  const byNucleotide = new Map(rows.map((row) => [
    Number(row.nt_id),
    valueTransform(Number(row[valueField])),
  ]));
  const values = construct.nucleotide_ids.map((ntId) => {
    const value = byNucleotide.get(Number(ntId));
    return Number.isFinite(value) ? value : null;
  });
  const measured = values.filter((value) => value !== null).length;
  if (!measured) throw new Error("No values from that data series map to this construct.");
  return {
    values,
    measured,
    label,
    colorMap: kind === "raw" ? shapeStructureColorMap(values, label) : continuousStructureColorMap(values, label),
  };
}

function dotBracketError(structure) {
  if (!/^[().\[\]{}<>]+$/.test(structure)) {
    return "Use only dot-bracket characters: . ( ) [ ] { } < >";
  }
  const opens = { "(": ")", "[": "]", "{": "}", "<": ">" };
  const closes = new Set(Object.values(opens));
  const stacks = { "(": [], "[": [], "{": [], "<": [] };
  for (let index = 0; index < structure.length; index += 1) {
    const char = structure[index];
    if (opens[char]) stacks[char].push(index);
    if (closes.has(char)) {
      const open = Object.keys(opens).find((candidate) => opens[candidate] === char);
      if (!stacks[open].length) return `Unmatched ${char} at position ${index + 1}.`;
      stacks[open].pop();
    }
  }
  const unmatched = Object.entries(stacks).find(([, positions]) => positions.length);
  return unmatched ? `Unmatched ${unmatched[0]} at position ${unmatched[1].at(-1) + 1}.` : null;
}

function renderStructurePrototype(collapseSetup = true) {
  const construct = selectedStructureConstruct();
  const sequence = String(construct?.sequence || "").replace(/\s/g, "").toUpperCase().replaceAll("T", "U");
  const structure = $("structureDotBracket").value.replace(/\s/g, "");
  const error = $("structurePrototypeError");
  error.textContent = "";
  if (!construct) {
    error.textContent = "Choose a construct.";
    return;
  }
  if (!structure) {
    error.textContent = "Enter a dot-bracket structure.";
    return;
  }
  if (structure.length !== sequence.length) {
    error.textContent = `Length mismatch: ${structure.length} structure characters for a ${sequence.length}-nt sequence.`;
    return;
  }
  const validationError = dotBracketError(structure);
  if (validationError) {
    error.textContent = validationError;
    return;
  }
  try {
    const colorData = selectedStructureColorData(construct);
    const viewer = ensureStructureViewer();
    viewer.load({
      id: construct.disp_name,
      label: construct.disp_name,
      sequence,
      structure,
      values: colorData.values || undefined,
      colorMap: colorData.colorMap || undefined,
    });
    viewer.setShowColors(!!colorData.values);
    $("structureColorStatus").textContent = colorData.values
      ? `${colorData.label} · ${colorData.measured}/${sequence.length} positions · scale ${fmtValue(colorData.colorMap.min, 4)}–${fmtValue(colorData.colorMap.max, 4)}`
      : "No data coloring.";
    $("structureSetupSummary").textContent = `${construct.disp_name} · ${sequence.length} nt · rendered`;
    if (collapseSetup) $("structureSetup").open = false;
  } catch (exception) {
    error.textContent = exception.message;
    $("structureSetup").open = true;
  }
}

$("structureConstruct").addEventListener("change", updateStructureSequence);
$("renderStructureBtn").addEventListener("click", renderStructurePrototype);
$("predictMfeBtn").addEventListener("click", () => loadMfeStructure());
$("structureDotBracket").addEventListener("input", () => {
  structurePredictionRequest += 1;
  $("structureDotBracket").dataset.custom = "true";
  $("predictMfeBtn").disabled = !selectedStructureConstruct();
  $("structurePredictionStatus").textContent = "Custom dot-bracket structure";
});
$("structureDotBracket").addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter") renderStructurePrototype();
});
$("structureColorSource").addEventListener("change", () => {
  if (structureViewer && $("structureDotBracket").value.trim()) renderStructurePrototype(false);
});
[$("structureColorMin"), $("structureColorMax")].forEach((input) => {
  input.addEventListener("change", () => {
    if (structureViewer && $("structureColorSource").value !== "none") renderStructurePrototype(false);
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && structureViewer && $("structureColorSource").value !== "none") {
      renderStructurePrototype(false);
    }
  });
});
$("structureColorAutoBtn").addEventListener("click", () => {
  $("structureColorMin").value = "";
  $("structureColorMax").value = "";
  if (structureViewer && $("structureColorSource").value !== "none") renderStructurePrototype(false);
});

function renderFmodRunChoices() {
  const list = $("fmodRunChoices");
  const runs = analysisCatalog.fmod_runs || [];
  selectedRunIds = selectedRunIds.filter((id) => runs.some((run) => run.fmod_run_id === id));
  list.replaceChildren();
  if (!runs.length) {
    const empty = document.createElement("span");
    empty.className = "hint";
    empty.textContent = "No ShapeMapper modification-rate runs found.";
    list.appendChild(empty);
  }
  runs.forEach((run) => {
    const item = document.createElement("label");
    item.className = `selection-item${selectedRunIds.includes(run.fmod_run_id) ? " selected" : ""}`;
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = selectedRunIds.includes(run.fmod_run_id);
    input.addEventListener("change", () => {
      selectedRunIds = input.checked
        ? [...selectedRunIds, run.fmod_run_id]
        : selectedRunIds.filter((id) => id !== run.fmod_run_id);
      syncStructureConstructFromItems(selectedRunIds.map((id) =>
        analysisCatalog.fmod_runs.find((item) => item.fmod_run_id === id)
      ).filter(Boolean));
      renderFmodRunChoices();
      updateModrateValtypes();
    });
    const content = document.createElement("span");
    content.className = "selection-item-main";
    const name = document.createElement("b");
    name.textContent = run.sample_name;
    const meta = document.createElement("span");
    meta.className = "selection-item-meta";
    meta.textContent = runConditions(run);
    const provenance = document.createElement("span");
    provenance.className = "selection-item-provenance";
    provenance.textContent = `run ${run.fmod_run_id} · ${run.software_name}${run.software_version ? ` ${run.software_version}` : ""} · ${(run.valtypes || []).join(", ")}`;
    content.append(name, meta, provenance);
    item.append(input, content);
    list.appendChild(item);
  });
  $("runSelectionCount").textContent = selectedRunIds.length ? `${selectedRunIds.length} selected` : "Choose runs";
}

function updateModrateValtypes() {
  const select = $("modrateValtype");
  const selectedRuns = selectedRunIds.map((id) =>
    analysisCatalog.fmod_runs.find((run) => run.fmod_run_id === id)
  ).filter(Boolean);
  let common = [];
  if (selectedRuns.length) {
    common = selectedRuns[0].valtypes.filter((value) =>
      selectedRuns.every((run) => run.valtypes.includes(value))
    );
  }
  common = orderedValtypes(common);
  setSelectOptions(select, common);
  select.disabled = !common.length;
  if (common.length && !select.value) select.value = common[0];
  loadModificationRates();
}

async function loadModificationRates() {
  const valtype = $("modrateValtype").value;
  if (!selectedRunIds.length || !valtype) {
    modificationRateData = null;
    refreshStructureColorSources();
    setExportEnabled("exportModrateBtn", false);
    $("modrateEmpty").classList.remove("hidden");
    $("modratePlotScroll").classList.add("hidden");
    return;
  }
  modificationRateData = null;
  refreshStructureColorSources();
  const query = new URLSearchParams({ valtype });
  selectedRunIds.forEach((id) => query.append("run_id", id));
  setExportEnabled("exportModrateBtn", false);
  try {
    modificationRateData = await api(`/api/analyze/modification-rates?${query}`);
    renderModificationRatePlot(modificationRateData);
    refreshStructureColorSources();
  } catch (e) {
    modificationRateData = null;
    refreshStructureColorSources();
    toast(e.message, "err");
  }
}

function svgElement(name, attrs = {}) {
  const element = document.createElementNS(SVG_NS, name);
  Object.entries(attrs).forEach(([key, value]) => element.setAttribute(key, value));
  return element;
}

function svgText(parent, text, x, y, className, attrs = {}) {
  const node = svgElement("text", { x, y, class: className, ...attrs });
  node.textContent = text;
  parent.appendChild(node);
  return node;
}

function addSvgTitle(element, text) {
  const title = svgElement("title");
  title.textContent = text;
  element.appendChild(title);
}

function renderLegend(container, items) {
  const legend = document.createElement("div");
  legend.className = "plot-legend";
  items.forEach((item) => {
    const entry = document.createElement("span");
    entry.className = "plot-legend-item";
    const swatch = document.createElement("i");
    swatch.className = "plot-legend-swatch";
    swatch.style.background = item.color;
    entry.append(swatch, document.createTextNode(item.label));
    legend.appendChild(entry);
  });
  container.appendChild(legend);
}

function renderModificationRatePlot(data) {
  const values = (data?.values || []).filter(analysisBaseIsVisible);
  const plot = $("modratePlot");
  plot.replaceChildren();
  if (!values.length) {
    setExportEnabled("exportModrateBtn", false);
    $("modrateEmpty").textContent = $("acOnlyToggle").checked
      ? "No A/C values matched the selected runs and data type."
      : "No values matched the selected runs and data type.";
    $("modrateEmpty").classList.remove("hidden");
    $("modratePlotScroll").classList.add("hidden");
    return;
  }
  $("modrateEmpty").classList.add("hidden");
  $("modratePlotScroll").classList.remove("hidden");
  setExportEnabled("exportModrateBtn", true);
  const siteMap = new Map();
  values.forEach((row) => siteMap.set(row.site_base, row));
  const sites = [...siteMap.values()].sort((a, b) => Number(a.site) - Number(b.site) || a.nt_id - b.nt_id);
  const runs = selectedRunIds.map((id) => analysisCatalog.fmod_runs.find((run) => run.fmod_run_id === id));
  const width = Math.max(850, 100 + sites.length * Math.max(20, runs.length * 10));
  const height = 420;
  const margin = { top: 30, right: 25, bottom: 95, left: 65 };
  const innerWidth = width - margin.left - margin.right;
  const innerHeight = height - margin.top - margin.bottom;
  const numbers = values.map((row) => Number(row.fmod_val));
  const yMin = Math.min(0, ...numbers);
  const yMax = Math.max(0.01, ...numbers);
  const pad = Math.max((yMax - yMin) * .08, .005);
  const lo = yMin < 0 ? yMin - pad : 0;
  const hi = yMax + pad;
  const y = (value) => margin.top + innerHeight - ((value - lo) / (hi - lo)) * innerHeight;
  const groupWidth = innerWidth / sites.length;
  const barWidth = Math.min(18, groupWidth * .82 / runs.length);
  const svg = svgElement("svg", { width, height, class: "plot-svg", role: "img", "aria-label": "Modification rate bar plot" });
  for (let tick = 0; tick <= 5; tick += 1) {
    const value = lo + (hi - lo) * tick / 5;
    const py = y(value);
    svg.appendChild(svgElement("line", { x1: margin.left, x2: width - margin.right, y1: py, y2: py, class: "plot-grid" }));
    svgText(svg, fmtValue(value), margin.left - 8, py + 4, "plot-label", { "text-anchor": "end" });
  }
  const zeroY = y(0);
  svg.appendChild(svgElement("line", { x1: margin.left, x2: width - margin.right, y1: zeroY, y2: zeroY, class: "plot-axis" }));
  sites.forEach((site, siteIndex) => {
    const center = margin.left + groupWidth * (siteIndex + .5);
    runs.forEach((run, runIndex) => {
      const row = values.find((value) => value.site_base === site.site_base && value.fmod_run_id === run.fmod_run_id);
      if (!row) return;
      const value = Number(row.fmod_val);
      const py = y(Math.max(value, 0));
      const bottom = y(Math.min(value, 0));
      const x = center - runs.length * barWidth / 2 + runIndex * barWidth;
      const rect = svgElement("rect", {
        x, y: Math.min(py, bottom), width: Math.max(1, barWidth - 1), height: Math.max(1, Math.abs(bottom - py)),
        fill: plotColor(runIndex), opacity: row.outlier ? .55 : .82,
      });
      addSvgTitle(rect, `${run.sample_name}\n${row.site_base} · ${data.valtype}: ${fmtValue(value, 6)}\nread depth: ${row.read_depth}${row.outlier ? "\noutlier" : ""}`);
      svg.appendChild(rect);
    });
    const label = svgText(svg, site.site_base, center, height - margin.bottom + 16, "plot-label", { "text-anchor": "end" });
    label.setAttribute("transform", `rotate(-30 ${center} ${height - margin.bottom + 16})`);
  });
  svgText(svg, data.valtype, 16, margin.top + innerHeight / 2, "plot-label", { "text-anchor": "middle", transform: `rotate(-90 16 ${margin.top + innerHeight / 2})` });
  plot.appendChild(svg);
  renderLegend(plot, runs.map((run, index) => ({ label: run.sample_name, color: plotColor(index) })));
}

function kobsGroups() {
  return (analysisCatalog.reaction_groups || []).filter((group) =>
    Number(group.kobs_site_count) > 0 && (group.fit_valtypes || []).length
  );
}

function renderKobsGroupChoices() {
  const list = $("kobsGroupChoices");
  const groups = kobsGroups();
  selectedKobsGroupIds = selectedKobsGroupIds.filter((id) => groups.some((group) => group.rg_id === id));
  list.replaceChildren();
  if (!groups.length) {
    const empty = document.createElement("span");
    empty.className = "hint";
    empty.textContent = "No reaction groups with stored k_obs fits found.";
    list.appendChild(empty);
  }
  groups.forEach((group) => {
    const item = document.createElement("label");
    item.className = `selection-item${selectedKobsGroupIds.includes(group.rg_id) ? " selected" : ""}`;
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = selectedKobsGroupIds.includes(group.rg_id);
    input.addEventListener("change", () => {
      selectedKobsGroupIds = input.checked
        ? [...selectedKobsGroupIds, group.rg_id]
        : selectedKobsGroupIds.filter((id) => id !== group.rg_id);
      syncStructureConstructFromItems(selectedKobsGroupIds.map((id) =>
        analysisCatalog.reaction_groups.find((item) => item.rg_id === id)
      ).filter(Boolean));
      renderKobsGroupChoices();
      updateKobsValtypes();
    });
    const content = document.createElement("span");
    content.className = "selection-item-main";
    const name = document.createElement("b");
    name.textContent = group.rg_label || `Reaction group ${group.rg_id}`;
    const meta = document.createElement("span");
    meta.className = "selection-item-meta";
    meta.textContent = groupLabel(group);
    const provenance = document.createElement("span");
    provenance.className = "selection-item-provenance";
    provenance.textContent = `${group.kobs_site_count} fitted sites · ${(group.fit_valtypes || []).join(", ")}`;
    content.append(name, meta, provenance);
    item.append(input, content);
    list.appendChild(item);
  });
  $("kobsSelectionCount").textContent = selectedKobsGroupIds.length
    ? `${selectedKobsGroupIds.length} selected` : "Choose groups";
}

function updateKobsValtypes() {
  const select = $("kobsValtype");
  const selectedGroups = selectedKobsGroupIds.map((id) =>
    analysisCatalog.reaction_groups.find((group) => group.rg_id === id)
  ).filter(Boolean);
  let common = [];
  if (selectedGroups.length) {
    common = selectedGroups[0].fit_valtypes.filter((value) =>
      selectedGroups.every((group) => group.fit_valtypes.includes(value))
    );
  }
  common = orderedValtypes(common);
  setSelectOptions(select, common);
  select.disabled = !common.length;
  if (common.length && !select.value) select.value = common[0];
  loadKineticRates();
}

async function loadKineticRates() {
  const valtype = $("kobsValtype").value;
  if (!selectedKobsGroupIds.length || !valtype) {
    kineticRateData = null;
    refreshStructureColorSources();
    setExportEnabled("exportKobsBtn", false);
    $("kobsEmpty").textContent = selectedKobsGroupIds.length
      ? "The selected reaction groups do not share a fitted data type."
      : "Choose one or more reaction groups with stored time-course fits.";
    $("kobsEmpty").classList.remove("hidden");
    $("kobsPlotScroll").classList.add("hidden");
    return;
  }
  kineticRateData = null;
  refreshStructureColorSources();
  const query = new URLSearchParams({ valtype });
  selectedKobsGroupIds.forEach((id) => query.append("rg_id", id));
  setExportEnabled("exportKobsBtn", false);
  try {
    kineticRateData = await api(`/api/analyze/kinetic-rates?${query}`);
    renderKineticRatePlot(kineticRateData);
    refreshStructureColorSources();
  } catch (e) {
    kineticRateData = null;
    refreshStructureColorSources();
    toast(e.message, "err");
  }
}

/* Round the stored best fit stopped at (probe_tc_fit_runs.is_best). */
const ROUND_LABELS = { constrained: "C", global: "G", global_profiled: "G", free: "F" };

function roundLetter(row) {
  return ROUND_LABELS[row?.best_round] || "?";
}

function roundBadge(row) {
  const badge = document.createElement("span");
  const constrained = Number(row?.reached_constrained) === 1;
  badge.className = `round-badge ${constrained ? "round-constrained" : "round-early"}`;
  badge.textContent = `${roundLetter(row)} · ${row?.best_round || "unknown round"}`;
  badge.title = constrained
    ? "Best fit is from the constrained round."
    : `Best fit stopped at the ${row?.best_round || "unknown"} round${row?.round_note ? `: ${row.round_note}` : "."}`;
  return badge;
}

function roundWarningText(row) {
  if (!row || Number(row.reached_constrained) === 1) return "";
  return `Best fit is not constrained; it stopped at the ${row.best_round || "unknown"} round.`
    + (row.round_note ? ` ${row.round_note}` : "");
}

function renderKineticRoundWarning(values) {
  const box = $("kobsRoundWarning");
  const early = values.filter((row) => Number(row.reached_constrained) !== 1);
  if (!early.length) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  const counts = {};
  early.forEach((row) => { counts[row.best_round || "unknown"] = (counts[row.best_round || "unknown"] || 0) + 1; });
  const detail = Object.entries(counts).map(([round, count]) => `${count} ${round}`).join(", ");
  box.textContent = `${early.length} of ${values.length} sites have a best fit that is not constrained (${detail}). `
    + "Those bars are outlined and labelled with their round; hover a bar for the stored round note.";
  box.classList.remove("hidden");
}

function renderKineticRatePlot(data) {
  const values = (data?.values || []).filter(analysisBaseIsVisible);
  const plot = $("kobsPlot");
  plot.replaceChildren();
  if (!values.length) {
    setExportEnabled("exportKobsBtn", false);
    $("kobsEmpty").textContent = $("acOnlyToggle").checked
      ? "No stored A/C k_obs values matched the selected reaction groups and data type."
      : "No stored k_obs values matched the selected reaction groups and data type.";
    $("kobsEmpty").classList.remove("hidden");
    $("kobsPlotScroll").classList.add("hidden");
    renderKineticRoundWarning([]);
    return;
  }
  $("kobsEmpty").classList.add("hidden");
  $("kobsPlotScroll").classList.remove("hidden");
  setExportEnabled("exportKobsBtn", true);
  renderKineticRoundWarning(values);
  const logged = $("logKobsToggle").checked;
  const thresholdInput = Number($("kobsR2Threshold").value);
  const r2Threshold = Number.isFinite(thresholdInput) ? Math.min(1, Math.max(0, thresholdInput)) : .3;
  const plotValue = (row) => logged ? -Number(row.log_kobs) : Number(row.kobs);
  const axisLabel = logged ? "−ln(k_obs)" : "k_obs";
  const siteMap = new Map();
  values.forEach((row) => siteMap.set(row.site_base, row));
  const sites = [...siteMap.values()].sort((a, b) => Number(a.site) - Number(b.site) || a.nt_id - b.nt_id);
  const groups = selectedKobsGroupIds.map((id) =>
    analysisCatalog.reaction_groups.find((group) => group.rg_id === id)
  ).filter(Boolean);
  const width = Math.max(850, 100 + sites.length * Math.max(20, groups.length * 10));
  const height = 420;
  const margin = { top: 30, right: 25, bottom: 95, left: 65 };
  const innerWidth = width - margin.left - margin.right;
  const innerHeight = height - margin.top - margin.bottom;
  const numbers = values.map(plotValue).filter(Number.isFinite);
  const yMin = Math.min(0, ...numbers);
  const yMax = Math.max(logged ? 0 : .01, ...numbers);
  const pad = Math.max((yMax - yMin) * .08, logged ? .05 : .005);
  const lo = yMin < 0 ? yMin - pad : 0;
  const hi = yMax + pad;
  const y = (value) => margin.top + innerHeight - ((value - lo) / (hi - lo)) * innerHeight;
  const groupWidth = innerWidth / sites.length;
  const barWidth = Math.min(18, groupWidth * .82 / groups.length);
  const svg = svgElement("svg", { width, height, class: "plot-svg", role: "img", "aria-label": `${axisLabel} bar plot` });
  for (let tick = 0; tick <= 5; tick += 1) {
    const value = lo + (hi - lo) * tick / 5;
    const py = y(value);
    svg.appendChild(svgElement("line", { x1: margin.left, x2: width - margin.right, y1: py, y2: py, class: "plot-grid" }));
    svgText(svg, fmtValue(value), margin.left - 8, py + 4, "plot-label", { "text-anchor": "end" });
  }
  const zeroY = y(0);
  svg.appendChild(svgElement("line", { x1: margin.left, x2: width - margin.right, y1: zeroY, y2: zeroY, class: "plot-axis" }));
  sites.forEach((site, siteIndex) => {
    const center = margin.left + groupWidth * (siteIndex + .5);
    groups.forEach((group, groupIndex) => {
      const row = values.find((value) => value.site_base === site.site_base && value.rg_id === group.rg_id);
      if (!row) return;
      const value = plotValue(row);
      const py = y(Math.max(value, 0));
      const bottom = y(Math.min(value, 0));
      const x = center - groups.length * barWidth / 2 + groupIndex * barWidth;
      const lowR2 = row.r2 === null || row.r2 === undefined || Number(row.r2) < r2Threshold;
      const constrained = Number(row.reached_constrained) === 1;
      const rect = svgElement("rect", {
        x, y: Math.min(py, bottom), width: Math.max(1, barWidth - 1), height: Math.max(1, Math.abs(bottom - py)),
        fill: plotColor(groupIndex), opacity: lowR2 ? .1 : .82,
        ...(constrained ? {} : { stroke: "#b45309", "stroke-width": 1.5, "stroke-dasharray": "3 2" }),
      });
      addSvgTitle(rect, `${group.rg_label || `Reaction group ${group.rg_id}`}\n${row.site_base} · ${axisLabel}: ${fmtValue(value, 6)}\nk_obs: ${fmtValue(row.kobs, 6)} · R²: ${fmtValue(row.r2)}${lowR2 ? ` (below ${fmtValue(r2Threshold)})` : ""}\nfit ${row.fit_run_id} · ${row.fit_kind}${row.model ? ` · ${row.model}` : ""}\nround: ${row.best_round || "unknown"}${constrained ? "" : ` (not constrained)${row.round_note ? `\n${row.round_note}` : ""}`}`);
      svg.appendChild(rect);
      svgText(svg, roundLetter(row), x + Math.max(1, barWidth - 1) / 2, Math.min(py, bottom) - 3,
        constrained ? "plot-round-label" : "plot-round-label plot-round-early", { "text-anchor": "middle" });
    });
    const label = svgText(svg, site.site_base, center, height - margin.bottom + 16, "plot-label", { "text-anchor": "end" });
    label.setAttribute("transform", `rotate(-30 ${center} ${height - margin.bottom + 16})`);
  });
  svgText(svg, axisLabel, 16, margin.top + innerHeight / 2, "plot-label", { "text-anchor": "middle", transform: `rotate(-90 16 ${margin.top + innerHeight / 2})` });
  plot.appendChild(svg);
  renderLegend(plot, groups.map((group, index) => ({ label: group.rg_label || `Reaction group ${group.rg_id}`, color: plotColor(index) })));
}

document.querySelectorAll("[data-analysis-view]").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll("[data-analysis-view]").forEach((item) => item.classList.remove("active"));
    document.querySelectorAll(".analysis-view").forEach((view) => view.classList.remove("active"));
    button.classList.add("active");
    $(button.dataset.analysisView).classList.add("active");
    if (button.dataset.analysisView === "modrateView") {
      syncStructureConstructFromItems(selectedRunIds.map((id) =>
        analysisCatalog.fmod_runs.find((item) => item.fmod_run_id === id)
      ).filter(Boolean));
    }
    if (button.dataset.analysisView === "kobsView") {
      syncStructureConstructFromItems(selectedKobsGroupIds.map((id) =>
        analysisCatalog.reaction_groups.find((item) => item.rg_id === id)
      ).filter(Boolean));
    }
    if (button.dataset.analysisView === "timecourseView") {
      const group = analysisCatalog.reaction_groups.find((item) =>
        item.rg_id === Number($("reactionGroupSelect").value)
      );
      if (group) syncStructureConstruct(group.construct_id);
    }
    refreshStructureColorSources();
    if (structureViewer && $("structureDotBracket").value.trim()) renderStructurePrototype(false);
    if (button.dataset.analysisView === "timecourseView") loadTimecourseData();
    if (button.dataset.analysisView === "kobsView") loadKineticRates();
  });
});

$("modrateValtype").addEventListener("change", loadModificationRates);
$("kobsValtype").addEventListener("change", loadKineticRates);
$("logKobsToggle").addEventListener("change", () => {
  renderKineticRatePlot(kineticRateData);
  refreshStructureColorSources();
  if (structureViewer && $("structureColorSource").value.startsWith("kobs:")) renderStructurePrototype(false);
});
$("kobsR2Threshold").addEventListener("input", () => renderKineticRatePlot(kineticRateData));
$("acOnlyToggle").addEventListener("change", () => {
  if (modificationRateData) renderModificationRatePlot(modificationRateData);
  if (kineticRateData) renderKineticRatePlot(kineticRateData);
  if (timecourseSites.length) renderTimecourseSiteSelectors();
  if (structureViewer && $("structureColorSource").value !== "none") renderStructurePrototype(false);
});

async function selectReactionGroup() {
  const rgId = Number($("reactionGroupSelect").value);
  const group = analysisCatalog.reaction_groups.find((item) => item.rg_id === rgId);
  if (!group) {
    timecourseKineticRateData = null;
    timecourseKineticRateKey = null;
    refreshStructureColorSources();
    return;
  }
  if (activeAnalysisView() === "timecourseView") syncStructureConstruct(group.construct_id);
  const details = [];
  if (group.probe_concentration !== null) details.push(`probe concentration ${group.probe_concentration}`);
  if (group.rt_protocol) details.push(`RT ${group.rt_protocol}`);
  details.push(`${group.sample_count} samples`);
  if (group.timepoint_count) details.push(`${group.timepoint_count} treated times · ${fmtValue(group.time_min)}–${fmtValue(group.time_max)} s`);
  $("reactionGroupDetails").textContent = details.join(" · ");
  const valtypes = orderedValtypes(group.valtypes);
  setSelectOptions($("timecourseValtype"), valtypes);
  if (valtypes.length && !$("timecourseValtype").value) $("timecourseValtype").value = valtypes[0];
  try {
    const options = await api(`/api/analyze/timecourse-options?rg_id=${rgId}`);
    timecourseSites = options.sites || [];
    renderTimecourseSiteSelectors();
  } catch (e) { toast(e.message, "err"); }
}

function renderTimecourseSiteSelectors() {
  const count = Number($("timecoursePlotCount").value);
  const valtype = $("timecourseValtype").value;
  const available = timecourseSites.filter((site) =>
    site.valtypes.includes(valtype) && analysisBaseIsVisible(site)
  );
  const container = $("timecourseSiteSelectors");
  const previous = [...container.querySelectorAll("select")].map((select) => select.value);
  container.replaceChildren();
  for (let index = 0; index < count; index += 1) {
    const label = document.createElement("label");
    label.className = "field";
    label.appendChild(document.createTextNode(`Site ${index + 1}`));
    const select = document.createElement("select");
    select.className = "input";
    setSelectOptions(select, available.map((site) => ({ value: site.nt_id, label: site.site_base })), previous[index] || available[index]?.nt_id, "Choose a site…");
    if (!select.value && available[index]) select.value = String(available[index].nt_id);
    select.addEventListener("change", loadTimecourseData);
    label.appendChild(select);
    container.appendChild(label);
  }
  loadTimecourseData();
}

async function loadTimecourseData() {
  const rgId = $("reactionGroupSelect").value;
  const valtype = $("timecourseValtype").value;
  loadTimecourseStructureRates();
  const ntIds = [...$("timecourseSiteSelectors").querySelectorAll("select")]
    .map((select) => select.value).filter(Boolean);
  const uniqueNtIds = [...new Set(ntIds)];
  if (!rgId || !valtype || !uniqueNtIds.length) {
    timecourseData = null;
    setExportEnabled("exportTimecourseBtn", false);
    $("timecourseEmpty").classList.remove("hidden");
    $("timecoursePlots").classList.add("hidden");
    return;
  }
  const query = new URLSearchParams({ rg_id: rgId, valtype, include_fits: $("showTimecourseFits").checked });
  uniqueNtIds.forEach((id) => query.append("nt_id", id));
  setExportEnabled("exportTimecourseBtn", false);
  try {
    timecourseData = await api(`/api/analyze/timecourse?${query}`);
    renderTimecoursePlots(timecourseData);
  } catch (e) { toast(e.message, "err"); }
}

async function loadTimecourseStructureRates() {
  const rgId = Number($("reactionGroupSelect").value);
  const valtype = $("timecourseValtype").value;
  const requestId = ++timecourseKineticRateRequest;
  const key = rgId && valtype ? `${rgId}:${valtype}` : null;
  if (!key) {
    timecourseKineticRateData = null;
    timecourseKineticRateKey = null;
    refreshStructureColorSources();
    return;
  }
  if (timecourseKineticRateData && timecourseKineticRateKey === key) {
    refreshStructureColorSources();
    return;
  }
  timecourseKineticRateData = null;
  timecourseKineticRateKey = null;
  refreshStructureColorSources();
  try {
    const query = new URLSearchParams({ rg_id: rgId, valtype });
    const data = await api(`/api/analyze/kinetic-rates?${query}`);
    if (requestId !== timecourseKineticRateRequest) return;
    timecourseKineticRateData = data;
    timecourseKineticRateKey = key;
    refreshStructureColorSources();
  } catch (e) {
    if (requestId !== timecourseKineticRateRequest) return;
    timecourseKineticRateData = null;
    timecourseKineticRateKey = null;
    refreshStructureColorSources();
  }
}

function renderTimecoursePlots(data) {
  const container = $("timecoursePlots");
  container.replaceChildren();
  if (!(data.series || []).length) {
    setExportEnabled("exportTimecourseBtn", false);
    $("timecourseEmpty").textContent = "No observations matched the selected group, sites, and data type.";
    $("timecourseEmpty").classList.remove("hidden");
    container.classList.add("hidden");
    return;
  }
  $("timecourseEmpty").classList.add("hidden");
  container.classList.remove("hidden");
  setExportEnabled("exportTimecourseBtn", true);
  data.series.forEach((series) => renderTimecoursePlot(container, series, data.valtype));
}

function renderTimecoursePlot(container, series, valtype) {
  const card = document.createElement("div");
  card.className = "timecourse-card";
  // Use a stable drawing coordinate system; CSS scales each SVG to its grid card.
  const width = 600;
  const height = 320;
  const margin = { top: 42, right: 25, bottom: 50, left: 65 };
  const innerWidth = width - margin.left - margin.right;
  const innerHeight = height - margin.top - margin.bottom;
  const observations = series.observations || [];
  const curve = series.fit?.curve || [];
  const maxX = Math.max(1, ...observations.map((row) => Number(row.plot_time)), ...curve.map((row) => Number(row.time)));
  const allY = [...observations.map((row) => Number(row.fmod_val)), ...curve.map((row) => Number(row.fmod_val))];
  const minData = Math.min(0, ...allY);
  const maxData = Math.max(.01, ...allY);
  const yPad = Math.max((maxData - minData) * .1, .005);
  const yMin = minData < 0 ? minData - yPad : 0;
  const yMax = maxData + yPad;
  const x = (value) => margin.left + Number(value) / maxX * innerWidth;
  const y = (value) => margin.top + innerHeight - (Number(value) - yMin) / (yMax - yMin) * innerHeight;
  const svg = svgElement("svg", { width, height, viewBox: `0 0 ${width} ${height}`, class: "plot-svg", role: "img", "aria-label": `${series.site_base} time course` });
  for (let tick = 0; tick <= 5; tick += 1) {
    const yValue = yMin + (yMax - yMin) * tick / 5;
    const py = y(yValue);
    svg.appendChild(svgElement("line", { x1: margin.left, x2: width - margin.right, y1: py, y2: py, class: "plot-grid" }));
    svgText(svg, fmtValue(yValue), margin.left - 8, py + 4, "plot-label", { "text-anchor": "end" });
    const xValue = maxX * tick / 5;
    svgText(svg, fmtValue(xValue), x(xValue), height - margin.bottom + 20, "plot-label", { "text-anchor": "middle" });
  }
  svg.appendChild(svgElement("line", { x1: margin.left, x2: width - margin.right, y1: margin.top + innerHeight, y2: margin.top + innerHeight, class: "plot-axis" }));
  svgText(svg, `${series.site_base} · ${valtype}`, margin.left, 20, "plot-title");
  const subtitle = series.fit
    ? `${series.fit.fit_kind} · round ${series.fit.best_round || "unknown"}${series.fit.r2 !== null && series.fit.r2 !== undefined ? ` · R² ${fmtValue(series.fit.r2)}` : ""}${series.fit.curve?.length ? "" : " · no curve stored"}`
    : "No stored fit";
  svgText(svg, subtitle, margin.left, 35, "plot-subtitle");
  svgText(svg, "Reaction time (s)", margin.left + innerWidth / 2, height - 8, "plot-label", { "text-anchor": "middle" });
  svgText(svg, valtype, 16, margin.top + innerHeight / 2, "plot-label", { "text-anchor": "middle", transform: `rotate(-90 16 ${margin.top + innerHeight / 2})` });
  if (curve.length) {
    const points = curve.map((row) => `${x(row.time)},${y(row.fmod_val)}`).join(" ");
    svg.appendChild(svgElement("polyline", { points, fill: "none", stroke: "#111827", "stroke-width": 2 }));
  }
  observations.forEach((row) => {
    const color = Number(row.to_drop) ? "#c62828" : Number(row.outlier) ? "#d97706" : "#2563eb";
    const px = x(row.plot_time);
    const py = y(row.fmod_val);
    const title = `${row.sample_name}\n${series.site_base} · ${valtype}: ${fmtValue(row.fmod_val, 6)}\ntime: ${fmtValue(row.plot_time)} s · run ${row.fmod_run_id}\nread depth: ${row.read_depth}${row.to_drop ? "\nto_drop" : ""}${row.outlier ? "\noutlier" : ""}`;
    if (Number(row.treated) === 0) {
      const group = svgElement("g");
      group.appendChild(svgElement("line", { x1: px - 4, x2: px + 4, y1: py - 4, y2: py + 4, stroke: color, "stroke-width": 2 }));
      group.appendChild(svgElement("line", { x1: px - 4, x2: px + 4, y1: py + 4, y2: py - 4, stroke: color, "stroke-width": 2 }));
      addSvgTitle(group, title);
      svg.appendChild(group);
    } else {
      const point = svgElement("circle", { cx: px, cy: py, r: 4.5, fill: color, stroke: "#fff", "stroke-width": 1 });
      addSvgTitle(point, title);
      svg.appendChild(point);
    }
  });
  if (series.fit) {
    const header = document.createElement("div");
    header.className = "timecourse-round";
    header.appendChild(roundBadge(series.fit));
    const warning = roundWarningText(series.fit);
    if (warning) {
      const note = document.createElement("span");
      note.className = "round-warning-inline";
      note.textContent = warning;
      header.appendChild(note);
    }
    card.appendChild(header);
  }
  card.appendChild(svg);
  renderLegend(card, [
    { label: "included", color: "#2563eb" },
    { label: "outlier", color: "#d97706" },
    { label: "to_drop", color: "#c62828" },
    ...(curve.length ? [{ label: "stored fit", color: "#111827" }] : []),
  ]);
  container.appendChild(card);
}

$("reactionGroupSelect").addEventListener("change", selectReactionGroup);
$("timecourseValtype").addEventListener("change", renderTimecourseSiteSelectors);
$("timecoursePlotCount").addEventListener("change", renderTimecourseSiteSelectors);
$("showTimecourseFits").addEventListener("change", loadTimecourseData);

$("exportModrateBtn").addEventListener("click", () => {
  const rows = (modificationRateData?.values || []).filter(analysisBaseIsVisible)
    .map((row) => ({ ...row, valtype: modificationRateData.valtype }));
  exportCsv(
    exportName("raw-reactivities", modificationRateData?.valtype),
    ["fmod_run_id", "sample_name", "nt_id", "site", "base", "site_base", "valtype", "fmod_val", "read_depth", "outlier", "source_rows"],
    rows,
  );
});

$("exportKobsBtn").addEventListener("click", () => {
  const logged = $("logKobsToggle").checked;
  const thresholdInput = Number($("kobsR2Threshold").value);
  const threshold = Number.isFinite(thresholdInput) ? Math.min(1, Math.max(0, thresholdInput)) : .3;
  const rows = (kineticRateData?.values || []).filter(analysisBaseIsVisible).map((row) => ({
    ...row,
    valtype: kineticRateData.valtype,
    display_scale: logged ? "-ln(k_obs)" : "k_obs",
    display_value: logged ? -Number(row.log_kobs) : Number(row.kobs),
    r2_threshold: threshold,
    below_r2_threshold: row.r2 === null || row.r2 === undefined || Number(row.r2) < threshold,
  }));
  exportCsv(
    exportName("fitted-rates", kineticRateData?.valtype),
    ["rg_id", "rg_label", "fit_run_id", "fit_kind", "best_round", "reached_constrained", "round_note", "model", "created_at", "nt_id", "site", "base", "site_base", "valtype", "log_kappa", "kappa", "log_kobs", "kobs", "log_kdeg", "kdeg", "r2", "display_scale", "display_value", "r2_threshold", "below_r2_threshold"],
    rows,
  );
});

$("exportTimecourseBtn").addEventListener("click", () => {
  const rows = [];
  (timecourseData?.series || []).forEach((series) => {
    const fitFields = series.fit ? {
      fit_run_id: series.fit.fit_run_id,
      fit_kind: series.fit.fit_kind,
      model: series.fit.model,
      fit_created_at: series.fit.created_at,
      r2: series.fit.r2,
      best_round: series.fit.best_round,
      reached_constrained: series.fit.reached_constrained,
      round_note: series.fit.round_note,
    } : {};
    (series.observations || []).forEach((observation) => rows.push({
      record_type: "observation",
      rg_id: timecourseData.rg_id,
      valtype: timecourseData.valtype,
      ...fitFields,
      ...observation,
    }));
    (series.fit?.curve || []).forEach((point) => rows.push({
      record_type: "fit_curve",
      rg_id: timecourseData.rg_id,
      valtype: timecourseData.valtype,
      nt_id: series.nt_id,
      site: series.site,
      base: series.base,
      site_base: series.site_base,
      ...fitFields,
      curve_time: point.time,
      curve_fmod_val: point.fmod_val,
    }));
  });
  exportCsv(
    exportName("time-courses", timecourseData?.valtype),
    ["record_type", "rg_id", "valtype", "nt_id", "site", "base", "site_base", "reaction_id", "sample_name", "treated", "reaction_time", "plot_time", "temperature", "replicate", "fmod_run_id", "fmod_val", "read_depth", "outlier", "to_drop", "fit_run_id", "fit_kind", "best_round", "reached_constrained", "round_note", "model", "fit_created_at", "r2", "curve_time", "curve_fmod_val"],
    rows,
  );
});

/* ---------------------------------------------------------------- panels */

document.querySelectorAll(".step[data-panel]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.panel;
    const panel = $(target);
    const isOpen = panel.classList.contains("open");
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("open"));
    document.querySelectorAll(".step[data-panel]").forEach((s) => s.classList.remove("active"));
    if (!isOpen) {
      panel.classList.add("open");
      btn.classList.add("active");
      if (table) setTimeout(() => table.redraw(true), 20);
    }
  });
});

document.querySelectorAll("[data-close]").forEach((b) =>
  b.addEventListener("click", () => b.closest("dialog").close())
);

/* ---------------------------------------------------------------- connect */

$("connectBtn").addEventListener("click", async () => {
  const experiment_dir = $("experimentDir").value.trim();
  if (!experiment_dir) return toast("Enter an experiment folder path.", "err");
  try {
    const data = await post("/api/session/connect", {
      experiment_dir,
      label: $("labelInput").value.trim() || "sample_import",
    });
    $("connectStatus").textContent = data.is_new_store ? "new experiment" : "connected";
    $("connectStatus").className = "pill pill-ok";
    selectedRowUids = new Set();
    dirtyProbeSampleIds = new Set();
    render(data.state);
    const counts = data.db_entity_counts || {};
    toast(
      `Connected. ${counts.construct || 0} constructs, ${counts.buffer || 0} buffers already in this experiment and lab.`,
      "ok"
    );
    if (data.restored_draft) toast("Picked up where you left off.", "info");
    if (S.mode === "create" && !S.rows.length) openPanel("ingestPanel");
  } catch (e) {
    $("connectStatus").textContent = "failed";
    $("connectStatus").className = "pill pill-bad";
    toast(e.message, "err");
  }
});

function openPanel(id) {
  document.querySelector(`.step[data-panel="${id}"]`)?.click();
}

/* ---------------------------------------------------------------- ingest */

$("ingestFastqBtn").addEventListener("click", () => ingest(false));
$("listFastqBtn").addEventListener("click", () => ingest(true));

async function ingest(scanLocal) {
  const fq_dir = $("fqDir").value.trim();
  const fq_source = $("fqSource").value;
  if (!fq_dir) return toast("Enter the fastq folder path first.", "err");
  try {
    const data = await post("/api/ingest/fastq", {
      fq_dir,
      fq_source,
      listing: scanLocal ? null : $("fqListing").value,
      scan_local: scanLocal && fq_source === "local",
      scan_source: scanLocal,
    });
    render(data.state);
    const r = data.result;
    let msg = `${r.added} sample(s) from ${r.total_files} files.`;
    if (r.unpaired.length) msg += ` ${r.unpaired.length} file(s) had no R1/R2 partner.`;
    $("ingestResult").textContent = msg + (r.unpaired.length ? ` Unpaired: ${r.unpaired.slice(0, 5).join(", ")}` : "");
    toast(msg, r.unpaired.length ? "info" : "ok");
    if (r.added) openPanel("patternPanel");
  } catch (e) { toast(e.message, "err"); }
}

$("ingestNamesBtn").addEventListener("click", async () => {
  try {
    const data = await post("/api/ingest/names", { names: $("plainNames").value });
    render(data.state);
    toast(`${data.result.added} row(s) created.`, "ok");
    openPanel("patternPanel");
  } catch (e) { toast(e.message, "err"); }
});

/* ---------------------------------------------------------------- tokens */

let caret = null;
["click", "keyup", "focus"].forEach((ev) =>
  $("patternInput").addEventListener(ev, () => { caret = $("patternInput").selectionStart; })
);
$("patternInput").addEventListener("dragover", (e) => e.preventDefault());
$("patternInput").addEventListener("drop", (e) => {
  e.preventDefault();
  insertToken(e.dataTransfer.getData("text/plain"));
});
$("patternInput").addEventListener("input", debounce(previewPattern, 350));

function insertToken(text) {
  const input = $("patternInput");
  const pos = caret ?? input.value.length;
  input.value = input.value.slice(0, pos) + text + input.value.slice(pos);
  caret = pos + text.length;
  input.focus();
  input.setSelectionRange(caret, caret);
  previewPattern();
}

async function loadTokens() {
  tokens = await api("/api/tokens");
  const palette = $("tokenPalette");
  palette.innerHTML = "";
  Object.entries(tokens).forEach(([name, spec]) => {
    const chip = document.createElement("span");
    const wild = name === "*";
    chip.className = "token-chip" + (wild ? " wild" : "");
    chip.textContent = wild ? "[*] ignore" : `[${name}]`;
    chip.title = spec.description || (spec.maps_to ? `fills ${spec.maps_to}` : "parsed for context");
    chip.draggable = true;
    chip.addEventListener("click", () => insertToken(`[${name}]`));
    chip.addEventListener("dragstart", (e) => e.dataTransfer.setData("text/plain", `[${name}]`));
    palette.appendChild(chip);
  });

  const list = $("tokenList");
  list.innerHTML = "";
  Object.entries(tokens).forEach(([name, spec]) => {
    const card = document.createElement("span");
    card.className = "token-card";
    card.innerHTML = `<b>[${name}]</b> ${spec.maps_to ? "&rarr; " + spec.maps_to : "<i>context only</i>"} `;
    const del = document.createElement("button");
    del.textContent = "×";
    del.title = "Remove token";
    del.onclick = async () => {
      try { await api(`/api/tokens/${encodeURIComponent(name)}`, { method: "DELETE" }); await loadTokens(); }
      catch (e) { toast(e.message, "err"); }
    };
    card.appendChild(del);
    list.appendChild(card);
  });
}

$("addTokenBtn").addEventListener("click", async () => {
  const name = $("newTokenName").value.trim();
  if (!name) return toast("Give the token a name.", "err");
  try {
    await post("/api/tokens", {
      name,
      maps_to: $("newTokenColumn").value || null,
      normalize: $("newTokenNormalize").value || null,
      description: "",
    });
    $("newTokenName").value = "";
    await loadTokens();
    toast(`Token [${name}] added.`, "ok");
  } catch (e) { toast(e.message, "err"); }
});

/* ---------------------------------------------------------------- pattern */

function debounce(fn, ms) {
  let t;
  return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
}

async function previewPattern() {
  const pattern = $("patternInput").value.trim();
  const box = $("patternPreview");
  if (!pattern || !S || !S.rows.length) { box.innerHTML = ""; return; }
  try {
    const data = await post("/api/pattern/preview", { pattern });
    box.innerHTML = data.rows.map((r) => {
      const kv = Object.entries(r.values).map(([k, v]) => `${k}=<span class="preview-kv">${v}</span>`).join("  ");
      return r.matched
        ? `<div class="preview-row"><b>${r.sample_name}</b> &rarr; ${kv || "<i>nothing extracted</i>"}</div>`
        : `<div class="preview-row bad"><b>${r.sample_name}</b> &rarr; no match</div>`;
    }).join("");
    if (data.warnings?.length) box.innerHTML += `<div class="preview-row bad">${data.warnings.join(" ")}</div>`;
  } catch (e) {
    box.innerHTML = `<div class="preview-row bad">${e.message}</div>`;
  }
}

$("applyPatternBtn").addEventListener("click", async () => {
  const pattern = $("patternInput").value.trim();
  if (!pattern) return toast("Build a pattern first.", "err");
  try {
    const data = await post("/api/fill/pattern", { pattern, force: $("forcePattern").checked });
    render(data.state);
    const r = data.result;
    let msg = `${r.matched} matched, ${r.unmatched} didn't.`;
    if (r.columns_written.length) msg += ` Filled: ${r.columns_written.join(", ")}.`;
    if (r.protected_cells) msg += ` ${r.protected_cells} hand-edited cell(s) left alone.`;
    toast(msg, r.unmatched ? "info" : "ok");
  } catch (e) { toast(e.message, "err"); }
});

/* ---------------------------------------------------------------- batch */

$("batchAllBtn").addEventListener("click", () => batchFill(null));
$("batchSelBtn").addEventListener("click", () => {
  const uids = [...selectedRowUids];
  if (!uids.length) return toast("Select some rows first.", "err");
  batchFill(uids);
});

async function batchFill(uids) {
  const column = $("batchColumn").value;
  try {
    const data = await post("/api/fill/batch", { column, value: $("batchValue").value, uids });
    render(data.state);
    toast(`${column} set on ${data.result.written} row(s).`, "ok");
  } catch (e) { toast(e.message, "err"); }
}

/* ---------------------------------------------------------------- table */

function updateRowSelectionHeader() {
  const checkbox = document.querySelector("#grid .row-select-all");
  if (!checkbox) return;
  const rowUids = (S?.rows || []).map((row) => row.uid);
  const selectedCount = rowUids.filter((uid) => selectedRowUids.has(uid)).length;
  checkbox.checked = !!rowUids.length && selectedCount === rowUids.length;
  checkbox.indeterminate = selectedCount > 0 && selectedCount < rowUids.length;
}

function setRowSelected(row, selected) {
  const uid = row.getData().uid;
  if (selected) selectedRowUids.add(uid);
  else selectedRowUids.delete(uid);
  row.getElement().classList.toggle("tabulator-selected", selected);
  updateRowSelectionHeader();
}

function rowSelectionFormatter(cell) {
  const checkbox = document.createElement("input");
  checkbox.type = "checkbox";
  checkbox.setAttribute("aria-label", "Select Row");
  checkbox.checked = selectedRowUids.has(cell.getRow().getData().uid);
  checkbox.addEventListener("click", (event) => event.stopPropagation());
  checkbox.addEventListener("change", () => setRowSelected(cell.getRow(), checkbox.checked));
  return checkbox;
}

function rowSelectionHeaderFormatter() {
  const checkbox = document.createElement("input");
  checkbox.type = "checkbox";
  checkbox.className = "row-select-all";
  checkbox.setAttribute("aria-label", "Select Row");
  checkbox.addEventListener("click", (event) => event.stopPropagation());
  checkbox.addEventListener("change", () => {
    selectedRowUids = checkbox.checked
      ? new Set((S?.rows || []).map((row) => row.uid))
      : new Set();
    table.getRows().forEach((row) => {
      const selected = selectedRowUids.has(row.getData().uid);
      row.getElement().classList.toggle("tabulator-selected", selected);
      const input = row.getElement().querySelector('input[aria-label="Select Row"]');
      if (input) input.checked = selected;
    });
    updateRowSelectionHeader();
  });
  setTimeout(updateRowSelectionHeader, 0);
  return checkbox;
}

function entityFormatter(column) {
  return (cell) => {
    const value = cell.getValue() ?? "";
    if (!value) return "";
    const type = S.entity_columns[column];
    const status = (S.resolution[column] || {})[value] || "missing";
    const wrap = document.createElement("span");
    wrap.className = "ent";
    const text = document.createElement("span");
    text.className = "ent-v";
    text.textContent = value;
    const badge = document.createElement("span");
    badge.className = `ent-b ${status}`;
    badge.textContent = status === "db" ? "in db" : status === "staged" ? "new" : "+ create";
    if (status === "missing") {
      badge.onclick = (e) => { e.stopPropagation(); openEntityWizard(type, value); };
    }
    wrap.append(text, badge);
    return wrap;
  };
}

function queueCreateCellEdit(uid, column, value) {
  pendingCreateCellEdits.set(`${uid}:${column}`, { uid, column, value });
  clearTimeout(createCellEditTimer);
  createCellEditTimer = setTimeout(flushCreateCellEdits, 120);
}

async function flushCreateCellEdits() {
  if (createCellEditInFlight || !pendingCreateCellEdits.size) return;
  createCellEditInFlight = true;
  const edits = [...pendingCreateCellEdits.values()];
  pendingCreateCellEdits = new Map();
  let returnedState = null;
  try {
    const data = await post("/api/rows/cells", { edits });
    returnedState = data.state;
  } catch (e) {
    edits.forEach((edit) => pendingCreateCellEdits.set(`${edit.uid}:${edit.column}`, edit));
    toast(e.message, "err");
  } finally {
    createCellEditInFlight = false;
  }
  if (returnedState) {
    if (pendingCreateCellEdits.size) flushCreateCellEdits();
    else render(returnedState);
  }
}

function buildColumns() {
  const cols = [{
    formatter: rowSelectionFormatter, titleFormatter: rowSelectionHeaderFormatter,
    hozAlign: "center",
    headerSort: false, width: 36, frozen: true,
    cellClick: (event, cell) => {
      if (event.target.matches('input[type="checkbox"]')) return;
      const selected = !selectedRowUids.has(cell.getRow().getData().uid);
      setRowSelected(cell.getRow(), selected);
      const input = cell.getElement().querySelector('input[aria-label="Select Row"]');
      if (input) input.checked = selected;
    },
  }];
  // Before the first connect there is no server state yet; the table still
  // renders (with its placeholder) and picks up real columns on render().
  if (!S) return cols;
  S.columns.forEach((name) => {
    const def = {
      title: name, field: `values.${name}`, editor: "input", headerSort: false,
      minWidth: 90, resizable: true,
      cellEdited: (cell) => {
        const row = cell.getRow().getData();
        queueCreateCellEdit(row.uid, name, cell.getValue());
      },
      cellFormatter: null,
    };
    if (S.entity_columns[name]) { def.formatter = entityFormatter(name); def.width = 165; }
    if (name === "sample_name") { def.frozen = true; def.width = 240; }
    if (["temperature", "reaction_time", "probe_concentration", "treated"].includes(name)) def.hozAlign = "right";
    cols.push(def);
  });
  return cols;
}

async function autofillRangeDown(range) {
  const selected = range.getStructuredCells();
  if (selected.length < 2) return toast("Select at least two rows to autofill down.", "err");
  const columns = selected[0]
    .map((cell) => cell.getField())
    .filter((field) => field?.startsWith("values."))
    .map((field) => field.slice(7));
  if (!columns.length) return toast("Select sample cells to autofill down.", "err");

  const sourceUids = selected.map((cells) => cells[0].getRow().getData().uid);
  try {
    const data = await post("/api/rows/autofill-down", {
      columns,
      source_uids: sourceUids,
    });
    render(data.state);
    const result = data.result;
    toast(
      result.rows_filled
        ? `Autofilled ${result.columns.length} column(s) through ${result.rows_filled} row(s).`
        : "The selection already reaches the last row.",
      "ok",
    );
  } catch (e) { toast(e.message, "err"); }
}

function addAutofillHandle(range) {
  const selected = range.getStructuredCells();
  const hasDataCells = selected.some((cells) =>
    cells.some((cell) => cell.getField()?.startsWith("values."))
  );
  if (selected.length < 2 || !hasDataCells) return;
  const rangeElement = range.getElement();
  if (rangeElement.querySelector(".autofill-handle")) return;

  const handle = document.createElement("button");
  handle.type = "button";
  handle.className = "autofill-handle";
  handle.title = "Double-click to autofill down";
  handle.setAttribute("aria-label", "Double-click to autofill down");
  handle.addEventListener("mousedown", (event) => event.stopPropagation());
  handle.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
  });
  handle.addEventListener("dblclick", (event) => {
    event.preventDefault();
    event.stopPropagation();
    autofillRangeDown(range);
  });
  rangeElement.appendChild(handle);
}

function initTable() {
  table = new Tabulator("#grid", {
    data: [], columns: buildColumns(), index: "uid",
    layout: "fitDataFill", height: "100%",
    renderVertical: "virtual",           // keeps 1000+ rows smooth
    placeholder: "No samples yet — start with “Load samples”.",
    selectableRange: 1,
    selectableRangeInitializeDefault: false,
    selectableRangeClearCells: true,
    editTriggerEvent: "dblclick",
    clipboard: true,
    clipboardCopyStyled: false,
    clipboardCopyConfig: { rowHeaders: false, columnHeaders: false },
    clipboardCopyRowRange: "range",
    clipboardPasteParser: "range",
    clipboardPasteAction: "range",
    rowFormatter: (row) => {
      const data = row.getData();
      row.getElement().classList.toggle("row-unmatched", !!data.unmatched);
      row.getElement().classList.toggle("tabulator-selected", selectedRowUids.has(data.uid));
      row.getCells().forEach((cell) => {
        const field = cell.getField();
        if (!field || !field.startsWith("values.")) return;
        const column = field.slice(7);
        const el = cell.getElement();
        el.classList.remove("o-fastq", "o-pattern", "o-batch", "o-manual");
        const origin = (data.origins || {})[column];
        if (origin) el.classList.add(`o-${origin}`);
      });
    },
  });
  table.on("rangeAdded", addAutofillHandle);
  table.on("rangeChanged", addAutofillHandle);
}

/* ---------------------------------------------------------------- render */

function render(state) {
  S = state;
  configureMode(S.mode);
  if (S.mode === "analyze") {
    loadAnalysisCatalog().catch((e) => toast(e.message, "err"));
    return;
  }
  if (S.mode !== "create") {
    loadDatabaseEntities().catch((e) => toast(e.message, "err"));
    return;
  }
  if (!table) initTable();
  const liveUids = new Set(S.rows.map((row) => row.uid));
  selectedRowUids = new Set([...selectedRowUids].filter((uid) => liveUids.has(uid)));
  table.setColumns(buildColumns());
  table.replaceData(S.rows);
  $("rowCount").textContent = `${S.rows.length} sample${S.rows.length === 1 ? "" : "s"}`;
  renderIssues();
  renderStaged();
  renderGroups();
  if (S.pattern && !$("patternInput").value) $("patternInput").value = S.pattern;
  if (S.fq_dir && !$("fqDir").value) $("fqDir").value = S.fq_dir;
  const sourceSelect = $("fqSource");
  const selectedSource = S.fq_source || sourceSelect.value || "local";
  sourceSelect.replaceChildren();
  (S.fq_source_choices || []).forEach((choice) => {
    const option = new Option(choice.label, choice.value);
    option.disabled = !!choice.disabled;
    sourceSelect.add(option);
  });
  if ([...sourceSelect.options].some((option) => option.value === selectedSource)) {
    sourceSelect.value = selectedSource;
  }
  if (!$("batchColumn").options.length) {
    S.columns.forEach((c) => {
      $("batchColumn").add(new Option(c, c));
      $("newTokenColumn").add(new Option(c, c));
    });
    $("newTokenColumn").add(new Option("(context only)", ""), 0);
    $("newTokenColumn").selectedIndex = 0;
  }
}

const CODE_LABELS = {
  missing_required: (n) => `${n} empty required cell${n === 1 ? "" : "s"}`,
  unresolved_entity: (n) => `${n} entr${n === 1 ? "y" : "ies"} to create`,
  duplicate_sample_name: (n) => `${n} duplicate name${n === 1 ? "" : "s"}`,
  not_numeric: (n) => `${n} non-numeric value${n === 1 ? "" : "s"}`,
  missing_fastq: (n) => `${n} missing fastq file${n === 1 ? "" : "s"}`,
  missing_fq_dir: (n) => `${n} missing folder${n === 1 ? "" : "s"}`,
  remote_fq_dir: () => `cluster paths not checked here`,
  invalid_fq_source: (n) => `${n} invalid FASTQ source${n === 1 ? "" : "s"}`,
  sra_placeholder: () => `SRA pulling is not implemented yet`,
  empty_sheet: () => `no rows yet`,
};

function renderIssues() {
  const bar = $("issueBar");
  bar.innerHTML = "";
  const v = S.validation;
  if (!S.rows.length) return;

  queue = v.resolution_queue || [];
  if (v.ok) {
    bar.innerHTML = `<span class="issue-chip ok">ready to create</span>`;
  } else {
    Object.entries(v.by_code).forEach(([code, n]) => {
      const chip = document.createElement("span");
      const isWarn = code === "remote_fq_dir";
      chip.className = `issue-chip ${isWarn ? "warn" : "err"}`;
      chip.textContent = (CODE_LABELS[code] || ((x) => `${x} ${code}`))(n);
      if (code === "unresolved_entity") {
        chip.classList.add("action");
        chip.title = "Click to create them one by one";
        chip.onclick = () => startQueue();
      }
      bar.appendChild(chip);
    });
  }
  $("generateBtn").disabled = !v.ok;
  $("generateBtn").title = v.ok ? "" : "Fix the flagged problems first";
}

function renderStaged() {
  const list = $("stagedList");
  list.innerHTML = "";
  let total = 0;
  Object.entries(S.staged || {}).forEach(([type, records]) => {
    records.forEach((record) => {
      total += 1;
      const key = entitySchema.lookup_fields?.[type]?.[0] || "disp_name";
      const item = document.createElement("div");
      item.className = "staged-item";
      item.innerHTML = `<span class="type">${type.replace("_", " ")}</span>
        <b>${record[key] ?? ""}</b><span class="spacer"></span>`;
      const edit = document.createElement("button");
      edit.textContent = "edit";
      edit.style.color = "var(--accent)";
      edit.onclick = () => openEntityWizard(type, record[key], record);
      const del = document.createElement("button");
      del.textContent = "remove";
      del.onclick = async () => {
        try {
          const d = await post("/api/entities/delete", { entity_type: type, value: record[key] });
          render(d.state);
        } catch (e) { toast(e.message, "err"); }
      };
      item.append(edit, del);
      list.appendChild(item);
    });
  });
  $("stagedCount").textContent = total || "";
  if (!total) list.innerHTML = `<span class="hint">Nothing new yet. Constructs, buffers and sequencing runs you create here get written alongside the samples.</span>`;
}

/* ---------------------------------------------------------------- wizard */

let currentEntity = { type: null, ntRows: null };
const NT_FIELDS = ["site", "base", "base_region"];
let ntSelection = null;
let ntSelecting = false;
let ntFillDrag = null;
let ntDetectionRevision = 0;

function startQueue() {
  if (!queue.length) return;
  queueIndex = 0;
  openEntityWizard(queue[0].entity_type, queue[0].value);
}

function entityWizardDefaults(type, prefill, existing) {
  if (existing) return existing;
  const lookupField = entitySchema.lookup_fields?.[type]?.[0] || "disp_name";
  const defaults = { [lookupField]: prefill || "" };
  if (type !== "construct" || !prefill) return defaults;

  const sourceRow = (S?.rows || []).find((row) => {
    const family = row.context?.construct_family;
    const name = row.context?.construct_name;
    return family && name
      && `${family}_${name}` === prefill
      && row.values?.construct === prefill;
  });
  if (sourceRow) {
    defaults.family = sourceRow.context.construct_family;
    defaults.name = sourceRow.context.construct_name;
  }
  return defaults;
}

function openEntityWizard(type, prefill, existing) {
  ntDetectionRevision += 1;
  currentEntity = { type, ntRows: existing?.nt_rows || null };
  const fields = entitySchema.fields[type] || [];
  const defaults = entityWizardDefaults(type, prefill, existing);

  $("entityTitle").textContent = existing
    ? `Edit ${type.replace("_", " ")}`
    : `New ${type.replace("_", " ")}`;
  $("entityError").textContent = "";

  const inQueue = queue.length && !existing;
  $("entityQueueNote").textContent = inQueue
    ? `The table references “${prefill}”, which doesn't exist yet. Fill this in to create it.`
    : "";
  $("queueProgress").textContent = inQueue && queue.length > 1
    ? `${queueIndex + 1} of ${queue.length}` : "";

  const container = $("entityFields");
  container.innerHTML = "";
  fields.forEach((field) => {
    const label = document.createElement("label");
    if (field.type === "textarea") label.className = "full";
    label.textContent = field.label + (field.required ? " *" : "");
    const input = document.createElement(field.type === "textarea" ? "textarea" : "input");
    input.name = field.name;
    if (field.type === "number") input.type = "number", input.step = "0.01";
    if (field.type === "textarea") input.rows = 3;
    input.value = defaults[field.name] ?? "";
    label.appendChild(input);
    container.appendChild(label);
  });

  const isConstruct = type === "construct";
  $("ntBlock").classList.toggle("hidden", !isConstruct);
  renderNtGrid(currentEntity.ntRows || []);
  if (isConstruct) {
    const sequenceInput = container.querySelector('[name="sequence"]');
    const detectRegions = debounce(async (revision) => {
      const sequence = sequenceInput?.value.trim() || "";
      if (!sequence) {
        renderNtGrid([]);
        return;
      }
      try {
        const data = await api(`/api/constructs/nt_rows?sequence=${encodeURIComponent(sequence)}`);
        if (currentEntity.type === "construct" && sequenceInput.value.trim() === sequence
            && revision === ntDetectionRevision) {
          renderNtGrid(data.nt_rows);
          $("entityError").textContent = "";
        }
      } catch (e) {
        // Partial input often has no uppercase target yet. Creation will show
        // the validation message if the sequence is left in that state.
      }
    }, 250);
    sequenceInput?.addEventListener("input", () => {
      ntDetectionRevision += 1;
      detectRegions(ntDetectionRevision);
    });
  }
  $("entityModal").showModal();
}

function normalizedNtSelection() {
  if (!ntSelection) return null;
  return {
    top: Math.min(ntSelection.anchor.row, ntSelection.focus.row),
    bottom: Math.max(ntSelection.anchor.row, ntSelection.focus.row),
    left: Math.min(ntSelection.anchor.col, ntSelection.focus.col),
    right: Math.max(ntSelection.anchor.col, ntSelection.focus.col),
  };
}

function paintNtSelection() {
  const range = normalizedNtSelection();
  document.querySelectorAll("#ntGrid td").forEach((cell) => {
    const row = Number(cell.dataset.row);
    const col = Number(cell.dataset.col);
    const selected = range && row >= range.top && row <= range.bottom
      && col >= range.left && col <= range.right;
    cell.classList.toggle("nt-selected", Boolean(selected));
    cell.classList.remove("nt-selection-edge");
    cell.querySelector(".nt-fill-handle")?.remove();
  });
  if (!range) return;
  const edge = document.querySelector(`#ntGrid td[data-row="${range.bottom}"][data-col="${range.right}"]`);
  if (edge) {
    edge.classList.add("nt-selection-edge");
    const handle = document.createElement("span");
    handle.className = "nt-fill-handle";
    handle.title = "Drag to fill, or double-click to fill to the bottom";
    handle.addEventListener("mousedown", (event) => {
      event.preventDefault();
      event.stopPropagation();
      ntFillDrag = { source: { ...range }, targetRow: range.bottom };
    });
    handle.addEventListener("dblclick", (event) => {
      event.preventDefault();
      event.stopPropagation();
      ntFillDrag = {
        source: { ...range },
        targetRow: currentEntity.ntRows.length - 1,
      };
      applyNtFill();
    });
    edge.appendChild(handle);
  }
}

function selectNtCell(row, col, extend = false) {
  if (!extend || !ntSelection) ntSelection = { anchor: { row, col }, focus: { row, col } };
  else ntSelection.focus = { row, col };
  paintNtSelection();
}

function ntFillValue(field, values, offset) {
  if (field === "site" && values.length >= 2 && values.every((value) => Number.isFinite(Number(value)))) {
    const step = (Number(values[values.length - 1]) - Number(values[0])) / (values.length - 1);
    return String(Number(values[values.length - 1]) + (step * offset));
  }
  return String(values[(offset - 1) % values.length] ?? "");
}

function applyNtFill() {
  if (!ntFillDrag || !currentEntity.ntRows?.length) return;
  const { source, targetRow } = ntFillDrag;
  ntFillDrag = null;
  if (targetRow === source.bottom) return;

  if (targetRow > source.bottom) {
    for (let row = source.bottom + 1; row <= targetRow; row += 1) {
      for (let col = source.left; col <= source.right; col += 1) {
        const values = currentEntity.ntRows.slice(source.top, source.bottom + 1)
          .map((item) => item[NT_FIELDS[col]]);
        currentEntity.ntRows[row][NT_FIELDS[col]] = ntFillValue(
          NT_FIELDS[col], values, row - source.bottom,
        );
      }
    }
    ntSelection = {
      anchor: { row: source.top, col: source.left },
      focus: { row: targetRow, col: source.right },
    };
  } else if (targetRow < source.top) {
    for (let row = source.top - 1; row >= targetRow; row -= 1) {
      for (let col = source.left; col <= source.right; col += 1) {
        const field = NT_FIELDS[col];
        const values = currentEntity.ntRows.slice(source.top, source.bottom + 1)
          .map((item) => item[field]);
        if (field === "site" && values.length >= 2 && values.every((value) => Number.isFinite(Number(value)))) {
          const step = (Number(values[values.length - 1]) - Number(values[0])) / (values.length - 1);
          currentEntity.ntRows[row][field] = String(Number(values[0]) - (step * (source.top - row)));
        } else {
          const index = values.length - 1 - ((source.top - row - 1) % values.length);
          currentEntity.ntRows[row][field] = String(values[index] ?? "");
        }
      }
    }
    ntSelection = {
      anchor: { row: targetRow, col: source.left },
      focus: { row: source.bottom, col: source.right },
    };
  }
  renderNtGrid(currentEntity.ntRows, true);
}

function renderNtGrid(rows, keepSelection = false) {
  currentEntity.ntRows = rows;
  if (!keepSelection) ntSelection = null;
  const body = document.querySelector("#ntGrid tbody");
  body.innerHTML = "";
  rows.forEach((row, index) => {
    const tr = document.createElement("tr");
    NT_FIELDS.forEach((field, colIndex) => {
      const td = document.createElement("td");
      td.dataset.row = index;
      td.dataset.col = colIndex;
      const input = document.createElement("input");
      input.value = row[field] ?? "";
      input.addEventListener("input", () => { rows[index][field] = input.value; });
      td.addEventListener("mousedown", (event) => {
        if (event.target.classList.contains("nt-fill-handle")) return;
        ntSelecting = true;
        selectNtCell(index, colIndex, event.shiftKey);
      });
      td.addEventListener("mouseenter", () => {
        if (ntFillDrag) {
          ntFillDrag.targetRow = index;
        } else if (ntSelecting && ntSelection) {
          ntSelection.focus = { row: index, col: colIndex };
          paintNtSelection();
        }
      });
      td.appendChild(input);
      tr.appendChild(td);
    });
    body.appendChild(tr);
  });
  paintNtSelection();
  $("ntSummary").textContent = rows.length
    ? `${rows.length} positions (${rows[0].site} … ${rows[rows.length - 1].site})`
    : "no numbering yet — it will default to 1-based";
}

document.addEventListener("mouseup", () => {
  ntSelecting = false;
  applyNtFill();
});

$("ntGridWrap").addEventListener("copy", (event) => {
  const range = normalizedNtSelection();
  if (!range) return;
  const text = [];
  for (let row = range.top; row <= range.bottom; row += 1) {
    text.push(NT_FIELDS.slice(range.left, range.right + 1)
      .map((field) => currentEntity.ntRows[row][field] ?? "").join("\t"));
  }
  event.clipboardData.setData("text/plain", text.join("\n"));
  event.preventDefault();
});

$("ntGridWrap").addEventListener("paste", (event) => {
  const range = normalizedNtSelection();
  if (!range) return;
  const pasted = event.clipboardData.getData("text/plain").replace(/\r/g, "")
    .replace(/\n$/, "").split("\n").map((line) => line.split("\t"));
  pasted.forEach((values, rowOffset) => {
    const row = range.top + rowOffset;
    if (row >= currentEntity.ntRows.length) return;
    values.forEach((value, colOffset) => {
      const col = range.left + colOffset;
      if (col < NT_FIELDS.length) currentEntity.ntRows[row][NT_FIELDS[col]] = value;
    });
  });
  const bottom = Math.min(currentEntity.ntRows.length - 1, range.top + pasted.length - 1);
  const right = Math.min(NT_FIELDS.length - 1, range.left + Math.max(...pasted.map((row) => row.length)) - 1);
  ntSelection = { anchor: { row: range.top, col: range.left }, focus: { row: bottom, col: right } };
  renderNtGrid(currentEntity.ntRows, true);
  event.preventDefault();
});

$("ntDefaultBtn").addEventListener("click", async () => {
  const revision = ++ntDetectionRevision;
  const sequence = $("entityForm").querySelector('[name="sequence"]')?.value.trim();
  if (!sequence) return toast("Enter the sequence first.", "err");
  try {
    const data = await api(`/api/constructs/nt_rows?sequence=${encodeURIComponent(sequence)}`);
    if (revision !== ntDetectionRevision) return;
    renderNtGrid(data.nt_rows);
  } catch (e) { toast(e.message, "err"); }
});

$("ntCopyBtn").addEventListener("click", async () => {
  const revision = ++ntDetectionRevision;
  const from = $("ntCopyFrom").value.trim();
  if (!from) return;
  const sequence = $("entityForm").querySelector('[name="sequence"]')?.value.trim();
  if (!sequence) return toast("Enter the sequence first.", "err");
  try {
    const data = await api(`/api/constructs/nt_rows?disp_name=${encodeURIComponent(from)}&sequence=${encodeURIComponent(sequence)}`);
    if (revision !== ntDetectionRevision) return;
    renderNtGrid(data.nt_rows);
    toast(`Copied numbering and primer-site labels from ${from}; kept bases from the sequence above.`, "ok");
  } catch (e) { toast(e.message, "err"); }
});

$("entityForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const record = {};
  $("entityFields").querySelectorAll("input,textarea").forEach((el) => { record[el.name] = el.value; });
  try {
    const data = await post("/api/entities", {
      entity_type: currentEntity.type,
      record,
      nt_rows: currentEntity.type === "construct" ? currentEntity.ntRows : null,
    });
    render(data.state);
    $("entityModal").close();
    toast("Created.", "ok");
    queueIndex += 1;
    const remaining = (S.validation.resolution_queue || []);
    if (remaining.length) {
      queue = remaining;
      setTimeout(() => openEntityWizard(remaining[0].entity_type, remaining[0].value), 220);
    }
  } catch (e) {
    $("entityError").textContent = e.message;
  }
});

document.querySelectorAll("[data-new-entity]").forEach((btn) =>
  btn.addEventListener("click", () => { queue = []; openEntityWizard(btn.dataset.newEntity, ""); })
);

/* ---------------------------------------------------------------- rows */

$("addRowBtn").addEventListener("click", async () => {
  const d = await post("/api/rows/add", { count: 1 });
  render(d.state);
});

$("delRowBtn").addEventListener("click", async () => {
  const uids = [...selectedRowUids];
  if (!uids.length) return toast("Select some rows first.", "err");
  const d = await post("/api/rows/delete", { uids });
  selectedRowUids = new Set();
  render(d.state);
  toast(`${d.result.removed} row(s) removed.`, "ok");
});

/* ---------------------------------------------------------------- generate */

function showGenerateCompletionActions(completed) {
  $("generateModeControls").classList.toggle("hidden", completed);
  $("reviewBackBtn").classList.toggle("hidden", completed);
  $("confirmGenerateBtn").classList.toggle("hidden", completed);
  $("importBtn").classList.toggle("hidden", !completed);
  $("importBtn").disabled = false;
  $("continueCreatingBtn").classList.toggle("hidden", !completed);
  $("shutdownBtn").classList.toggle("hidden", !completed);
}

$("generateBtn").addEventListener("click", () => {
  showGenerateCompletionActions(false);
  const v = S.validation;
  const counts = Object.entries(S.staged || {}).map(([t, r]) => `${r.length} ${t.replace("_", " ")}${r.length === 1 ? "" : "s"}`);
  $("reviewBody").innerHTML = `
    <div class="review-block">
      <h4>About to create</h4>
      ${S.rows.length} sample${S.rows.length === 1 ? "" : "s"}${counts.length ? ", plus " + counts.join(", ") : ""}.
    </div>
    <div class="review-block">
      <h4>Into</h4>
      <code>${S.inputs_store}</code>
    </div>
    ${v.warning_count ? `<div class="review-block"><h4>Worth knowing</h4>${
      v.issues.filter((i) => i.severity === "warning").map((i) => i.message).join("<br>")
    }</div>` : ""}`;
  $("reviewModal").showModal();
});

$("confirmGenerateBtn").addEventListener("click", async () => {
  try {
    const data = await post("/api/generate", { mode: $("csvOnlyMode").checked ? "csv" : "hybrid" });
    render(data.state);
    const r = data.result;
    $("reviewBody").innerHTML = `
      <div class="review-block"><h4>Written</h4>${r.written.map((w) => `<code>${w}</code>`).join("")}</div>
      <div class="review-block"><h4>Run it</h4>${r.commands.map((c) => `<code>${c}</code>`).join("")}</div>
      <div class="review-block"><h4>What next?</h4>Keep this helper open to create more samples, or close it and shut down the local server to return to the NERD CLI.</div>`;
    showGenerateCompletionActions(true);
    toast(`Config files written for ${r.sample_count} samples.`, "ok");
  } catch (e) { toast(e.message, "err"); }
});

$("importBtn").addEventListener("click", async () => {
  // Runs the create task on the configs just written (as `nerd run create`
  // would) and shows what it imported, or why it imported nothing.
  const button = $("importBtn");
  button.disabled = true;
  try {
    const data = await post("/api/import");
    const outcomes = data.outcomes.map((o) => {
      const counts = Object.entries(o.counts || {}).filter(([, n]) => n).map(([k, n]) => `${n} ${k.replace(/_/g, " ")}`);
      const issues = (o.issues || []).map((i) => `<li>${i.severity}: ${i.line}${i.hint && i.severity === "error" ? ` <em>(${i.hint})</em>` : ""}</li>`).join("");
      return `<div class="review-block"><h4>${o.config}: ${o.status}${o.task_id ? ` (task ${o.task_id})` : ""}</h4>
        ${counts.length ? "New: " + counts.join(", ") : "Nothing new."}${o.error ? `<br>${o.error}` : ""}
        ${issues ? `<ul>${issues}</ul>` : ""}</div>`;
    }).join("");
    $("reviewBody").innerHTML = outcomes;
    render(data.state);
    toast(data.ok ? "Imported into the experiment." : "Nothing was imported; see the issues.", data.ok ? "ok" : "err");
  } catch (e) {
    button.disabled = false;
    toast(e.message, "err");
  }
});

$("continueCreatingBtn").addEventListener("click", () => {
  $("reviewModal").close();
  toast("Ready to create more samples.", "info");
});

$("shutdownBtn").addEventListener("click", async () => {
  const button = $("shutdownBtn");
  button.disabled = true;
  button.textContent = "Closing…";
  try {
    await post("/api/shutdown");
    $("reviewBody").innerHTML = `
      <div class="review-block"><h4>Finished</h4>The sample-input server has stopped. You can return to the NERD CLI.</div>`;
    window.close();
    setTimeout(() => {
      if (!window.closed) {
        document.body.innerHTML = `<main class="closed-page"><h2>NERD sample helper closed</h2><p>The server has stopped and the CLI is ready. You can close this tab.</p></main>`;
      }
    }, 250);
  } catch (e) {
    button.disabled = false;
    button.textContent = "Close and return to CLI";
    toast(e.message, "err");
  }
});

/* ------------------------------------------------------- reaction groups */

$("deriveGroupsBtn").addEventListener("click", () => deriveGroups(false));
$("relabelBtn").addEventListener("click", () => deriveGroups(true));

async function deriveGroups(relabel) {
  try {
    const data = await post("/api/groups/derive", {
      label_template: $("labelTemplate").value.trim() || null,
      relabel_all: relabel,
    });
    render(data.state);
    const r = data.result;
    let msg = `${r.groups} timecourse${r.groups === 1 ? "" : "s"} found`;
    if (r.times_written) msg += `, ${r.times_written} reaction time(s) filled`;
    const pending = (r.groups_without_ladder || []).length;
    if (pending) msg += `. ${pending} still need times.`;
    $("groupResult").textContent = msg;
    toast(msg, pending ? "info" : "ok");
  } catch (e) { toast(e.message, "err"); }
}

function ladderOptions(selectedId) {
  const opts = ['<option value="">— pick a ladder —</option>'];
  (S.ladders || []).forEach((l) => {
    const sel = l.id === selectedId ? " selected" : "";
    const suffix = /\(\s*\d+\s*tp\s*\)/i.test(l.name) ? "" : ` (${l.points.length} tp)`;
    opts.push(`<option value="${l.id}"${sel}>${l.name}${suffix}</option>`);
  });
  return opts.join("");
}

function renderGroups() {
  const body = $("groupRows");
  if (!body) return;
  const groups = S.groups || [];
  $("groupCount").textContent = groups.length || "";
  $("labelTemplate").value = S.label_template || "{temperature}_{n}";
  body.innerHTML = "";

  if (!groups.length) {
    body.innerHTML = `<tr><td colspan="6" class="hint">
      No timecourses yet. Fill in buffer, replicate, temperature and construct
      (from the name pattern or a bulk fill), then click “Find timecourses”.</td></tr>`;
    renderLadders();
    return;
  }

  groups.forEach((g) => {
    const tr = document.createElement("tr");
    if (g.needs_ladder || g.ladder_too_short) tr.className = "needs-ladder";

    const label = document.createElement("td");
    const input = document.createElement("input");
    input.className = "label-in";
    input.value = g.label || "";
    input.title = "reaction_group label written to the sheet";
    input.addEventListener("change", async () => {
      try {
        const d = await post("/api/groups/update", { key_id: g.key_id, label: input.value });
        render(d.state);
      } catch (e) { toast(e.message, "err"); }
    });
    label.appendChild(input);

    const cond = document.createElement("td");
    cond.className = "cond";
    cond.textContent = (S.group_key_columns || [])
      .map((c) => g.fields[c]).filter(Boolean).join(" · ");

    const count = document.createElement("td");
    count.textContent = g.row_count;

    const tps = document.createElement("td");
    tps.innerHTML = g.timepoints.length
      ? `<span class="tp-chips">${g.timepoints.map((t) => `<span class="tp-chip">tp${t}</span>`).join("")}</span>`
      : `<span class="hint">none in names</span>`;

    const times = document.createElement("td");
    const sel = document.createElement("select");
    sel.className = "input input-sm";
    sel.innerHTML = ladderOptions(g.ladder_id);
    sel.addEventListener("change", async () => {
      try {
        const d = await post("/api/groups/update", sel.value
          ? { key_id: g.key_id, ladder_id: sel.value }
          : { key_id: g.key_id, clear_ladder: true });
        render(d.state);
      } catch (e) { toast(e.message, "err"); }
    });
    times.appendChild(sel);
    const shown = document.createElement("div");
    shown.className = "times-cell" + (g.ladder_points.length ? "" : " empty");
    shown.textContent = g.ladder_points.length
      ? g.ladder_points.map(fmtSeconds).join(", ")
      : (g.timepoints.length ? "needs times" : "");
    if (g.ladder_too_short) {
      shown.classList.add("empty");
      shown.textContent += ` — only ${g.ladder_points.length} times for tp${g.max_timepoint}`;
    }
    times.appendChild(shown);

    const actions = document.createElement("td");
    const quick = document.createElement("button");
    quick.className = "btn btn-ghost btn-sm";
    quick.textContent = g.ladder_points.length ? "edit times" : "enter times";
    quick.onclick = () => promptLadder(g);
    actions.appendChild(quick);

    tr.append(label, cond, count, tps, times, actions);
    body.appendChild(tr);
  });
  renderLadders();
}

function fmtSeconds(value) {
  const n = Number(value);
  if (!isFinite(n)) return String(value);
  if (n >= 3600 && n % 3600 === 0) return `${n / 3600}h`;
  if (n >= 60 && n % 60 === 0) return `${n / 60}m`;
  return `${n}s`;
}

async function promptLadder(g) {
  const current = g.ladder_points.map((p) => p).join(", ");
  const text = window.prompt(
    `Reaction times for ${g.label} — ${g.timepoints.length ? "tp" + g.timepoints.join(", tp") : "no timepoints found"}\n\n` +
    `One per timepoint, in order. Bare numbers are seconds; you can also write 5min or 1h.`,
    current
  );
  if (text === null) return;
  try {
    const data = await post("/api/ladders", {
      ladder_id: g.ladder_id || null,
      name: g.ladder_id ? "" : g.label,
      text,
      assign_to: [g.key_id],
    });
    render(data.state);
    const r = data.result;
    toast(`${r.ladder.points.length} times saved${r.times_written ? `, ${r.times_written} row(s) updated` : ""}.`, "ok");
  } catch (e) { toast(e.message, "err"); }
}

function renderLadders() {
  const list = $("ladderList");
  if (!list) return;
  const ladders = S.ladders || [];
  list.innerHTML = "";
  if (!ladders.length) {
    list.innerHTML = `<span class="hint">None yet. Save one here and reuse it across groups — in a real run a handful of ladders usually cover everything.</span>`;
    return;
  }
  ladders.forEach((l) => {
    const used = (S.groups || []).filter((g) => g.ladder_id === l.id).length;
    const item = document.createElement("div");
    item.className = "ladder-item";
    item.innerHTML = `<b>${l.name}</b> <span class="hint">· ${used} group${used === 1 ? "" : "s"}</span>
      <span class="pts${l.monotonic ? "" : " bad"}">${l.points.map(fmtSeconds).join(", ")}${
        l.monotonic ? "" : "  ⚠ not increasing"}</span>`;
    const del = document.createElement("button");
    del.textContent = "×";
    del.title = "Delete ladder";
    del.onclick = async () => {
      try { render((await api(`/api/ladders/${l.id}`, { method: "DELETE" })).state); }
      catch (e) { toast(e.message, "err"); }
    };
    item.prepend(del);
    list.appendChild(item);
  });
}

$("newLadderBtn").addEventListener("click", async () => {
  try {
    const data = await post("/api/ladders", {
      name: $("newLadderName").value.trim() || "ladder",
      text: $("newLadderTimes").value,
    });
    render(data.state);
    $("newLadderName").value = ""; $("newLadderTimes").value = "";
    toast(`Ladder saved with ${data.result.ladder.points.length} timepoints.`, "ok");
  } catch (e) { toast(e.message, "err"); }
});

$("gridApplyBtn").addEventListener("click", async () => {
  try {
    const data = await post("/api/ladders/grid", {
      text: $("gridPaste").value,
      key_ids: (S.groups || []).map((g) => g.key_id),
    });
    render(data.state);
    const r = data.result;
    const msg = `${r.ladders_created} new ladder(s), ${r.ladders_reused} reused, ${r.times_written} row(s) filled.`;
    $("groupResult").textContent = msg;
    toast(msg, "ok");
    $("gridPaste").value = "";
  } catch (e) { toast(e.message, "err"); }
});

/* ---------------------------------------------------------------- init */

(async function init() {
  entitySchema = await api("/api/entities/schema");
  try {
    const state = await api("/api/state");
    configureMode(state.mode);
    if (state.mode === "create") {
      initTable();
      await loadTokens();
    }
    if (state.connected) {
      $("experimentDir").value = state.experiment_dir || "";
      $("labelInput").value = state.label || "";
      $("connectStatus").textContent = "connected";
      $("connectStatus").className = "pill pill-ok";
      render(state);
    } else {
      if (state.mode === "create") openPanel("ingestPanel");
    }
  } catch (e) { /* not connected yet */ }
})();
