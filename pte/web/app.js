// PTE Workbench: Main Zero-Build ES Module SPA Controller
import {
  api,
  downloadBlob,
  escapeHtml,
  formatConfidence,
  formatDuration,
  formatValue,
} from "./api_client.js";
import { createBatchView } from "./batch_view.js";
import { createQualityView } from "./charts.js";
import { createInspector } from "./inspector.js";

const STAGES = ["R0", "R1", "R2", "R3", "R4", "R5", "R6"];
const REJECT_BADGE_CLASS = {
  sibling: "badge-warn",
  copy_chain: "badge-warn",
  variant_mismatch: "badge-conflict",
  challenge: "badge-conflict",
  negative_evidence: "badge-conflict",
  low_match: "badge-neutral",
  fetch_failed: "badge-neutral",
};

const state = {
  activeTab: "resolve",
  runs: [],
  categories: [],
  selectedCategoryId: null,
  currentDoc: null,
  currentRunId: null,
  currentPkgHit: false,
  statusFilter: "all",
  visibleRows: [],
  selectedRowIndex: -1,
  selectedFieldRef: null, // { section, key }
  abortController: null,
  timelineEvents: [],
  activeStageIndex: -1,
  qualityLoaded: false,
};

// DOM references
const themeToggleBtn = document.getElementById("theme-toggle");
const mcpOpenBtn = document.getElementById("mcp-open-btn");
const mcpModal = document.getElementById("mcp-modal");
const mcpCloseBtn = document.getElementById("mcp-close-btn");
const mcpRefreshBtn = document.getElementById("mcp-refresh-btn");
const mcpTargetsList = document.getElementById("mcp-targets-list");
const mcpSnippetCode = document.getElementById("mcp-snippet-code");
const mcpCopySnippetBtn = document.getElementById("mcp-copy-snippet-btn");
const healthBadge = document.getElementById("health-badge");
const toastContainer = document.getElementById("toast-container");
const chartTooltip = document.getElementById("chart-tooltip");

const tabButtons = document.querySelectorAll(".tab-btn[data-tab]");
const tabPanels = {
  resolve: document.getElementById("panel-resolve"),
  batch: document.getElementById("panel-batch"),
  quality: document.getElementById("panel-quality"),
  ontology: document.getElementById("panel-ontology"),
};

// Resolve elements
const runsListEl = document.getElementById("runs-list");
const runsSearchEl = document.getElementById("runs-search");
const runsRefreshBtn = document.getElementById("runs-refresh-btn");
const resolveForm = document.getElementById("resolve-form");
const queryInput = document.getElementById("query-input");
const modeSelect = document.getElementById("mode-select");
const categorySelect = document.getElementById("category-select");
const usePkgToggle = document.getElementById("use-pkg-toggle");
const judgeToggle = document.getElementById("judge-toggle");
const schemaToggleBtn = document.getElementById("schema-toggle-btn");
const schemaPanel = document.getElementById("schema-panel");
const schemaInput = document.getElementById("schema-input");
const resolveSubmitBtn = document.getElementById("resolve-submit-btn");
const resolveCancelBtn = document.getElementById("resolve-cancel-btn");

const stageRailEl = document.getElementById("stage-rail");
const runIdLabel = document.getElementById("run-id-label");
const pkgHitBadge = document.getElementById("pkg-hit-badge");
const closedCounterEl = document.getElementById("closed-counter");
const timelineDetails = document.getElementById("timeline-details");
const timelineCountEl = document.getElementById("timeline-count");
const timelineBodyEl = document.getElementById("timeline-body");

const resultsTbody = document.getElementById("results-tbody");
const filterChipBtns = document.querySelectorAll(".chip-btn[data-status-filter]");
const exportGoldenBtn = document.getElementById("export-golden-btn");
const downloadJsonBtn = document.getElementById("download-json-btn");

// Ontology elements
const ontologyVersionBadge = document.getElementById("ontology-version-badge");
const ontologySearchEl = document.getElementById("ontology-search");
const ontologyListEl = document.getElementById("ontology-list");
const ontologyDetailEl = document.getElementById("ontology-detail");

// Toasts
function notify(message, type = "info") {
  const el = document.createElement("div");
  el.className = "toast";
  if (type === "ok") el.classList.add("is-ok");
  else if (type === "err") el.classList.add("is-err");
  else if (type === "warn") el.classList.add("is-warn");
  el.textContent = message;
  toastContainer.appendChild(el);
  setTimeout(() => {
    el.remove();
  }, 4200);
}

// Theme
function applyTheme(theme) {
  const eff = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", eff);
  themeToggleBtn.textContent = eff === "dark" ? "Світла тема" : "Темна тема";
  themeToggleBtn.setAttribute("aria-pressed", eff === "dark" ? "true" : "false");
  try {
    localStorage.setItem("pte_theme", eff);
  } catch {
    // ignore storage quota errors
  }
}

function initTheme() {
  let saved = null;
  try {
    saved = localStorage.getItem("pte_theme");
  } catch {
    saved = null;
  }
  if (saved === "dark" || saved === "light") {
    applyTheme(saved);
  } else {
    const prefersDark = window.matchMedia?.("(prefers-color-scheme: dark)").matches;
    applyTheme(prefersDark ? "dark" : "light");
  }
}

themeToggleBtn.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme");
  applyTheme(current === "dark" ? "light" : "dark");
});

// Views
const inspector = createInspector({
  drawerEl: document.getElementById("evidence-drawer"),
  bodyEl: document.getElementById("inspector-body"),
  closeBtn: document.getElementById("inspector-close-btn"),
  notify,
  onConfirmed(resp, fullKey) {
    if (resp?.document) {
      state.currentDoc = resp.document;
    } else if (resp?.updated_field && state.currentDoc) {
      const [sec, key] = fullKey.split(".");
      if (sec && key) {
        if (!state.currentDoc[sec]) state.currentDoc[sec] = {};
        state.currentDoc[sec][key] = resp.updated_field;
      }
    }
    renderResultsTable();
    // Re-render inspector on the same field with fresh data
    const matchRow = state.visibleRows.find(
      (r) => `${r.section}.${r.key}` === fullKey
    );
    if (matchRow) {
      inspector.render(matchRow, { runId: state.currentRunId });
    }
  },
});

const batchView = createBatchView({
  containerEl: document.getElementById("batch-container"),
  notify,
  onOpenRun({ runId, query }) {
    switchTab("resolve");
    if (runId) {
      openRunById(runId);
    } else if (query) {
      queryInput.value = query;
      queryInput.focus();
    }
  },
});

const qualityView = createQualityView({
  containerEl: document.getElementById("quality-container"),
  tooltipEl: chartTooltip,
  notify,
});

// Routing
function parseTabFromHash() {
  const hash = window.location.hash || "";
  const m = /tab=([a-z]+)/i.exec(hash);
  const candidate = m ? m[1].toLowerCase() : "resolve";
  return Object.prototype.hasOwnProperty.call(tabPanels, candidate) ? candidate : "resolve";
}

function switchTab(tab, updateHash = true) {
  const target = Object.prototype.hasOwnProperty.call(tabPanels, tab) ? tab : "resolve";
  state.activeTab = target;
  tabButtons.forEach((btn) => {
    const isSel = btn.getAttribute("data-tab") === target;
    btn.setAttribute("aria-selected", isSel ? "true" : "false");
  });
  Object.entries(tabPanels).forEach(([key, panel]) => {
    panel.hidden = key !== target;
  });
  if (updateHash && window.location.hash !== `#tab=${target}`) {
    window.location.hash = `#tab=${target}`;
  }
  if (target === "quality" && !state.qualityLoaded) {
    state.qualityLoaded = true;
    qualityView.load();
  }
}

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab")));
});

window.addEventListener("hashchange", () => {
  switchTab(parseTabFromHash(), false);
});

// Keyboard shortcuts
document.addEventListener("keydown", (e) => {
  const tag = (e.target?.tagName || "").toLowerCase();
  const isTyping = tag === "input" || tag === "textarea" || tag === "select";

  if (e.key === "/" && !isTyping && state.activeTab === "resolve") {
    e.preventDefault();
    queryInput.focus();
    queryInput.select();
    return;
  }

  if (e.key === "Escape") {
    if (mcpModal && !mcpModal.hidden) {
      closeMcpModal();
      return;
    }
    inspector.closeDrawer();
    return;
  }

  if (!isTyping && state.activeTab === "resolve" && state.visibleRows.length > 0) {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      const next = Math.min(state.visibleRows.length - 1, state.selectedRowIndex + 1);
      selectRow(next, false);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      const prev = Math.max(0, state.selectedRowIndex - 1);
      selectRow(prev, false);
    } else if (e.key === "Enter" && state.selectedRowIndex >= 0) {
      e.preventDefault();
      selectRow(state.selectedRowIndex, true);
    }
  }
});

// Health
async function checkHealth() {
  try {
    const h = await api.getHealth();
    healthBadge.textContent = h.offline ? "API: offline-режим" : "API: online";
    healthBadge.className = "health-badge is-ok";
    if (h.ontology_version) {
      ontologyVersionBadge.textContent = `v${h.ontology_version}`;
    }
  } catch {
    healthBadge.textContent = "API: недоступне";
    healthBadge.className = "health-badge is-err";
  }
}

// Ontology loading & Tab 4
async function loadOntology() {
  try {
    const data = await api.getOntology();
    const version = data.ontology_version || "?";
    ontologyVersionBadge.textContent = `v${version}`;
    const cats = Array.isArray(data.categories) ? data.categories : [];
    state.categories = cats.map((c) => (typeof c === "string" ? { id: c } : c));

    // Populate category dropdown on Resolve tab
    categorySelect.innerHTML = '<option value="">Автовизначення</option>';
    for (const c of state.categories) {
      const id = c.id || c.name || String(c);
      const opt = document.createElement("option");
      opt.value = id;
      opt.textContent = c.label || c.title || id;
      categorySelect.appendChild(opt);
    }

    renderOntologyList();
    if (state.categories.length && !state.selectedCategoryId) {
      selectOntologyCategory(state.categories[0].id || state.categories[0].name);
    }
  } catch (err) {
    ontologyListEl.innerHTML = `<li class="empty-hint">Помилка завантаження онтології: ${escapeHtml(err.message)}</li>`;
  }
}

function renderOntologyList() {
  const q = (ontologySearchEl.value || "").trim().toLowerCase();
  const filtered = state.categories.filter((c) => {
    const id = String(c.id || c.name || "");
    const label = String(c.label || c.title || "");
    return !q || id.toLowerCase().includes(q) || label.toLowerCase().includes(q);
  });

  if (!filtered.length) {
    ontologyListEl.innerHTML = '<li class="empty-hint">Категорій не знайдено.</li>';
    return;
  }

  ontologyListEl.innerHTML = filtered
    .map((c) => {
      const id = c.id || c.name || String(c);
      const active = id === state.selectedCategoryId;
      return `
        <li>
          <button type="button" class="run-item-btn ${active ? "is-active" : ""}" data-cat-id="${escapeHtml(id)}">
            <span class="run-item-query">${escapeHtml(id)}</span>
            ${c.extends ? `<span class="run-item-meta"><span>extends: ${escapeHtml(c.extends)}</span></span>` : ""}
          </button>
        </li>
      `;
    })
    .join("");

  ontologyListEl.querySelectorAll("button[data-cat-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectOntologyCategory(btn.getAttribute("data-cat-id"));
    });
  });
}

ontologySearchEl.addEventListener("input", renderOntologyList);

async function selectOntologyCategory(catId) {
  if (!catId) return;
  state.selectedCategoryId = catId;
  renderOntologyList();
  ontologyDetailEl.innerHTML = '<p class="empty-hint">Завантаження схеми категорії...</p>';
  try {
    const schema = await api.getOntologyCategory(catId);
    const attrs = schema.attributes || schema.fields || {};
    const attrEntries = Array.isArray(attrs)
      ? attrs.map((a) => [a.key || a.name, a])
      : Object.entries(attrs);
    const variantAxes = schema.variant_axes || [];
    const keywords = schema.keywords || [];
    const discFields = schema.discriminative_fields || [];

    const axesHtml = (Array.isArray(variantAxes) ? variantAxes : Object.keys(variantAxes)).length
      ? `<div class="tag-list">${(Array.isArray(variantAxes) ? variantAxes : Object.keys(variantAxes))
          .map((a) => `<span class="badge badge-single_source">${escapeHtml(typeof a === "object" ? a.name || JSON.stringify(a) : a)}</span>`)
          .join("")}</div>`
      : '<span class="meta-label">не задано</span>';

    const keywordsHtml = keywords.length
      ? `<div class="tag-list">${keywords.map((k) => `<span class="badge badge-neutral">${escapeHtml(k)}</span>`).join("")}</div>`
      : '<span class="meta-label">не задано</span>';

    const discHtml = discFields.length
      ? `<div class="tag-list">${discFields.map((k) => `<span class="badge badge-warn">${escapeHtml(k)}</span>`).join("")}</div>`
      : '<span class="meta-label">не задано</span>';

    const rowsHtml = attrEntries.length
      ? attrEntries
          .map(([key, spec]) => {
            const s = spec || {};
            const kind = s.kind || s.type || "string";
            const unit = s.unit || (Array.isArray(s.units) ? s.units.join(", ") : "–");
            const synonyms = Array.isArray(s.synonyms)
              ? s.synonyms.join(", ")
              : typeof s.synonyms === "object" && s.synonyms
              ? Object.values(s.synonyms).flat().slice(0, 8).join(", ")
              : "–";
            return `
              <tr>
                <td class="field-name">${escapeHtml(key)}</td>
                <td><span class="badge badge-neutral">${escapeHtml(kind)}</span></td>
                <td class="mono-meta">${escapeHtml(unit)}</td>
                <td>${escapeHtml(synonyms || "–")}</td>
              </tr>
            `;
          })
          .join("")
      : '<tr><td colspan="4" class="empty-cell">Атрибутів у цій категорії не визначено.</td></tr>';

    ontologyDetailEl.innerHTML = `
      <div class="section-stack">
        <div class="results-toolbar">
          <div>
            <h2 class="chart-title" style="margin:0;">${escapeHtml(catId)}</h2>
            <p class="chart-subtitle">${schema.extends ? `Наслідує: ${escapeHtml(schema.extends)}` : "Базова категорія"}</p>
          </div>
          <span class="badge badge-neutral tabular">${attrEntries.length} атрибутів</span>
        </div>

        <div class="kv-grid">
          <div>
            <span class="kv-label">Осі варіантів (variant_axes)</span>
            ${axesHtml}
          </div>
          <div>
            <span class="kv-label">Розрізнювальні поля (discriminative_fields)</span>
            ${discHtml}
          </div>
          <div style="grid-column: 1 / -1;">
            <span class="kv-label">Ключові слова (keywords)</span>
            ${keywordsHtml}
          </div>
        </div>

        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th scope="col">Атрибут</th>
                <th scope="col">Тип</th>
                <th scope="col">Одиниці</th>
                <th scope="col">Синоніми</th>
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
      </div>
    `;
  } catch (err) {
    ontologyDetailEl.innerHTML = `<p class="empty-hint" style="color:var(--err-text);">Помилка: ${escapeHtml(err.message)}</p>`;
  }
}

// Recent runs history
async function loadRuns() {
  const q = (runsSearchEl.value || "").trim();
  try {
    const data = await api.getRuns({ limit: 30, q });
    state.runs = Array.isArray(data?.runs) ? data.runs : [];
    renderRunsList();
  } catch {
    runsListEl.innerHTML = '<li class="empty-hint">Історія /runs стане доступна після оновлення API.</li>';
  }
}

function renderRunsList() {
  if (!state.runs.length) {
    runsListEl.innerHTML = '<li class="empty-hint">Немає збережених прогонів.</li>';
    return;
  }
  runsListEl.innerHTML = state.runs
    .map((r) => {
      const rid = r.run_id || "";
      const active = rid === state.currentRunId;
      return `
        <li>
          <button type="button" class="run-item-btn ${active ? "is-active" : ""}" data-run-id="${escapeHtml(rid)}">
            <span class="run-item-query">${escapeHtml(r.query || rid)}</span>
            <span class="run-item-meta">
              <span>${escapeHtml(r.mode || "standard")}</span>
              <span>${escapeHtml(formatDuration(r.duration_ms))}</span>
            </span>
          </button>
        </li>
      `;
    })
    .join("");

  runsListEl.querySelectorAll("button[data-run-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      openRunById(btn.getAttribute("data-run-id"));
    });
  });
}

runsRefreshBtn.addEventListener("click", loadRuns);
let runsSearchTimer = null;
runsSearchEl.addEventListener("input", () => {
  clearTimeout(runsSearchTimer);
  runsSearchTimer = setTimeout(loadRuns, 220);
});

// Normalize /explain/{run_id} into document shape
function normalizeExplainToDoc(exp) {
  const core = {};
  const attributes = {};
  for (const [fullKey, val] of Object.entries(exp.fields || {})) {
    if (fullKey.startsWith("core.")) {
      core[fullKey.slice(5)] = val;
    } else if (fullKey.startsWith("attributes.")) {
      attributes[fullKey.slice(11)] = val;
    } else {
      attributes[fullKey] = val;
    }
  }
  return {
    identity: exp.identity || {},
    core,
    attributes,
    extra: exp.extra || {},
    warnings: exp.warnings || [],
    meta: {
      run_id: exp.run_id,
      mode: exp.mode,
      duration_ms: exp.duration_ms,
      cost_usd: exp.cost_usd,
    },
  };
}

async function openRunById(runId) {
  if (!runId) return;
  try {
    const exp = await api.explainRun(runId);
    state.currentRunId = exp.run_id || runId;
    state.currentPkgHit = Boolean(exp.served_from_pkg);
    state.currentDoc = normalizeExplainToDoc(exp);
    queryInput.value = exp.query || "";
    updatePipelineMeta();
    setStageState(6, "done");

    // Populate timeline from trace
    state.timelineEvents = [];
    for (const q of exp.queries || []) {
      state.timelineEvents.push({
        type: "query_dispatched",
        text: `${q.connector || "search"}: ${q.query || ""}`,
        badge: q.purpose || "query",
        badgeClass: "badge-neutral",
      });
    }
    for (const rj of exp.rejected_pages || []) {
      const reason = rj.reason || "rejected";
      state.timelineEvents.push({
        type: "page_rejected",
        text: `${rj.url || ""} ${rj.detail ? `(${rj.detail})` : ""}`,
        badge: reason,
        badgeClass: REJECT_BADGE_CLASS[reason] || "badge-warn",
      });
    }
    for (const rd of exp.rounds_summary || []) {
      state.timelineEvents.push({
        type: "round_completed",
        text: `Раунд ${rd.round ?? ""}: ${JSON.stringify(rd)}`,
        badge: "round",
        badgeClass: "badge-single_source",
      });
    }
    renderTimeline();
    renderResultsTable();
    renderRunsList();
    inspector.clear();
    notify(`Відкрито прогін ${runId}`, "ok");
  } catch (err) {
    notify(`Не вдалося завантажити прогін: ${err.message}`, "err");
  }
}

// Pipeline rail & timeline
function resetPipelineUi() {
  state.timelineEvents = [];
  state.activeStageIndex = -1;
  stageRailEl.querySelectorAll(".stage-step").forEach((el) => {
    el.className = "stage-step";
  });
  pkgHitBadge.hidden = true;
  renderTimeline();
}

function setStageState(stageIdx, mode = "active") {
  state.activeStageIndex = Math.max(state.activeStageIndex, stageIdx);
  stageRailEl.querySelectorAll(".stage-step").forEach((el, idx) => {
    el.className = "stage-step";
    if (mode === "done") {
      el.classList.add("is-done");
    } else if (mode === "error" && idx === stageIdx) {
      el.classList.add("is-error");
    } else if (idx < stageIdx) {
      el.classList.add("is-done");
    } else if (idx === stageIdx) {
      el.classList.add("is-active");
    }
  });
}

function inferStageIndex(stageStr) {
  if (!stageStr) return -1;
  const m = /R([0-6])/i.exec(String(stageStr));
  if (m) return Number(m[1]);
  const s = String(stageStr).toLowerCase();
  if (s.includes("query") || s.includes("parse")) return 0;
  if (s.includes("anchor")) return 1;
  if (s.includes("harvest") || s.includes("fetch")) return 2;
  if (s.includes("extract") || s.includes("claim")) return 3;
  if (s.includes("verify") || s.includes("resolve") || s.includes("judge")) return 4;
  if (s.includes("hole") || s.includes("loop") || s.includes("round")) return 5;
  if (s.includes("out") || s.includes("done") || s.includes("complete")) return 6;
  return -1;
}

function pushTimelineEvent(type, payload) {
  const data = payload?.data || payload || {};
  let text = "";
  let badge = type;
  let badgeClass = "badge-neutral";

  if (type === "page_rejected") {
    const reason = data.reason || "rejected";
    badge = reason;
    badgeClass = REJECT_BADGE_CLASS[reason] || "badge-warn";
    text = `${data.url || ""}${data.detail ? ` (${data.detail})` : ""}`;
  } else if (type === "query_dispatched") {
    badge = data.connector || "query";
    text = data.query || JSON.stringify(data);
  } else if (type === "page_fetched") {
    badge = data.tier ? `Tier ${data.tier}` : "fetched";
    badgeClass = "badge-single_source";
    text = data.url || data.domain || "";
  } else if (type === "round_completed") {
    badge = `R-round ${data.round ?? ""}`.trim();
    badgeClass = "badge-verified";
    text = data.closed !== undefined ? `Закрито полів: ${data.closed}` : JSON.stringify(data);
  } else if (type === "conflict_judged") {
    badge = "LLM Judge";
    badgeClass = "badge-warn";
    text = `${data.field || ""}: ${data.chosen_value ?? data.decision ?? ""}`;
  } else if (type === "pkg_hit") {
    badge = "PKG HIT";
    badgeClass = "badge-single_source";
    text = `Знайдено в Product Knowledge Graph (${data.product_id || ""})`;
    state.currentPkgHit = true;
    pkgHitBadge.hidden = false;
  } else if (type === "run_error" || type === "error") {
    badge = "error";
    badgeClass = "badge-conflict";
    text = data.error || data.message || JSON.stringify(data);
  } else {
    text = data.stage || data.query || data.field || JSON.stringify(data);
  }

  state.timelineEvents.push({ type, text: text.slice(0, 280), badge, badgeClass });
  renderTimeline();
}

function renderTimeline() {
  timelineCountEl.textContent = `${state.timelineEvents.length} подій`;
  if (!state.timelineEvents.length) {
    timelineBodyEl.innerHTML =
      '<p class="empty-hint">Події з\'являться після запуску перевірки або відкриття прогону з історії.</p>';
    return;
  }
  timelineBodyEl.innerHTML = state.timelineEvents
    .slice(-120)
    .reverse()
    .map(
      (ev) => `
      <div class="timeline-entry">
        <div class="timeline-entry-main">${escapeHtml(ev.text)}</div>
        <span class="badge ${ev.badgeClass}">${escapeHtml(ev.badge)}</span>
      </div>
    `
    )
    .join("");
}

function updatePipelineMeta() {
  runIdLabel.textContent = state.currentRunId
    ? `run_id: ${state.currentRunId}`
    : "Очікування запуску";
  pkgHitBadge.hidden = !state.currentPkgHit;
  exportGoldenBtn.disabled = !state.currentRunId;
  downloadJsonBtn.disabled = !state.currentDoc;
}

// Results Table
function buildDocRows(doc) {
  if (!doc) return [];
  const rows = [];
  const identity = doc.identity || {};
  for (const [key, value] of Object.entries(identity)) {
    if (value === null || value === undefined || value === "") continue;
    rows.push({ section: "identity", key, value, status: "identity", confidence: null, sourcesCount: 0, data: null });
  }
  for (const section of ["core", "attributes", "extra"]) {
    const block = doc[section] || {};
    for (const [key, field] of Object.entries(block)) {
      if (!field || typeof field !== "object") continue;
      rows.push({
        section,
        key,
        value: field.value,
        unit: field.unit || "",
        status: field.status || "unknown",
        confidence: field.confidence,
        sourcesCount: Array.isArray(field.sources) ? field.sources.length : 0,
        data: field,
      });
    }
  }
  return rows;
}

function renderResultsTable() {
  const allRows = buildDocRows(state.currentDoc);
  const counts = { all: 0, verified: 0, single_source: 0, conflict: 0, unknown: 0 };
  let totalSpecs = 0;
  let closedSpecs = 0;

  for (const r of allRows) {
    counts.all += 1;
    if (r.section !== "identity") {
      totalSpecs += 1;
      if (r.status === "verified" || r.status === "single_source" || r.status === "inferred") {
        closedSpecs += 1;
      }
    }
    if (Object.prototype.hasOwnProperty.call(counts, r.status)) {
      counts[r.status] += 1;
    }
  }

  document.getElementById("cnt-all").textContent = String(counts.all);
  document.getElementById("cnt-verified").textContent = String(counts.verified);
  document.getElementById("cnt-single_source").textContent = String(counts.single_source);
  document.getElementById("cnt-conflict").textContent = String(counts.conflict);
  document.getElementById("cnt-unknown").textContent = String(counts.unknown);
  closedCounterEl.textContent = `Закрито полів: ${closedSpecs} / ${totalSpecs}`;

  const visible = allRows.filter((r) => {
    if (state.statusFilter === "all") return true;
    return r.status === state.statusFilter;
  });
  state.visibleRows = visible;

  if (!visible.length) {
    resultsTbody.innerHTML = `<tr><td colspan="5" class="empty-cell">${
      allRows.length ? "За обраним статусом полів немає." : "Введіть запит, виберіть пресет або відкрийте попередній прогін із історії."
    }</td></tr>`;
    return;
  }

  resultsTbody.innerHTML = visible
    .map((r, idx) => {
      const isSelected = idx === state.selectedRowIndex;
      const badgeCls =
        r.status === "verified"
          ? "badge-verified"
          : r.status === "single_source" || r.status === "inferred"
          ? "badge-single_source"
          : r.status === "conflict"
          ? "badge-conflict"
          : r.status === "identity"
          ? "badge-neutral"
          : "badge-unknown";
      return `
        <tr data-row-idx="${idx}" class="${isSelected ? "is-selected" : ""}">
          <td>
            <span class="section-tag">${escapeHtml(r.section)}</span>
            <span class="field-name">${escapeHtml(r.key)}</span>
          </td>
          <td class="val-cell">${escapeHtml(formatValue(r.value))}${
            r.unit ? `<span class="val-unit">${escapeHtml(r.unit)}</span>` : ""
          }</td>
          <td><span class="badge ${badgeCls}">${escapeHtml(r.status)}</span></td>
          <td class="num-col">${escapeHtml(formatConfidence(r.confidence))}</td>
          <td class="num-col">${r.section === "identity" ? "–" : escapeHtml(r.sourcesCount)}</td>
        </tr>
      `;
    })
    .join("");

  resultsTbody.querySelectorAll("tr[data-row-idx]").forEach((tr) => {
    tr.addEventListener("click", () => {
      selectRow(Number(tr.getAttribute("data-row-idx")), true);
    });
  });
}

function selectRow(idx, openInspector = true) {
  if (idx < 0 || idx >= state.visibleRows.length) return;
  state.selectedRowIndex = idx;
  const row = state.visibleRows[idx];
  state.selectedFieldRef = { section: row.section, key: row.key };
  resultsTbody.querySelectorAll("tr[data-row-idx]").forEach((tr) => {
    tr.classList.toggle("is-selected", Number(tr.getAttribute("data-row-idx")) === idx);
  });
  const activeTr = resultsTbody.querySelector(`tr[data-row-idx="${idx}"]`);
  if (activeTr?.scrollIntoView) {
    activeTr.scrollIntoView({ block: "nearest" });
  }
  if (openInspector) {
    inspector.render(row, { runId: state.currentRunId });
  }
}

// Status filter chips
filterChipBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    state.statusFilter = btn.getAttribute("data-status-filter") || "all";
    filterChipBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
    state.selectedRowIndex = -1;
    renderResultsTable();
  });
});

// Presets
document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    queryInput.value = btn.getAttribute("data-query") || "";
    queryInput.focus();
  });
});

// Schema-on-Demand toggle
schemaToggleBtn.addEventListener("click", () => {
  const isOpen = !schemaPanel.hidden;
  schemaPanel.hidden = isOpen;
  schemaToggleBtn.setAttribute("aria-expanded", isOpen ? "false" : "true");
});

function parseSchemaInput() {
  const raw = (schemaInput.value || "").trim();
  if (!raw) return null;
  if (raw.startsWith("[") || raw.startsWith("{")) {
    try {
      return JSON.parse(raw);
    } catch {
      // fall back to list splitting
    }
  }
  const parts = raw
    .split(/[,\n;]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  return parts.length ? parts : null;
}

// Run live SSE resolve
function setRunningUi(running) {
  resolveSubmitBtn.disabled = running;
  resolveCancelBtn.hidden = !running;
}

resolveCancelBtn.addEventListener("click", () => {
  if (state.abortController) {
    state.abortController.abort();
    state.abortController = null;
  }
  setRunningUi(false);
  notify("Перевірку скасовано.", "warn");
});

resolveForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = (queryInput.value || "").trim();
  if (!query) return;

  if (state.abortController) {
    state.abortController.abort();
  }
  const ctrl = new AbortController();
  state.abortController = ctrl;

  resetPipelineUi();
  setStageState(0, "active");
  setRunningUi(true);
  state.currentRunId = null;
  state.currentPkgHit = false;
  updatePipelineMeta();
  timelineDetails.open = true;

  const payload = {
    query,
    mode: modeSelect.value,
    category: categorySelect.value || undefined,
    use_pkg: usePkgToggle.checked,
    judge: judgeToggle.checked,
    refresh: modeSelect.value === "refresh",
    schema: parseSchemaInput() || undefined,
  };

  let gotResult = false;
  try {
    await api.resolveStream(payload, {
      signal: ctrl.signal,
      onEvent(evType, evData) {
        if (evType === "result") {
          gotResult = true;
          state.currentRunId = evData.run_id || evData.document?.meta?.run_id || null;
          state.currentPkgHit = Boolean(evData.pkg_hit);
          state.currentDoc = evData.document || null;
          setStageState(6, "done");
          updatePipelineMeta();
          renderResultsTable();
          inspector.clear();
          loadRuns();
          notify(`Верифікацію завершено (${state.currentRunId || "ok"}).`, "ok");
          return;
        }
        if (evType === "error" || evType === "run_error") {
          setStageState(Math.max(0, state.activeStageIndex), "error");
          pushTimelineEvent(evType, evData);
          notify(`Помилка пайплайну: ${evData?.error || evData?.data?.error || "невідома"}`, "err");
          return;
        }
        if (evData?.run_id && !state.currentRunId) {
          state.currentRunId = evData.run_id;
          updatePipelineMeta();
        }
        const stIdx = inferStageIndex(evData?.stage || evType);
        if (stIdx >= 0) {
          setStageState(stIdx, "active");
        }
        pushTimelineEvent(evType, evData);
      },
    });
    if (!gotResult && !ctrl.signal.aborted) {
      setStageState(6, "done");
    }
  } catch (err) {
    if (err.name === "AbortError") return;
    setStageState(Math.max(0, state.activeStageIndex), "error");
    pushTimelineEvent("error", { error: err.message });
    notify(`Помилка запиту: ${err.message}`, "err");
  } finally {
    if (state.abortController === ctrl) {
      state.abortController = null;
    }
    setRunningUi(false);
  }
});

// Export Golden & Download JSON
exportGoldenBtn.addEventListener("click", async () => {
  if (!state.currentRunId) return;
  exportGoldenBtn.disabled = true;
  try {
    const resp = await api.exportGolden(state.currentRunId, { append: false });
    const jsonlText = resp?.jsonl || JSON.stringify(resp?.item || resp) + "\n";
    downloadBlob(
      jsonlText,
      `${state.currentRunId}.golden.jsonl`,
      "application/x-ndjson;charset=utf-8"
    );
    notify("Експортовано у формат golden.jsonl.", "ok");
  } catch (err) {
    notify(`Помилка експорту golden.jsonl: ${err.message}`, "err");
  } finally {
    exportGoldenBtn.disabled = !state.currentRunId;
  }
});

downloadJsonBtn.addEventListener("click", () => {
  if (!state.currentDoc) return;
  const fname = `${state.currentRunId || "pte_result"}.json`;
  downloadBlob(
    JSON.stringify(state.currentDoc, null, 2),
    fname,
    "application/json;charset=utf-8"
  );
});

// MCP Modal
let lastMcpSnippetText = "{}";
let mcpBusyTarget = null;

function renderMcpTargets(targets) {
  if (!mcpTargetsList) return;
  const list = Array.isArray(targets) ? targets : [];
  if (!list.length) {
    mcpTargetsList.innerHTML = '<li class="empty-hint">Підтримуваних клієнтів MCP не знайдено.</li>';
    return;
  }
  mcpTargetsList.innerHTML = list
    .map((item) => {
      const target = String(item.target || "");
      const label = String(item.label || target);
      const installed = Boolean(item.installed);
      const detected = Boolean(item.detected);
      const cfgPath = String(item.config_path || "");
      const isBusy = mcpBusyTarget === target;
      const action = installed ? "uninstall" : "install";
      const btnLabel = isBusy ? "Збереження..." : installed ? "Відключити" : "Підключити";
      const btnClass = installed ? "btn btn-danger btn-xs" : "btn btn-primary btn-xs";
      return `
        <li class="mcp-target-row">
          <div class="mcp-target-info">
            <div class="mcp-target-title-row">
              <span class="mcp-target-label">${escapeHtml(label)}</span>
              <span class="badge ${installed ? "badge-verified" : "badge-neutral"}">${
                installed ? "Підключено" : "Не підключено"
              }</span>
              ${detected ? '<span class="badge badge-single_source">Знайдено</span>' : ""}
            </div>
            <span class="mono-meta mcp-target-path">${escapeHtml(cfgPath)}</span>
          </div>
          <button
            type="button"
            class="${btnClass}"
            data-mcp-target="${escapeHtml(target)}"
            data-mcp-action="${action}"
            ${isBusy ? "disabled" : ""}
          >${escapeHtml(btnLabel)}</button>
        </li>
      `;
    })
    .join("");

  mcpTargetsList.querySelectorAll("button[data-mcp-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-mcp-target");
      const action = btn.getAttribute("data-mcp-action");
      handleMcpToggle(target, action);
    });
  });
}

async function loadMcpStatus() {
  if (!mcpTargetsList) return;
  mcpTargetsList.innerHTML = '<li class="empty-hint">Завантаження статусу MCP...</li>';
  try {
    const data = await api.getMcpStatus();
    renderMcpTargets(data?.targets || []);
    const snippetObj = data?.snippet || {};
    lastMcpSnippetText = JSON.stringify(snippetObj, null, 2);
    if (mcpSnippetCode) {
      mcpSnippetCode.textContent = lastMcpSnippetText;
    }
  } catch (err) {
    mcpTargetsList.innerHTML = `<li class="empty-hint">Не вдалося завантажити статус MCP: ${escapeHtml(err.message)}</li>`;
    notify(`Помилка MCP: ${err.message}`, "err");
  }
}

async function handleMcpToggle(target, action) {
  if (!target || (action !== "install" && action !== "uninstall")) return;
  mcpBusyTarget = target;
  try {
    const resp = await api.installMcpTarget(target, action);
    const label = resp?.result?.label || target;
    mcpBusyTarget = null;
    renderMcpTargets(resp?.targets || []);
    if (action === "install") {
      notify(`MCP підключено для ${label}.`, "ok");
    } else {
      notify(`MCP відключено для ${label}.`, "warn");
    }
  } catch (err) {
    mcpBusyTarget = null;
    notify(`Не вдалося змінити конфігурацію MCP: ${err.message}`, "err");
    loadMcpStatus();
  }
}

function openMcpModal() {
  if (!mcpModal) return;
  mcpModal.hidden = false;
  loadMcpStatus();
  mcpCloseBtn?.focus();
}

function closeMcpModal() {
  if (!mcpModal) return;
  mcpModal.hidden = true;
  mcpOpenBtn?.focus();
}

mcpOpenBtn?.addEventListener("click", openMcpModal);
mcpCloseBtn?.addEventListener("click", closeMcpModal);
mcpRefreshBtn?.addEventListener("click", loadMcpStatus);
mcpModal?.addEventListener("click", (e) => {
  if (e.target === mcpModal) {
    closeMcpModal();
  }
});

mcpCopySnippetBtn?.addEventListener("click", async () => {
  const text = lastMcpSnippetText || "{}";
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    notify("JSON-сніпет скопійовано.", "ok");
  } catch (err) {
    notify(`Не вдалося скопіювати JSON: ${err.message}`, "err");
  }
});

// Init
initTheme();
switchTab(parseTabFromHash(), false);
checkHealth();
loadOntology();
loadRuns();
