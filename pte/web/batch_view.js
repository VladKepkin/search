// PTE Workbench: Batch Processing View (#tab=batch)
import {
  api,
  downloadBlob,
  escapeHtml,
  formatCost,
  formatDuration,
} from "./api_client.js";

function statusLabel(status) {
  switch (status) {
    case "pending":
      return "у черзі";
    case "running":
      return "виконується";
    case "completed":
      return "завершено";
    case "failed":
      return "помилка";
    default:
      return status || "очікування";
  }
}

export function createBatchView({ containerEl, onOpenRun, notify }) {
  let selectedFile = null;
  let activeJobId = null;
  let pollTimer = null;
  let currentResults = [];
  let currentSummary = null;
  let currentJobStatus = null;
  let onlyConflicts = false;
  let searchFilter = "";

  containerEl.innerHTML = `
    <div class="card">
      <div class="chart-header">
        <div>
          <h2 class="chart-title">Пакетна обробка товарів</h2>
          <p class="chart-subtitle">Завантажте файл .csv, .xlsx або .jsonl для асинхронної верифікації через /batch.</p>
        </div>
        <span id="batch-job-badge" class="badge badge-neutral">Немає активного завдання</span>
      </div>

      <form id="batch-form" class="section-stack">
        <div id="batch-dropzone" class="dropzone" tabindex="0" role="button" aria-label="Вибрати або перетягнути файл">
          <input type="file" id="batch-file-input" accept=".csv,.xlsx,.jsonl,.ndjson" hidden>
          <p class="dropzone-title" id="batch-dropzone-title">Перетягніть файл сюди або натисніть для вибору</p>
          <p class="dropzone-sub" id="batch-dropzone-sub">Підтримуються формати: CSV, XLSX, JSONL (до 10 МБ, до 1000 позицій)</p>
        </div>

        <div class="controls-row">
          <div class="control-group">
            <label for="batch-mode" class="field-label">Режим</label>
            <select id="batch-mode" class="select select-sm">
              <option value="fast">fast</option>
              <option value="standard" selected>standard</option>
              <option value="deep">deep</option>
              <option value="refresh">refresh</option>
            </select>
          </div>

          <div class="control-group">
            <label for="batch-concurrency" class="field-label">Паралельність</label>
            <input type="number" id="batch-concurrency" class="input input-sm tabular" value="4" min="1" max="16" style="width:74px">
          </div>

          <div class="control-group">
            <label for="batch-category" class="field-label">Категорія</label>
            <input type="text" id="batch-category" class="input input-sm" placeholder="авто (необов'язково)" style="width:170px">
          </div>

          <label class="toggle-label">
            <input type="checkbox" id="batch-pkg-toggle" checked>
            <span>PKG-first</span>
          </label>

          <label class="toggle-label">
            <input type="checkbox" id="batch-judge-toggle">
            <span>LLM Judge</span>
          </label>

          <button type="submit" id="batch-start-btn" class="btn btn-primary btn-sm" disabled>Запустити пакет</button>
        </div>
      </form>
    </div>

    <div class="card" id="batch-progress-card" hidden>
      <div class="results-toolbar" style="margin-bottom:8px;">
        <span class="field-label" id="batch-progress-text">Прогрес: 0 / 0</span>
        <span class="mono-meta tabular" id="batch-progress-pct">0%</span>
      </div>
      <div class="progress-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" id="batch-progressbar">
        <div class="progress-fill" id="batch-progress-fill"></div>
      </div>
      <p id="batch-error-text" class="empty-hint" style="color:var(--err-text);" hidden></p>
    </div>

    <div class="kpi-grid" aria-label="Показники пакету">
      <div class="kpi-card">
        <span class="kpi-label">Усього позицій</span>
        <span class="kpi-value" id="batch-kpi-total">0</span>
        <span class="kpi-sub">у поточному пакеті</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Оброблено</span>
        <span class="kpi-value" id="batch-kpi-done">0</span>
        <span class="kpi-sub" id="batch-kpi-cost">Вартість: $0.0000</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">PKG-хіти</span>
        <span class="kpi-value" id="batch-kpi-pkg">0</span>
        <span class="kpi-sub">відповідь із кешу графу</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Конфлікти</span>
        <span class="kpi-value" id="batch-kpi-conflicts">0</span>
        <span class="kpi-sub">позицій із суперечностями</span>
      </div>
    </div>

    <div class="card">
      <div class="results-toolbar" style="margin-bottom:10px;">
        <div class="filter-chips">
          <input type="search" id="batch-search-input" class="input input-sm" placeholder="Пошук у результатах..." style="width:220px">
          <label class="toggle-label">
            <input type="checkbox" id="batch-conflicts-only">
            <span>Лише з конфліктами</span>
          </label>
        </div>
        <div class="results-actions">
          <button type="button" class="btn btn-secondary btn-sm batch-export-btn" data-format="csv" disabled>Експорт CSV</button>
          <button type="button" class="btn btn-secondary btn-sm batch-export-btn" data-format="xlsx" disabled>Експорт XLSX</button>
          <button type="button" class="btn btn-secondary btn-sm batch-export-btn" data-format="jsonl" disabled>Експорт JSONL</button>
        </div>
      </div>

      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th scope="col" class="num-col">#</th>
              <th scope="col">Запит</th>
              <th scope="col">Статус</th>
              <th scope="col" class="num-col">Verified</th>
              <th scope="col" class="num-col">Conflict</th>
              <th scope="col" class="num-col">Unknown</th>
              <th scope="col">PKG</th>
              <th scope="col" class="num-col">Час</th>
            </tr>
          </thead>
          <tbody id="batch-tbody">
            <tr>
              <td colspan="8" class="empty-cell">Немає даних. Завантажте файл і запустіть пакетну перевірку.</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="table-hint">Клік по рядку відкриває відповідний прогін на вкладці «Пошук і верифікація».</p>
    </div>
  `;

  const form = containerEl.querySelector("#batch-form");
  const dropzone = containerEl.querySelector("#batch-dropzone");
  const fileInput = containerEl.querySelector("#batch-file-input");
  const dropTitle = containerEl.querySelector("#batch-dropzone-title");
  const dropSub = containerEl.querySelector("#batch-dropzone-sub");
  const startBtn = containerEl.querySelector("#batch-start-btn");
  const jobBadge = containerEl.querySelector("#batch-job-badge");
  const progressCard = containerEl.querySelector("#batch-progress-card");
  const progressText = containerEl.querySelector("#batch-progress-text");
  const progressPct = containerEl.querySelector("#batch-progress-pct");
  const progressBar = containerEl.querySelector("#batch-progressbar");
  const progressFill = containerEl.querySelector("#batch-progress-fill");
  const errorText = containerEl.querySelector("#batch-error-text");
  const tbody = containerEl.querySelector("#batch-tbody");
  const conflictsCheckbox = containerEl.querySelector("#batch-conflicts-only");
  const searchInput = containerEl.querySelector("#batch-search-input");
  const exportBtns = containerEl.querySelectorAll(".batch-export-btn");

  const kpiTotal = containerEl.querySelector("#batch-kpi-total");
  const kpiDone = containerEl.querySelector("#batch-kpi-done");
  const kpiCost = containerEl.querySelector("#batch-kpi-cost");
  const kpiPkg = containerEl.querySelector("#batch-kpi-pkg");
  const kpiConflicts = containerEl.querySelector("#batch-kpi-conflicts");

  function setFile(file) {
    if (!file) return;
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    if (!["csv", "xlsx", "jsonl", "ndjson"].includes(ext)) {
      notify("Підтримуються лише файли .csv, .xlsx або .jsonl", "warn");
      return;
    }
    selectedFile = file;
    dropTitle.textContent = `Обрано файл: ${file.name}`;
    dropSub.textContent = `Розмір: ${(file.size / 1024).toFixed(1)} КБ. Готово до запуску.`;
    startBtn.disabled = false;
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files?.[0]) setFile(fileInput.files[0]);
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("is-dragover");
  });
  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("is-dragover");
  });
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-dragover");
    if (e.dataTransfer?.files?.[0]) setFile(e.dataTransfer.files[0]);
  });

  function stopPolling() {
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
  }

  function updateExportButtons() {
    const canExport = Boolean(activeJobId && currentResults.length > 0) || currentResults.length > 0;
    exportBtns.forEach((btn) => {
      btn.disabled = !canExport;
    });
  }

  function renderResults() {
    const q = searchFilter.trim().toLowerCase();
    const rows = currentResults.filter((r) => {
      if (onlyConflicts && !(Number(r.conflict_count) > 0)) return false;
      if (q && !String(r.query || "").toLowerCase().includes(q)) return false;
      return true;
    });

    const totalCount = currentSummary?.total ?? currentResults.length;
    const doneCount = currentResults.length;
    const pkgHits = currentResults.filter((r) => r.pkg_hit).length;
    const conflictRows = currentResults.filter((r) => Number(r.conflict_count) > 0).length;
    const totalCost =
      currentSummary?.total_cost_usd ??
      currentResults.reduce((acc, r) => acc + Number(r.cost_usd || 0), 0);

    kpiTotal.textContent = String(totalCount);
    kpiDone.textContent = String(doneCount);
    kpiCost.textContent = `Вартість: ${formatCost(totalCost)}`;
    kpiPkg.textContent = String(pkgHits);
    kpiConflicts.textContent = String(conflictRows);

    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="empty-cell">${
        currentResults.length
          ? "За поточним фільтром позицій не знайдено."
          : "Очікування результатів..."
      }</td></tr>`;
      return;
    }

    tbody.innerHTML = rows
      .map((r) => {
        const badgeCls =
          r.status === "ok"
            ? "badge-verified"
            : r.status === "error"
            ? "badge-conflict"
            : "badge-neutral";
        return `
          <tr data-run-id="${escapeHtml(r.run_id || "")}" data-query="${escapeHtml(r.query || "")}">
            <td class="num-col">${escapeHtml(Number(r.row_index ?? 0) + 1)}</td>
            <td><strong>${escapeHtml(r.query || "")}</strong></td>
            <td><span class="badge ${badgeCls}">${escapeHtml(r.status || "ok")}</span></td>
            <td class="num-col">${escapeHtml(r.verified_count ?? 0)}</td>
            <td class="num-col">${
              Number(r.conflict_count) > 0
                ? `<span class="badge badge-conflict">${escapeHtml(r.conflict_count)}</span>`
                : "0"
            }</td>
            <td class="num-col">${escapeHtml(r.unknown_count ?? 0)}</td>
            <td>${r.pkg_hit ? '<span class="badge badge-single_source">PKG</span>' : "–"}</td>
            <td class="num-col">${escapeHtml(formatDuration(r.duration_ms))}</td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("tr[data-query]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const rid = tr.getAttribute("data-run-id") || "";
        const qText = tr.getAttribute("data-query") || "";
        if (onOpenRun) onOpenRun({ runId: rid, query: qText });
      });
    });
  }

  function updateProgress(done, total, status, errMsg = "") {
    progressCard.hidden = false;
    const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
    progressText.textContent = `Статус: ${statusLabel(status)} (${done} / ${total})`;
    progressPct.textContent = `${pct}%`;
    progressBar.setAttribute("aria-valuenow", String(pct));
    progressFill.style.width = `${pct}%`;

    jobBadge.textContent = activeJobId
      ? `${activeJobId}: ${statusLabel(status)}`
      : statusLabel(status);
    jobBadge.className = "badge";
    if (status === "completed") jobBadge.classList.add("badge-verified");
    else if (status === "failed") jobBadge.classList.add("badge-conflict");
    else jobBadge.classList.add("badge-single_source");

    if (errMsg) {
      errorText.textContent = errMsg;
      errorText.hidden = false;
    } else {
      errorText.hidden = true;
    }
  }

  async function pollJob(jobId) {
    try {
      const data = await api.getBatchJob(jobId, true);
      currentJobStatus = data.status;
      currentResults = Array.isArray(data.results) ? data.results : [];
      currentSummary = data.summary || null;
      updateProgress(data.done ?? currentResults.length, data.total ?? 0, data.status, data.error || "");
      renderResults();
      updateExportButtons();

      if (data.status === "pending" || data.status === "running") {
        pollTimer = setTimeout(() => pollJob(jobId), 1200);
      } else if (data.status === "completed") {
        notify(`Пакетне завдання ${jobId} завершено (${currentResults.length} позицій).`, "ok");
        startBtn.disabled = !selectedFile;
      } else if (data.status === "failed") {
        notify(`Пакетне завдання завершилося з помилкою.`, "err");
        startBtn.disabled = !selectedFile;
      }
    } catch (err) {
      notify(`Помилка опитування статусу пакету: ${err.message}`, "err");
      startBtn.disabled = !selectedFile;
    }
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!selectedFile) return;
    stopPolling();

    const fd = new FormData();
    fd.append("file", selectedFile);
    fd.append("mode", containerEl.querySelector("#batch-mode").value);
    fd.append("concurrency", containerEl.querySelector("#batch-concurrency").value);
    const cat = containerEl.querySelector("#batch-category").value.trim();
    if (cat) fd.append("category", cat);
    fd.append("use_pkg", containerEl.querySelector("#batch-pkg-toggle").checked ? "true" : "false");
    fd.append("judge", containerEl.querySelector("#batch-judge-toggle").checked ? "true" : "false");
    fd.append("sync", "false");

    startBtn.disabled = true;
    currentResults = [];
    currentSummary = null;
    activeJobId = null;
    updateProgress(0, 0, "pending");
    renderResults();

    try {
      const resp = await api.submitBatchFormData(fd);
      if (resp.job_id) {
        activeJobId = resp.job_id;
        updateProgress(0, resp.total ?? 0, resp.status || "pending");
        notify(`Запущено пакетне завдання ${activeJobId}.`, "ok");
        pollJob(activeJobId);
      } else {
        // Immediate sync response fallback
        currentJobStatus = resp.status || "completed";
        currentResults = Array.isArray(resp.results) ? resp.results : [];
        currentSummary = resp.summary || null;
        updateProgress(currentResults.length, currentResults.length, "completed");
        renderResults();
        updateExportButtons();
        startBtn.disabled = !selectedFile;
        notify(`Пакет оброблено (${currentResults.length} позицій).`, "ok");
      }
    } catch (err) {
      updateProgress(0, 0, "failed", err.message);
      notify(`Не вдалося запустити пакет: ${err.message}`, "err");
      startBtn.disabled = !selectedFile;
    }
  });

  conflictsCheckbox.addEventListener("change", () => {
    onlyConflicts = conflictsCheckbox.checked;
    renderResults();
  });

  searchInput.addEventListener("input", () => {
    searchFilter = searchInput.value;
    renderResults();
  });

  exportBtns.forEach((btn) => {
    btn.addEventListener("click", async () => {
      const fmt = btn.getAttribute("data-format");
      if (activeJobId) {
        const partial = currentJobStatus !== "completed";
        const url = api.getBatchExportUrl(activeJobId, fmt, partial);
        window.open(url, "_blank", "noopener");
        return;
      }
      if (fmt === "jsonl" && currentResults.length) {
        const text = currentResults.map((r) => JSON.stringify(r)).join("\n") + "\n";
        downloadBlob(text, "batch_results.jsonl", "application/x-ndjson;charset=utf-8");
        return;
      }
      notify("Серверний експорт доступний для асинхронних завдань /batch.", "warn");
    });
  });

  return {
    destroy() {
      stopPolling();
    },
  };
}
