// PTE Workbench: Evidence Inspector Drawer
import {
  api,
  domainFromUrl,
  escapeHtml,
  formatConfidence,
  formatValue,
  highlightSnippetHtml,
  safeUrl,
} from "./api_client.js";

function statusBadgeClass(status) {
  switch (status) {
    case "verified":
      return "badge-verified";
    case "single_source":
      return "badge-single_source";
    case "inferred":
      return "badge-inferred";
    case "conflict":
      return "badge-conflict";
    default:
      return "badge-unknown";
  }
}

function groupByCluster(sources) {
  const groups = new Map();
  let soloIndex = 0;
  for (const src of sources || []) {
    const clusterKey = src?.independence_cluster
      ? String(src.independence_cluster)
      : `solo_${soloIndex++}`;
    if (!groups.has(clusterKey)) {
      groups.set(clusterKey, {
        key: src?.independence_cluster ? String(src.independence_cluster) : null,
        items: [],
      });
    }
    groups.get(clusterKey).items.push(src);
  }
  return Array.from(groups.values());
}

export function createInspector({ drawerEl, bodyEl, closeBtn, onConfirmed, notify }) {
  let currentContext = null;

  function openDrawer() {
    if (drawerEl) drawerEl.classList.add("is-open");
  }

  function closeDrawer() {
    if (drawerEl) drawerEl.classList.remove("is-open");
  }

  if (closeBtn) {
    closeBtn.addEventListener("click", closeDrawer);
  }

  function clear() {
    currentContext = null;
    bodyEl.innerHTML =
      '<p class="empty-hint">Оберіть поле в таблиці результатів, щоб переглянути незалежні кластери джерел, фрагменти тексту та кандидатів.</p>';
  }

  function renderIdentityField(row) {
    const valStr = formatValue(row.value);
    bodyEl.innerHTML = `
      <div class="inspector-head">
        <div class="inspector-title-row">
          <div>
            <span class="section-tag">identity</span>
            <h3 class="inspector-field-name">${escapeHtml(row.key)}</h3>
          </div>
          <span class="badge badge-neutral">identity</span>
        </div>
        <div class="inspector-value">${escapeHtml(valStr)}</div>
      </div>
      <p class="empty-hint">Ідентифікатор товару. Для перегляду джерел, кластерів копій і кандидатів оберіть поле з розділів core, attributes або extra.</p>
    `;
    openDrawer();
  }

  function render(row, { runId } = {}) {
    currentContext = { row, runId };
    if (!row) {
      clear();
      return;
    }
    if (row.section === "identity") {
      renderIdentityField(row);
      return;
    }

    const field = row.data || {};
    const status = field.status || "unknown";
    const fullKey = `${row.section}.${row.key}`;
    const valueText = formatValue(field.value);
    const unitText = field.unit ? ` ${field.unit}` : "";
    const res = field.resolution || null;
    const rawTerms = Array.isArray(field.raw) ? field.raw : field.raw ? [field.raw] : [];
    const highlightTerms = [...rawTerms];
    if (field.value !== null && field.value !== undefined && String(field.value).length >= 2) {
      highlightTerms.push(String(field.value));
    }

    const sources = Array.isArray(field.sources) ? field.sources : [];
    const clusters = groupByCluster(sources);
    const candidates = Array.isArray(field.candidates) ? field.candidates : [];
    const canConfirm = Boolean(runId && (row.section === "core" || row.section === "attributes"));

    const resolutionHtml = res
      ? `
        <div class="kv-grid">
          <div>
            <span class="kv-label">Метод</span>
            <span class="kv-val">${escapeHtml(res.method || "–")}</span>
          </div>
          <div>
            <span class="kv-label">Незалежні голоси</span>
            <span class="kv-val tabular">${escapeHtml(res.independent_votes ?? 0)}</span>
          </div>
          <div>
            <span class="kv-label">Відрив (margin)</span>
            <span class="kv-val tabular">${escapeHtml(
              typeof res.margin === "number" ? res.margin.toFixed(3) : "–"
            )}</span>
          </div>
          <div>
            <span class="kv-label">Контекст</span>
            <span class="kv-val">${escapeHtml(field.context || field.applies_to || "–")}</span>
          </div>
        </div>
        ${
          res.judge_reason
            ? `<div class="source-card"><span class="kv-label">Рішення LLM Judge</span><div>${escapeHtml(
                res.judge_reason
              )}</div></div>`
            : ""
        }
      `
      : `
        <div class="kv-grid">
          <div>
            <span class="kv-label">Впевненість</span>
            <span class="kv-val tabular">${escapeHtml(formatConfidence(field.confidence))}</span>
          </div>
          <div>
            <span class="kv-label">Застосування</span>
            <span class="kv-val">${escapeHtml(field.applies_to || "–")}</span>
          </div>
        </div>
      `;

    const clustersHtml = clusters.length
      ? clusters
          .map((group) => {
            const isCopyCluster = group.items.length > 1;
            const clusterLabel = group.key
              ? `Кластер: ${group.key}`
              : "Незалежне джерело";
            const cardsHtml = group.items
              .map((src) => {
                const href = safeUrl(src.url);
                const host = domainFromUrl(src.url);
                const tier = ["A", "B", "C", "D", "E"].includes(src.tier) ? src.tier : "E";
                const linkHtml = href
                  ? `<a class="source-link" href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${escapeHtml(
                      host
                    )}</a>`
                  : `<span class="source-link">${escapeHtml(host)}</span>`;
                const snippetHtml = src.snippet
                  ? `<blockquote class="snippet-box">${highlightSnippetHtml(
                      src.snippet,
                      highlightTerms
                    )}</blockquote>`
                  : "";
                return `
                  <article class="source-card">
                    <div class="source-card-top">
                      ${linkHtml}
                      <span class="tier-stamp tier-${tier}">Tier ${tier}</span>
                    </div>
                    <div class="source-meta">
                      ${
                        src.extractor
                          ? `<span>ext: ${escapeHtml(src.extractor)}</span>`
                          : ""
                      }
                      ${
                        typeof src.entity_match === "number"
                          ? `<span class="tabular">match: ${Math.round(src.entity_match * 100)}%</span>`
                          : ""
                      }
                      ${src.fetched_at ? `<span>${escapeHtml(src.fetched_at.slice(0, 19).replace("T", " "))}</span>` : ""}
                    </div>
                    ${snippetHtml}
                  </article>
                `;
              })
              .join("");

            return `
              <div class="cluster-group ${isCopyCluster ? "is-copy-cluster" : ""}">
                <div class="cluster-header">
                  <span>${escapeHtml(clusterLabel)}</span>
                  <span class="badge ${isCopyCluster ? "badge-warn" : "badge-neutral"} tabular">
                    ${group.items.length} ${group.items.length === 1 ? "джерело" : "джерел (копії)"}
                  </span>
                </div>
                ${cardsHtml}
              </div>
            `;
          })
          .join("")
      : '<p class="empty-hint">Для цього поля немає збережених джерел.</p>';

    const candidatesHtml = candidates.length
      ? candidates
          .map((cand, idx) => {
            const cVal = formatValue(cand.value);
            const cUnit = cand.unit ? ` ${cand.unit}` : "";
            const srcCount = Array.isArray(cand.sources) ? cand.sources.length : 0;
            const rejectedBadge = cand.rejected_reason
              ? `<span class="badge badge-conflict">${escapeHtml(cand.rejected_reason)}</span>`
              : "";
            const confirmBtn = canConfirm
              ? `<button type="button" class="btn btn-secondary btn-xs confirm-candidate-btn" data-candidate-index="${idx}">Підтвердити кандидата</button>`
              : "";
            return `
              <div class="candidate-card">
                <div class="candidate-top">
                  <span class="candidate-value">${escapeHtml(cVal + cUnit)}</span>
                  <span class="badge badge-neutral tabular">score: ${
                    typeof cand.score === "number" ? cand.score.toFixed(3) : "–"
                  }</span>
                </div>
                <div class="candidate-meta">
                  <span>Джерел: ${srcCount}</span>
                  ${rejectedBadge}
                </div>
                ${confirmBtn ? `<div>${confirmBtn}</div>` : ""}
              </div>
            `;
          })
          .join("")
      : '<p class="empty-hint">Немає альтернативних кандидатів.</p>';

    bodyEl.innerHTML = `
      <div class="inspector-head">
        <div class="inspector-title-row">
          <div>
            <span class="section-tag">${escapeHtml(row.section)}</span>
            <h3 class="inspector-field-name">${escapeHtml(fullKey)}</h3>
          </div>
          <span class="badge ${statusBadgeClass(status)}">${escapeHtml(status)}</span>
        </div>
        <div class="inspector-value">${escapeHtml(valueText + unitText)}</div>
        <div class="source-meta">
          <span class="tabular">Впевненість: ${escapeHtml(formatConfidence(field.confidence))}</span>
          <span class="tabular">Джерел: ${sources.length}</span>
          <span class="tabular">Кластерів: ${clusters.length}</span>
        </div>
      </div>

      <div>
        <h4 class="inspector-section-title">Резолюція</h4>
        ${resolutionHtml}
      </div>

      <div>
        <h4 class="inspector-section-title">Джерела за independence_cluster (${sources.length})</h4>
        ${clustersHtml}
      </div>

      <div>
        <h4 class="inspector-section-title">Кандидати (${candidates.length})</h4>
        ${candidatesHtml}
      </div>
    `;

    // Wire confirm buttons
    const confirmBtns = bodyEl.querySelectorAll(".confirm-candidate-btn");
    confirmBtns.forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!currentContext?.runId) return;
        const candIdx = Number(btn.getAttribute("data-candidate-index"));
        btn.disabled = true;
        const origLabel = btn.textContent;
        btn.textContent = "Збереження...";
        try {
          const resp = await api.confirmCandidate(currentContext.runId, {
            field: fullKey,
            candidate_index: candIdx,
          });
          if (notify) {
            notify(`Поле ${fullKey} підтверджено та оновлено в Ledger.`, "ok");
          }
          if (onConfirmed) {
            onConfirmed(resp, fullKey);
          }
        } catch (err) {
          btn.disabled = false;
          btn.textContent = origLabel;
          if (notify) {
            notify(`Помилка підтвердження: ${err.message}`, "err");
          }
        }
      });
    });

    openDrawer();
  }

  return { render, clear, openDrawer, closeDrawer };
}
