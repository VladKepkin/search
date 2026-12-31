// PTE Workbench: Quality Dashboard & Interactive SVG Charts (#tab=quality)
import { api, escapeHtml, formatNumber } from "./api_client.js";

function tierColor(tier) {
  switch (String(tier || "").toUpperCase()) {
    case "A":
      return "var(--ok-border)";
    case "B":
      return "var(--info-border)";
    case "C":
      return "var(--warn-border)";
    case "D":
    case "E":
      return "var(--err-border)";
    default:
      return "var(--neutral-border)";
  }
}

function attachTooltips(rootEl, tooltipEl) {
  if (!tooltipEl) return;
  const targets = rootEl.querySelectorAll("[data-tooltip]");
  targets.forEach((node) => {
    const show = (clientX, clientY) => {
      tooltipEl.textContent = node.getAttribute("data-tooltip") || "";
      tooltipEl.hidden = false;
      const rect = tooltipEl.getBoundingClientRect();
      const left = Math.min(window.innerWidth - rect.width - 12, Math.max(8, clientX + 14));
      const top = Math.min(window.innerHeight - rect.height - 12, Math.max(8, clientY + 14));
      tooltipEl.style.left = `${left}px`;
      tooltipEl.style.top = `${top}px`;
    };
    const hide = () => {
      tooltipEl.hidden = true;
    };
    node.addEventListener("mouseenter", (e) => show(e.clientX, e.clientY));
    node.addEventListener("mousemove", (e) => show(e.clientX, e.clientY));
    node.addEventListener("mouseleave", hide);
    node.addEventListener("focus", () => {
      const r = node.getBoundingClientRect();
      show(r.left + r.width / 2, r.top);
    });
    node.addEventListener("blur", hide);
  });
}

function renderReliabilitySvg(cal) {
  const nSamples = Number(cal?.n_samples ?? 0);
  const bins = Array.isArray(cal?.bins) ? cal.bins : [];
  if (!nSamples || !bins.length) {
    return `
      <div class="empty-hint" style="border:1px dashed var(--border-strong);border-radius:4px;padding:24px;text-align:center;">
        <strong>Недостатньо даних для діаграми калібрування (n_samples = 0)</strong><br>
        Підтвердіть кандидатів у Evidence Inspector або запустіть оцінку golden-набору, щоб заповнити ECE, MCE та Brier score.
      </div>
    `;
  }

  const W = 480;
  const H = 280;
  const pad = { top: 20, right: 20, bottom: 44, left: 50 };
  const innerW = W - pad.left - pad.right;
  const innerH = H - pad.top - pad.bottom;

  const xPos = (v) => pad.left + Math.max(0, Math.min(1, v)) * innerW;
  const yPos = (v) => pad.top + (1 - Math.max(0, Math.min(1, v))) * innerH;

  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const grid = ticks
    .map((t) => {
      const gx = xPos(t);
      const gy = yPos(t);
      return `
        <line x1="${pad.left}" y1="${gy}" x2="${W - pad.right}" y2="${gy}" stroke="var(--border)" stroke-dasharray="3,3" />
        <line x1="${gx}" y1="${pad.top}" x2="${gx}" y2="${H - pad.bottom}" stroke="var(--border)" stroke-dasharray="3,3" />
        <text x="${pad.left - 8}" y="${gy + 4}" text-anchor="end" font-size="11" fill="var(--text-muted)">${Math.round(t * 100)}%</text>
        <text x="${gx}" y="${H - pad.bottom + 18}" text-anchor="middle" font-size="11" fill="var(--text-muted)">${Math.round(t * 100)}%</text>
      `;
    })
    .join("");

  const barsAndPts = bins
    .map((b) => {
      const low = Number(b.low ?? b.bin_start ?? 0);
      const high = Number(b.high ?? b.bin_end ?? Math.min(1, low + 0.1));
      const conf = Number(b.avg_confidence ?? b.confidence ?? (low + high) / 2);
      const acc = Number(b.accuracy ?? b.empirical_accuracy ?? 0);
      const count = Number(b.count ?? b.n ?? 0);
      const bx = xPos(low) + 2;
      const bw = Math.max(4, xPos(high) - xPos(low) - 4);
      const by = yPos(acc);
      const bh = Math.max(0, yPos(0) - by);
      const tip = `Бін ${Math.round(low * 100)}–${Math.round(high * 100)}%\nВпевненість: ${(conf * 100).toFixed(1)}%\nТочність: ${(acc * 100).toFixed(1)}%\nВибірок: ${count}`;
      return `
        <rect x="${bx}" y="${by}" width="${bw}" height="${bh}" fill="var(--accent)" fill-opacity="0.72" stroke="var(--accent)" rx="2" tabindex="0" data-tooltip="${escapeHtml(tip)}" />
        <circle cx="${xPos(conf)}" cy="${yPos(acc)}" r="4" fill="var(--surface)" stroke="var(--accent)" stroke-width="2" />
      `;
    })
    .join("");

  return `
    <svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Діаграма калібрування надійності">
      ${grid}
      <line x1="${xPos(0)}" y1="${yPos(0)}" x2="${xPos(1)}" y2="${yPos(1)}" stroke="var(--text-muted)" stroke-width="1.5" stroke-dasharray="5,4" />
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${H - pad.bottom}" stroke="var(--border-strong)" />
      <line x1="${pad.left}" y1="${H - pad.bottom}" x2="${W - pad.right}" y2="${H - pad.bottom}" stroke="var(--border-strong)" />
      ${barsAndPts}
      <text x="${pad.left + innerW / 2}" y="${H - 8}" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--text-muted)">Прогнозована впевненість</text>
      <text transform="rotate(-90)" x="${-(pad.top + innerH / 2)}" y="14" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--text-muted)">Фактична точність</text>
    </svg>
  `;
}

function renderDomainReliabilitySvg(domains) {
  const rows = (domains || []).slice(0, 10);
  if (!rows.length) {
    return '<p class="empty-hint">Ledger ще не містить накопиченої статистики по доменах.</p>';
  }

  const rowH = 26;
  const W = 500;
  const pad = { top: 18, right: 44, bottom: 32, left: 150 };
  const H = pad.top + pad.bottom + rows.length * rowH;
  const innerW = W - pad.left - pad.right;

  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const grid = ticks
    .map((t) => {
      const gx = pad.left + t * innerW;
      return `
        <line x1="${gx}" y1="${pad.top}" x2="${gx}" y2="${H - pad.bottom}" stroke="var(--border)" stroke-dasharray="3,3" />
        <text x="${gx}" y="${H - pad.bottom + 16}" text-anchor="middle" font-size="10.5" fill="var(--text-muted)">${Math.round(t * 100)}%</text>
      `;
    })
    .join("");

  const bars = rows
    .map((d, idx) => {
      const y = pad.top + idx * rowH + 4;
      const rate = Number(d.reliability ?? d.accuracy ?? d.win_rate ?? 0);
      const clamped = Math.max(0, Math.min(1, rate));
      const bw = Math.max(2, clamped * innerW);
      const name = String(d.domain || "unknown");
      const label = name.length > 21 ? name.slice(0, 20) + "…" : name;
      const tier = String(d.tier || "E").toUpperCase();
      const samples = d.samples ?? d.total ?? d.n_samples ?? 0;
      const tip = `${name} (Tier ${tier})\nНадійність: ${(clamped * 100).toFixed(1)}%\nВибірок: ${samples}`;
      return `
        <text x="${pad.left - 8}" y="${y + 13}" text-anchor="end" font-size="11.5" font-family="var(--font-mono)" fill="var(--text)">${escapeHtml(label)}</text>
        <rect x="${pad.left}" y="${y}" width="${bw}" height="16" rx="2" fill="${tierColor(tier)}" tabindex="0" data-tooltip="${escapeHtml(tip)}" />
        <text x="${pad.left + bw + 5}" y="${y + 12}" font-size="10.5" font-family="var(--font-mono)" fill="var(--text-muted)">${Math.round(clamped * 100)}%</text>
      `;
    })
    .join("");

  return `
    <svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Надійність доменів за Ledger">
      ${grid}
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${H - pad.bottom}" stroke="var(--border-strong)" />
      ${bars}
    </svg>
  `;
}

function renderCoverageSvg(categories) {
  const rows = (categories || []).slice(0, 12);
  if (!rows.length) {
    return '<p class="empty-hint">Немає даних про покриття категорій. Запустіть кілька верифікацій.</p>';
  }

  const rowH = 28;
  const W = 900;
  const pad = { top: 18, right: 56, bottom: 34, left: 165 };
  const H = pad.top + pad.bottom + rows.length * rowH;
  const innerW = W - pad.left - pad.right;

  const ticks = [0, 25, 50, 75, 100];
  const grid = ticks
    .map((pct) => {
      const gx = pad.left + (pct / 100) * innerW;
      return `
        <line x1="${gx}" y1="${pad.top}" x2="${gx}" y2="${H - pad.bottom}" stroke="var(--border)" stroke-dasharray="3,3" />
        <text x="${gx}" y="${H - pad.bottom + 16}" text-anchor="middle" font-size="10.5" fill="var(--text-muted)">${pct}%</text>
      `;
    })
    .join("");

  const bars = rows
    .map((c, idx) => {
      const verified = Number(c.verified ?? c.verified_count ?? 0);
      const single = Number(c.single_source ?? c.single_source_count ?? 0);
      const conflict = Number(c.conflict ?? c.conflict_count ?? 0);
      const unknown = Number(c.unknown ?? c.unknown_count ?? 0);
      const total = Math.max(1, verified + single + conflict + unknown);
      const y = pad.top + idx * rowH + 5;
      const name = String(c.category || "generic");
      const segments = [
        { key: "verified", val: verified, color: "var(--ok-border)" },
        { key: "single_source", val: single, color: "var(--info-border)" },
        { key: "conflict", val: conflict, color: "var(--err-border)" },
        { key: "unknown", val: unknown, color: "var(--neutral-border)" },
      ];
      let curX = pad.left;
      const rects = segments
        .map((s) => {
          const sw = (s.val / total) * innerW;
          if (sw <= 0.5) return "";
          const tip = `${name}\n${s.key}: ${s.val} (${Math.round((s.val / total) * 100)}%)`;
          const el = `<rect x="${curX}" y="${y}" width="${sw}" height="18" fill="${s.color}" tabindex="0" data-tooltip="${escapeHtml(tip)}" />`;
          curX += sw;
          return el;
        })
        .join("");

      return `
        <text x="${pad.left - 8}" y="${y + 13}" text-anchor="end" font-size="11.5" font-family="var(--font-mono)" fill="var(--text)">${escapeHtml(name)}</text>
        ${rects}
        <text x="${W - pad.right + 6}" y="${y + 13}" font-size="10.5" font-family="var(--font-mono)" fill="var(--text-muted)">${verified + single + conflict + unknown}</text>
      `;
    })
    .join("");

  return `
    <svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Покриття полів по категоріях">
      ${grid}
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${H - pad.bottom}" stroke="var(--border-strong)" />
      ${bars}
    </svg>
  `;
}

function buildOntologyYaml(candidates) {
  if (!candidates?.length) return "";
  const lines = ["# Кандидати для автопоповнення онтології"];
  for (const c of candidates) {
    const spec = c.suggested_spec || {};
    lines.push(`# category: ${c.category || "generic"} (seen=${c.seen_count ?? 0}, domains=${c.domain_count ?? 0})`);
    lines.push(`- key: ${c.key}`);
    lines.push(`  kind: ${spec.kind || c.inferred_kind || "string"}`);
    if (spec.unit || c.inferred_unit) {
      lines.push(`  unit: ${spec.unit || c.inferred_unit}`);
    }
    if (Array.isArray(c.sample_values) && c.sample_values.length) {
      lines.push(`  examples: [${c.sample_values.slice(0, 3).map((v) => JSON.stringify(v)).join(", ")}]`);
    }
  }
  return lines.join("\n");
}

export function createQualityView({ containerEl, tooltipEl, notify }) {
  async function load() {
    containerEl.innerHTML = '<div class="card"><p class="empty-hint">Завантаження метрик якості...</p></div>';
    let metrics = null;
    try {
      metrics = await api.getDashboardMetrics();
    } catch (err) {
      // Fallback to /ledger if Wave 2 /dashboard/metrics is not yet mounted
      try {
        const ledger = await api.getLedger({ limit: 50 });
        metrics = {
          totals: { runs: 0, products: 0, pkg_hits: 0, verified_rate: 0 },
          domain_reliability: ledger.domains || [],
          category_coverage: [],
          calibration: { source: "unavailable", ece: null, mce: null, brier_score: null, n_samples: 0, bins: [] },
          ontology_candidates: ledger.ontology_candidates || [],
        };
      } catch (err2) {
        containerEl.innerHTML = `<div class="card"><p class="empty-hint" style="color:var(--err-text);">Помилка завантаження метрик: ${escapeHtml(err2.message || err.message)}</p></div>`;
        return;
      }
    }

    const totals = metrics.totals || {};
    const cal = metrics.calibration || {};
    const domains = Array.isArray(metrics.domain_reliability) ? metrics.domain_reliability : [];
    const coverage = Array.isArray(metrics.category_coverage) ? metrics.category_coverage : [];
    const candidates = Array.isArray(metrics.ontology_candidates) ? metrics.ontology_candidates : [];
    const yamlText = buildOntologyYaml(candidates);

    const kpiHtml = `
      <div class="kpi-grid">
        <div class="kpi-card">
          <span class="kpi-label">Прогонів у сховищі</span>
          <span class="kpi-value">${escapeHtml(formatNumber(totals.runs ?? totals.total_runs ?? 0))}</span>
          <span class="kpi-sub">включно з PKG-хітами</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Товарів у PKG</span>
          <span class="kpi-value">${escapeHtml(formatNumber(totals.products ?? totals.total_products ?? 0))}</span>
          <span class="kpi-sub">унікальних записів графу</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">ECE (калібрування)</span>
          <span class="kpi-value">${cal.ece !== null && cal.ece !== undefined ? Number(cal.ece).toFixed(3) : "–"}</span>
          <span class="kpi-sub">n_samples: ${escapeHtml(cal.n_samples ?? 0)}</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Brier score</span>
          <span class="kpi-value">${cal.brier_score !== null && cal.brier_score !== undefined ? Number(cal.brier_score).toFixed(3) : "–"}</span>
          <span class="kpi-sub">MCE: ${cal.mce !== null && cal.mce !== undefined ? Number(cal.mce).toFixed(3) : "–"}</span>
        </div>
      </div>
    `;

    const domainsTableHtml = domains.length
      ? `
        <div class="table-wrap" style="margin-top:10px;">
          <table class="data-table">
            <thead>
              <tr>
                <th scope="col">Домен</th>
                <th scope="col">Tier</th>
                <th scope="col" class="num-col">Надійність</th>
                <th scope="col" class="num-col">Вибірок</th>
              </tr>
            </thead>
            <tbody>
              ${domains
                .slice(0, 10)
                .map((d) => {
                  const tier = String(d.tier || "E").toUpperCase();
                  const rate = Number(d.reliability ?? d.accuracy ?? d.win_rate ?? 0);
                  return `
                    <tr>
                      <td class="field-name">${escapeHtml(d.domain || "unknown")}</td>
                      <td><span class="tier-stamp tier-${tier}">Tier ${tier}</span></td>
                      <td class="num-col">${(Math.max(0, Math.min(1, rate)) * 100).toFixed(1)}%</td>
                      <td class="num-col">${escapeHtml(d.samples ?? d.total ?? d.n_samples ?? 0)}</td>
                    </tr>
                  `;
                })
                .join("")}
            </tbody>
          </table>
        </div>
      `
      : "";

    const ontologyBlockHtml = `
      <div class="card">
        <div class="chart-header">
          <div>
            <h2 class="chart-title">Ontology Auto-Growth</h2>
            <p class="chart-subtitle">Нові атрибути, виявлені у секції extra на кількох незалежних доменах.</p>
          </div>
          <button type="button" id="copy-ontology-yaml-btn" class="btn btn-secondary btn-sm" ${yamlText ? "" : "disabled"}>
            Копіювати YAML
          </button>
        </div>
        ${
          yamlText
            ? `<pre class="yaml-block">${escapeHtml(yamlText)}</pre>`
            : '<p class="empty-hint">Поки немає кандидатів для розширення онтології.</p>'
        }
      </div>
    `;

    containerEl.innerHTML = `
      <div class="results-toolbar">
        <h2 class="chart-title" style="margin:0;">Панель якості та калібрування</h2>
        <button type="button" id="quality-refresh-btn" class="btn btn-secondary btn-sm">Оновити метрики</button>
      </div>
      ${kpiHtml}
      <div class="charts-grid">
        <div class="card">
          <div class="chart-header">
            <div>
              <h3 class="chart-title">Reliability Diagram</h3>
              <p class="chart-subtitle">Ідеальне калібрування відповідає діагоналі y = x (джерело: ${escapeHtml(cal.source || "ledger")}).</p>
            </div>
          </div>
          ${renderReliabilitySvg(cal)}
          <div class="chart-legend">
            <span class="legend-item"><span class="legend-swatch" style="background:var(--accent);"></span>Емпірична точність</span>
            <span class="legend-item"><span class="legend-swatch" style="background:var(--text-muted);"></span>Діагональ y = x</span>
          </div>
        </div>

        <div class="card">
          <div class="chart-header">
            <div>
              <h3 class="chart-title">Надійність доменів (Ledger)</h3>
              <p class="chart-subtitle">Розподіл точності джерел за рівнями довіри Tier A–E.</p>
            </div>
          </div>
          ${renderDomainReliabilitySvg(domains)}
          <div class="chart-legend">
            <span class="legend-item"><span class="legend-swatch" style="background:var(--ok-border);"></span>Tier A</span>
            <span class="legend-item"><span class="legend-swatch" style="background:var(--info-border);"></span>Tier B</span>
            <span class="legend-item"><span class="legend-swatch" style="background:var(--warn-border);"></span>Tier C</span>
            <span class="legend-item"><span class="legend-swatch" style="background:var(--err-border);"></span>Tier D–E</span>
          </div>
          ${domainsTableHtml}
        </div>

        <div class="card chart-card-wide">
          <div class="chart-header">
            <div>
              <h3 class="chart-title">Покриття по категоріях</h3>
              <p class="chart-subtitle">Співвідношення статусів характеристик у кожній категорії каталогу.</p>
            </div>
          </div>
          ${renderCoverageSvg(coverage)}
          <div class="chart-legend">
            <span class="legend-item"><span class="legend-swatch" style="background:var(--ok-border);"></span>verified</span>
            <span class="legend-item"><span class="legend-swatch" style="background:var(--info-border);"></span>single_source</span>
            <span class="legend-item"><span class="legend-swatch" style="background:var(--err-border);"></span>conflict</span>
            <span class="legend-item"><span class="legend-swatch" style="background:var(--neutral-border);"></span>unknown</span>
          </div>
        </div>
      </div>
      ${ontologyBlockHtml}
    `;

    attachTooltips(containerEl, tooltipEl);

    const refreshBtn = containerEl.querySelector("#quality-refresh-btn");
    if (refreshBtn) refreshBtn.addEventListener("click", load);

    const copyBtn = containerEl.querySelector("#copy-ontology-yaml-btn");
    if (copyBtn && yamlText) {
      copyBtn.addEventListener("click", async () => {
        try {
          if (navigator.clipboard?.writeText) {
            await navigator.clipboard.writeText(yamlText);
          } else {
            const ta = document.createElement("textarea");
            ta.value = yamlText;
            document.body.appendChild(ta);
            ta.select();
            document.execCommand("copy");
            ta.remove();
          }
          notify("YAML скопійовано до буфера обміну.", "ok");
        } catch {
          notify("Не вдалося скопіювати YAML.", "err");
        }
      });
    }
  }

  return { load };
}
