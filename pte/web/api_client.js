// PTE Workbench: API Client, SSE Streamer & Safe Formatting Helpers

const HTML_ESCAPE_MAP = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

export function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value).replace(/[&<>"']/g, (ch) => HTML_ESCAPE_MAP[ch]);
}

export function safeUrl(raw) {
  if (!raw || typeof raw !== "string") return "";
  const trimmed = raw.trim();
  try {
    const parsed = new URL(trimmed, window.location.origin);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.href;
    }
  } catch {
    return "";
  }
  return "";
}

export function domainFromUrl(raw) {
  try {
    return new URL(raw).hostname.replace(/^www\./, "");
  } catch {
    return raw || "unknown";
  }
}

export function formatValue(value) {
  if (value === null || value === undefined) return "null";
  if (typeof value === "boolean") return value ? "так" : "ні";
  if (typeof value === "object") {
    try {
      return JSON.stringify(value);
    } catch {
      return String(value);
    }
  }
  return String(value);
}

export function formatConfidence(conf) {
  if (conf === null || conf === undefined || Number.isNaN(Number(conf))) return "–";
  const pct = Math.max(0, Math.min(100, Math.round(Number(conf) * 100)));
  return `${pct}%`;
}

export function formatDuration(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "–";
  const n = Number(ms);
  if (n < 1000) return `${Math.round(n)} мс`;
  return `${(n / 1000).toFixed(2)} с`;
}

export function formatCost(usd) {
  if (usd === null || usd === undefined || Number.isNaN(Number(usd))) return "$0.000";
  return `$${Number(usd).toFixed(4)}`;
}

export function formatNumber(n, digits = 0) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "–";
  return Number(n).toLocaleString("uk-UA", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function highlightSnippetHtml(snippet, rawTerms) {
  const text = snippet === null || snippet === undefined ? "" : String(snippet);
  if (!text) return "";
  const terms = (Array.isArray(rawTerms) ? rawTerms : [rawTerms])
    .map((t) => (t === null || t === undefined ? "" : String(t).trim()))
    .filter((t) => t.length >= 2)
    .sort((a, b) => b.length - a.length);

  // Deduplicate case-insensitively
  const unique = [];
  const seen = new Set();
  for (const t of terms) {
    const k = t.toLowerCase();
    if (!seen.has(k)) {
      seen.add(k);
      unique.push(t);
    }
  }

  if (!unique.length) return escapeHtml(text);

  const escapedPattern = unique
    .slice(0, 8)
    .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
    .join("|");
  const re = new RegExp(`(${escapedPattern})`, "gi");

  let out = "";
  let lastIndex = 0;
  let match;
  while ((match = re.exec(text)) !== null) {
    out += escapeHtml(text.slice(lastIndex, match.index));
    out += `<mark class="snippet-hl">${escapeHtml(match[0])}</mark>`;
    lastIndex = match.index + match[0].length;
    if (match[0].length === 0) break;
  }
  out += escapeHtml(text.slice(lastIndex));
  return out;
}

export function downloadBlob(content, filename, mimeType) {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const text = await res.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { raw: text };
    }
  }
  if (!res.ok) {
    const detail = data?.detail || data?.error || `${res.status} ${res.statusText}`;
    const err = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    err.status = res.status;
    err.payload = data;
    throw err;
  }
  return data;
}

export const api = {
  getHealth() {
    return fetchJson("/health");
  },

  getOntology() {
    return fetchJson("/ontology");
  },

  getOntologyCategory(category) {
    const encoded = category
      .split("/")
      .map((part) => encodeURIComponent(part))
      .join("/");
    return fetchJson(`/ontology/${encoded}`);
  },

  getRuns({ limit = 30, category = "", q = "" } = {}) {
    const params = new URLSearchParams();
    params.set("limit", String(limit));
    if (category) params.set("category", category);
    if (q) params.set("q", q);
    return fetchJson(`/runs?${params.toString()}`);
  },

  explainRun(runId) {
    return fetchJson(`/explain/${encodeURIComponent(runId)}`);
  },

  confirmCandidate(runId, body) {
    return fetchJson(`/runs/${encodeURIComponent(runId)}/confirm`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  },

  exportGolden(runId, { append = false } = {}) {
    return fetchJson(`/runs/${encodeURIComponent(runId)}/export-golden`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ append: Boolean(append) }),
    });
  },

  getDashboardMetrics() {
    return fetchJson("/dashboard/metrics");
  },

  getLedger({ domain = "", category = "", field = "", minSamples = 1, limit = 100 } = {}) {
    const params = new URLSearchParams();
    if (domain) params.set("domain", domain);
    if (category) params.set("category", category);
    if (field) params.set("field", field);
    params.set("min_samples", String(minSamples));
    params.set("limit", String(limit));
    return fetchJson(`/ledger?${params.toString()}`);
  },

  resolveSync(payload, { signal } = {}) {
    return fetchJson("/resolve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  },

  async resolveStream(payload, { onEvent, signal } = {}) {
    const res = await fetch("/resolve/stream", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok) {
      const errText = await res.text().catch(() => "");
      let detail = errText || `${res.status} ${res.statusText}`;
      try {
        const parsed = JSON.parse(errText);
        if (parsed?.detail) detail = parsed.detail;
      } catch {
        // keep raw text
      }
      throw new Error(detail);
    }
    if (!res.body) {
      throw new Error("Браузер не підтримує потокове читання відповіді.");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const dispatchBlock = (rawBlock) => {
      const lines = rawBlock.split(/\r?\n/);
      let eventType = "message";
      const dataLines = [];
      for (const line of lines) {
        if (!line || line.startsWith(":")) continue;
        if (line.startsWith("event:")) {
          eventType = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
      if (!dataLines.length) return;
      const rawData = dataLines.join("\n");
      let parsed = rawData;
      try {
        parsed = JSON.parse(rawData);
      } catch {
        // keep raw string
      }
      if (onEvent) onEvent(eventType, parsed);
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let sepMatch;
        while ((sepMatch = /\r?\n\r?\n/.exec(buffer)) !== null) {
          const block = buffer.slice(0, sepMatch.index);
          buffer = buffer.slice(sepMatch.index + sepMatch[0].length);
          dispatchBlock(block);
        }
      }
      if (buffer.trim()) {
        dispatchBlock(buffer);
      }
    } finally {
      reader.releaseLock();
    }
  },

  submitBatchFormData(formData) {
    return fetchJson("/batch", {
      method: "POST",
      body: formData,
    });
  },

  submitBatchJson(body) {
    return fetchJson("/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  },

  getBatchJob(jobId, includeResults = true) {
    return fetchJson(`/batch/${encodeURIComponent(jobId)}?include_results=${includeResults ? "true" : "false"}`);
  },

  getBatchExportUrl(jobId, format = "csv", partial = false) {
    const params = new URLSearchParams({
      format,
      partial: partial ? "true" : "false",
    });
    return `/batch/${encodeURIComponent(jobId)}/export?${params.toString()}`;
  },

  getMcpStatus() {
    return fetchJson("/mcp/status");
  },

  installMcpTarget(target, action) {
    return fetchJson("/mcp/install", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target, action }),
    });
  },
};
