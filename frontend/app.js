const API_BASE = window.API_BASE_URL || "";

const healthBadge = document.getElementById("healthBadge");
const datasetStats = document.getElementById("datasetStats");
const searchForm = document.getElementById("searchForm");
const queryInput = document.getElementById("queryInput");
const datasetFilter = document.getElementById("datasetFilter");
const topKSelect = document.getElementById("topKSelect");
const alphaSlider = document.getElementById("alphaSlider");
const alphaValue = document.getElementById("alphaValue");
const resultsMeta = document.getElementById("resultsMeta");
const errorBanner = document.getElementById("errorBanner");
const resultsList = document.getElementById("resultsList");

alphaSlider.addEventListener("input", () => {
  alphaValue.textContent = Number(alphaSlider.value).toFixed(2);
});

document.querySelectorAll(".example-chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    queryInput.value = btn.dataset.q;
    runSearch();
  });
});

searchForm.addEventListener("submit", (e) => {
  e.preventDefault();
  runSearch();
});

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function loadHealthAndStats() {
  try {
    const [hRes, dRes] = await Promise.all([
      fetch(`${API_BASE}/health`),
      fetch(`${API_BASE}/api/datasets`),
    ]);

    if (hRes.ok) {
      const h = await hRes.json();
      healthBadge.textContent = h.index_loaded
        ? `Online • ${h.indexed_documents} docs (${h.onnx_enabled ? "ONNX INT8" : "CPU"})`
        : "Online • Index Not Built";
      healthBadge.classList.add("online");
    } else {
      throw new Error("Healthcheck failed");
    }

    if (dRes.ok) {
      const d = await dRes.json();
      datasetStats.innerHTML = d.datasets
        .map(
          (item) => `
          <div class="stat-card">
            <div class="stat-title">${escapeHtml(item.source_dataset)}</div>
            <div class="stat-count">${item.document_count}</div>
            <div class="stat-license">${escapeHtml(item.license)}</div>
          </div>`
        )
        .join("");
    }
  } catch (err) {
    healthBadge.textContent = "API Offline";
    healthBadge.classList.add("offline");
  }
}

async function runSearch() {
  const query = queryInput.value.trim();
  if (query.length < 2) return;

  errorBanner.classList.add("hidden");
  resultsList.innerHTML = `<div class="result-card">Searching across datasets...</div>`;

  const payload = {
    query,
    top_k: Number(topKSelect.value),
    alpha: Number(alphaSlider.value),
    dataset_filter: datasetFilter.value || null,
    include_structured: true,
  };

  try {
    const res = await fetch(`${API_BASE}/api/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${res.status}`);
    }

    const data = await res.json();
    renderResults(data);
  } catch (err) {
    resultsList.innerHTML = "";
    resultsMeta.classList.add("hidden");
    errorBanner.textContent = `Query failed: ${err.message}`;
    errorBanner.classList.remove("hidden");
  }
}

function renderResults(data) {
  resultsMeta.classList.remove("hidden");
  resultsMeta.innerHTML = `
    <span>Found <strong>${data.results.length}</strong> of ${data.total_candidates} candidates</span>
    <span>Latency: <strong>${data.latency_ms} ms</strong> • Backend: <strong>${escapeHtml(data.backend)}</strong> • α=${data.alpha_used}</span>
  `;

  if (!data.results.length) {
    resultsList.innerHTML = `<div class="result-card">No matching records found for your query.</div>`;
    return;
  }

  resultsList.innerHTML = data.results
    .map((item) => {
      const s = item.scores;
      const structBadge = item.structured
        ? `<span class="badge structured">SQL: ${escapeHtml(item.structured.entity_name)} (${escapeHtml(item.structured.status_or_phase)})</span>`
        : "";
      const linkHtml = item.source_url
        ? `<a href="${escapeHtml(item.source_url)}" target="_blank" rel="noopener noreferrer">View Original Source ↗</a>`
        : "";

      return `
        <article class="result-card">
          <div class="result-header">
            <h2 class="result-title">#${item.rank} ${escapeHtml(item.title)}</h2>
            <span class="confidence-badge">${s.confidence.toFixed(1)}% confidence</span>
          </div>
          <div class="badges-row">
            <span class="badge dataset">${escapeHtml(item.source_dataset)}</span>
            <span class="badge">${escapeHtml(item.record_type)}</span>
            <span class="badge">License: ${escapeHtml(item.license)}</span>
            ${structBadge}
          </div>
          <p class="result-snippet">${escapeHtml(item.snippet)}</p>
          <div class="score-bars">
            <div class="score-bar-item">
              <span>Hybrid: ${s.hybrid_score.toFixed(3)}</span>
              <div class="score-bar-track"><div class="score-bar-fill hybrid" style="width:${Math.min(100, s.hybrid_score * 100)}%"></div></div>
            </div>
            <div class="score-bar-item">
              <span>Semantic (BERT/ONNX): ${s.semantic_score.toFixed(3)}</span>
              <div class="score-bar-track"><div class="score-bar-fill" style="width:${Math.min(100, s.semantic_score * 100)}%"></div></div>
            </div>
            <div class="score-bar-item">
              <span>BM25 Lexical: ${s.bm25_score.toFixed(3)}</span>
              <div class="score-bar-track"><div class="score-bar-fill bm25" style="width:${Math.min(100, s.bm25_score * 100)}%"></div></div>
            </div>
          </div>
          <div class="result-footer">${linkHtml}</div>
        </article>
      `;
    })
    .join("");
}

loadHealthAndStats();
