/* ============================================================
   RAG Playground – Frontend Application
   ============================================================ */

'use strict';

// ── State ────────────────────────────────────────────────────────
const state = {
  strategies: [],
  models: [],
  currentSession: null,
  currentChunks: [],
  currentMetrics: null,
  filteredChunks: [],
  // Full document text from upload (not truncated)
  uploadedFullText: null,
  uploadedDocType: null,
};

// ── API helpers ──────────────────────────────────────────────────

async function api(method, path, body = null, isFormData = false) {
  const opts = { method };
  if (body) {
    if (isFormData) {
      opts.body = body;
    } else {
      opts.headers = { 'Content-Type': 'application/json' };
      opts.body = JSON.stringify(body);
    }
  }
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

// ── Initialisation ───────────────────────────────────────────────

async function init() {
  await Promise.all([loadStrategies(), loadModels()]);
  buildStrategyCheckboxes();
  populateCompareModels();
  checkHealth();
  setupStrategyChange();
  setupTabNav();
  setupFileUpload();
}

async function checkHealth() {
  try {
    const h = await api('GET', '/health');
    setStatus('ok', `API v${h.version} · ${h.active_sessions} sessions`);
  } catch {
    setStatus('err', 'API unreachable');
  }
}

function setStatus(type, msg) {
  const dot = document.getElementById('statusDot');
  const txt = document.getElementById('statusText');
  dot.className = `status-dot ${type}`;
  txt.textContent = msg;
}

async function loadStrategies() {
  const data = await api('GET', '/api/strategies');
  state.strategies = data.strategies;
  const sel = document.getElementById('strategySelect');
  sel.innerHTML = state.strategies
    .map(s => `<option value="${s.id}">${s.name}</option>`)
    .join('');
  updateStrategyDesc();
}

async function loadModels() {
  const data = await api('GET', '/api/models');
  state.models = data.models;
  const sel = document.getElementById('modelSelect');
  sel.innerHTML = state.models
    .map(m => `<option value="${m.model_name}" ${m.model_name === data.default_model ? 'selected' : ''}>
      ${m.model_name} (${m.dim}d · ${m.size_mb}MB)
    </option>`)
    .join('');
}

function populateCompareModels() {
  const sel = document.getElementById('compareModel');
  sel.innerHTML = state.models
    .map(m => `<option value="${m.model_name}">${m.model_name}</option>`)
    .join('');
}

function buildStrategyCheckboxes() {
  const container = document.getElementById('strategyCheckboxes');
  container.innerHTML = state.strategies
    .map(s => `
      <label class="checkbox-label">
        <input type="checkbox" value="${s.id}" ${
          ['fixed_size','recursive','sentence','semantic'].includes(s.id) ? 'checked' : ''
        } />
        <span>${s.name}</span>
      </label>`)
    .join('');
}

// ── Tab navigation ───────────────────────────────────────────────

function setupTabNav() {
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const tabId = btn.dataset.tab;
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach(p => {
        p.classList.remove('active');
        p.classList.add('hidden');
      });
      btn.classList.add('active');
      const panel = document.getElementById(`tab-${tabId}`);
      panel.classList.remove('hidden');
      panel.classList.add('active');

      if (tabId === 'metrics' && state.currentMetrics) {
        renderMetricsDetail(state.currentMetrics);
      }
    });
  });
}

// ── Strategy param switching ─────────────────────────────────────

function setupStrategyChange() {
  document.getElementById('strategySelect').addEventListener('change', () => {
    updateStrategyDesc();
    updateParamVisibility();
  });
}

function updateStrategyDesc() {
  const val = document.getElementById('strategySelect').value;
  const s = state.strategies.find(x => x.id === val);
  document.getElementById('strategyDesc').textContent = s ? s.description : '';
  updateParamVisibility();
}

function updateParamVisibility() {
  const val = document.getElementById('strategySelect').value;
  const groups = {
    paramsFixed: ['fixed_size', 'recursive', 'document_aware'],
    paramsSentence: ['sentence'],
    paramsToken: ['token'],
    paramsSemantic: ['semantic'],
    paramsHierarchical: ['hierarchical'],
  };
  Object.entries(groups).forEach(([id, strategies]) => {
    document.getElementById(id).classList.toggle('hidden', !strategies.includes(val));
  });
}

// ── File upload ──────────────────────────────────────────────────

function setupFileUpload() {
  // Clear stored upload text if the user manually edits the textarea
  document.getElementById('textInput').addEventListener('input', () => {
    state.uploadedFullText = null;
    state.uploadedDocType = null;
    document.getElementById('docMeta').style.display = 'none';
  });

  document.getElementById('fileUpload').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    showLoading(`Parsing ${file.name}…`);
    try {
      const fd = new FormData();
      fd.append('file', file);
      const res = await api('POST', '/api/upload', fd, true);

      // Store the full text — this is what runChunking() will use
      state.uploadedFullText = res.full_text;
      state.uploadedDocType = res.doc_type;

      // Show full text in textarea for reference (user can read/scroll it)
      document.getElementById('textInput').value = res.full_text;

      showDocMeta(res.doc_type, res.char_count);

      // Pre-fill compare tab with full text (it supports any size)
      document.getElementById('compareText').value = res.full_text;

      toast(`Uploaded: ${file.name} · ${formatNum(res.char_count)} chars · type: ${res.doc_type}`, 'success');
    } catch (err) {
      toast(`Upload failed: ${err.message}`, 'error');
    } finally {
      hideLoading();
      // Reset file input so re-uploading the same file triggers change again
      e.target.value = '';
    }
  });
}

function showDocMeta(docType, charCount) {
  const meta = document.getElementById('docMeta');
  meta.style.display = 'flex';
  document.getElementById('docType').textContent = docType.toUpperCase();
  document.getElementById('docCharCount').textContent = `${formatNum(charCount)} characters`;
}

// ── Chunking ─────────────────────────────────────────────────────

async function runChunking() {
  // Use the full uploaded text if available; otherwise use whatever is in the textarea
  const text = (state.uploadedFullText || document.getElementById('textInput').value).trim();
  if (!text) { toast('Please enter some text first.', 'error'); return; }

  const strategy = document.getElementById('strategySelect').value;
  showLoading(`Chunking with "${strategy}"…`);

  // Pass detected doc_type from upload if available
  const docType = state.uploadedDocType || 'text';

  const payload = {
    text,
    strategy,
    chunk_size: +document.getElementById('chunkSize').value,
    overlap: +document.getElementById('overlap').value,
    sentences_per_chunk: +document.getElementById('sentencesPerChunk').value,
    overlap_sentences: +document.getElementById('overlapSentences').value,
    max_tokens: +document.getElementById('maxTokens').value,
    overlap_tokens: +document.getElementById('overlapTokens').value,
    parent_chunk_size: +document.getElementById('parentChunkSize').value,
    child_chunk_size: +document.getElementById('childChunkSize').value,
    similarity_threshold: +document.getElementById('simThreshold').value,
    embedding_model: document.getElementById('modelSelect').value,
    doc_type: docType,
    // chunk_size is overridden below for semantic
    chunk_size: strategy === 'semantic'
      ? +document.getElementById('semanticChunkSize').value
      : +document.getElementById('chunkSize').value,
  };

  try {
    const res = await api('POST', '/api/chunk', payload);
    state.currentSession = res.session_id;
    state.currentChunks = res.chunks;
    state.currentMetrics = res.metrics;
    state.filteredChunks = [...res.chunks];

    renderMetricsStrip(res.metrics);
    renderStrategyScores(res.metrics.strategy_scores, res.strategy);
    renderChunks();
    updateSearchSession(res.session_id, res.strategy, res.total_chunks, res.embedding_model);

    toast(`${res.total_chunks} chunks created · Session ready`, 'success');
  } catch (err) {
    toast(`Chunking failed: ${err.message}`, 'error');
  } finally {
    hideLoading();
  }
}

// ── Chunk rendering ───────────────────────────────────────────────

function filterChunks() {
  const q = document.getElementById('chunkSearch').value.toLowerCase();
  state.filteredChunks = q
    ? state.currentChunks.filter(c => c.text.toLowerCase().includes(q))
    : [...state.currentChunks];
  renderChunks();
}

function renderChunks() {
  const container = document.getElementById('chunksContainer');
  const showMeta = document.getElementById('showMetaToggle').checked;
  const chunks = state.filteredChunks;

  document.getElementById('chunksBadge').textContent = chunks.length;
  document.getElementById('chunksBadge').classList.remove('hidden');

  if (!chunks.length) {
    container.innerHTML = '<div class="empty-state">No chunks match your filter.</div>';
    return;
  }

  container.innerHTML = chunks.map(c => {
    const levelBadge = c.metadata?.level
      ? `<span class="badge ${c.metadata.level === 'parent' ? 'badge-yellow' : 'badge-gray'}">${c.metadata.level}</span>`
      : '';
    const headerBadge = c.metadata?.header
      ? `<span class="badge badge-gray" title="${escHtml(c.metadata.header)}">${escHtml(c.metadata.header.substring(0,30))}</span>`
      : '';
    const docTypeBadge = c.metadata?.doc_type
      ? `<span class="badge badge-blue">${c.metadata.doc_type}</span>`
      : '';

    const metaSection = showMeta && Object.keys(c.metadata || {}).length
      ? `<div class="chunk-meta">${JSON.stringify(c.metadata, null, 2)}</div>`
      : '';

    return `
      <div class="chunk-item" data-index="${c.index}">
        <div class="chunk-header">
          <span class="chunk-index">#${c.index}</span>
          <span class="chunk-stats">${c.char_count} chars · ${c.token_count} tokens</span>
          ${levelBadge}${headerBadge}${docTypeBadge}
        </div>
        <div class="chunk-text">${escHtml(c.text)}</div>
        ${metaSection}
      </div>`;
  }).join('');
}

// ── Metrics strip ─────────────────────────────────────────────────

function renderMetricsStrip(m) {
  const strip = document.getElementById('metricsStrip');
  strip.classList.remove('hidden');

  setPill('mChunkCount', 'Chunks', m.chunk_count);
  setPill('mAvgLen', 'Avg Chars', m.avg_char_length);
  setPill('mCoverage', 'Coverage', `${m.coverage_pct}%`);
  setPill('mCoherence', 'Coherence', m.semantic_cohesion_score ? `${m.semantic_cohesion_score}/100` : 'N/A');
  setPill('mQuality', `Quality (${m.quality_grade})`, `${m.overall_quality_score}/100`);

  const rec = document.getElementById('mRecommendation');
  rec.innerHTML = `
    <div class="pill-label">💡 Best Strategy</div>
    <div class="pill-value">${m.strategy_recommendation.replace('_',' ')}</div>`;
}

function setPill(id, label, value) {
  const el = document.getElementById(id);
  el.innerHTML = `<div class="pill-label">${label}</div><div class="pill-value">${value}</div>`;
}

// ── Strategy scores chart ─────────────────────────────────────────

function renderStrategyScores(scores, currentStrategy) {
  const card = document.getElementById('strategyScoresCard');
  card.classList.remove('hidden');
  const chart = document.getElementById('strategyScoresChart');

  const sorted = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  const max = sorted[0]?.[1] || 100;

  chart.innerHTML = sorted.map(([name, score]) => {
    const isBest = score === max;
    const isCurrent = name === currentStrategy;
    const pct = (score / 100 * 100).toFixed(1);
    return `
      <div class="bar-row">
        <span class="bar-label">${name.replace('_',' ')}${isCurrent ? ' ◀' : ''}</span>
        <div class="bar-track">
          <div class="bar-fill ${isBest ? 'best' : ''}" style="width:${pct}%"></div>
        </div>
        <span class="bar-score">${score.toFixed(0)}</span>
      </div>`;
  }).join('');
}

// ── Metrics detail tab ────────────────────────────────────────────

function renderMetricsDetail(m) {
  const container = document.getElementById('metricsDetail');

  const gradeClass = `grade-${m.quality_grade}`;

  container.innerHTML = `
    <!-- Quality overview -->
    <div>
      <div class="metrics-section-title">Overall Quality</div>
      <div style="display:flex;align-items:center;gap:20px;flex-wrap:wrap">
        <div class="grade-display ${gradeClass}">${m.quality_grade}</div>
        <div>
          <div style="font-size:1.6rem;font-weight:800">${m.overall_quality_score}<span style="font-size:.9rem;color:var(--text-muted)">/100</span></div>
          <div style="font-size:.8rem;color:var(--text-muted);margin-top:2px">Composite quality score</div>
        </div>
      </div>
    </div>

    <!-- Recommendation -->
    <div class="recommendation-box">
      <div class="rec-label">💡 Recommended Strategy</div>
      <div class="rec-strategy">${m.strategy_recommendation.replace(/_/g,' ')}</div>
      <div class="rec-reason">${escHtml(m.recommendation_reason)}</div>
    </div>

    <!-- Size metrics -->
    <div>
      <div class="metrics-section-title">Chunk Size Statistics</div>
      <div class="metrics-grid">
        ${metricCard('Chunk Count', m.chunk_count, 'neutral')}
        ${metricCard('Avg Length', `${m.avg_char_length} chars`, 'neutral')}
        ${metricCard('Std Dev', `${m.std_char_length} chars`, colorCv(m.chunk_size_cv))}
        ${metricCard('Min Length', `${m.min_char_length} chars`, 'neutral')}
        ${metricCard('Max Length', `${m.max_char_length} chars`, 'neutral')}
        ${metricCard('Avg Tokens', m.avg_token_count, 'neutral')}
        ${metricCard('Size CV', m.chunk_size_cv.toFixed(3), colorCv(m.chunk_size_cv))}
        ${metricCard('Uniformity', `${m.uniformity_score}%`, colorPct(m.uniformity_score))}
      </div>
    </div>

    <!-- Coverage & quality -->
    <div>
      <div class="metrics-section-title">Coverage &amp; Content Quality</div>
      <div class="metrics-grid">
        ${metricCard('Coverage', `${m.coverage_pct}%`, colorPct(m.coverage_pct))}
        ${metricCard('Short Chunk %', `${(m.short_chunk_ratio*100).toFixed(1)}%`, m.short_chunk_ratio > 0.1 ? 'warn' : 'good')}
        ${metricCard('Long Chunk %', `${(m.long_chunk_ratio*100).toFixed(1)}%`, m.long_chunk_ratio > 0.1 ? 'warn' : 'good')}
        ${metricCard('Overlap Ratio', `${(m.overlap_ratio*100).toFixed(1)}%`, m.overlap_ratio > 0.3 ? 'warn' : 'good')}
        ${metricCard('Info Density', `${(m.avg_information_density*100).toFixed(1)}%`, colorPct(m.avg_information_density*100))}
      </div>
    </div>

    <!-- Semantic -->
    <div>
      <div class="metrics-section-title">Semantic Coherence</div>
      <div class="metrics-grid">
        ${metricCard('Coherence Score', `${m.semantic_cohesion_score}/100`, colorPct(m.semantic_cohesion_score))}
        ${metricCard('Cosine Similarity', m.semantic_coherence.toFixed(4), 'neutral')}
      </div>
    </div>

    <!-- Strategy scores -->
    <div>
      <div class="metrics-section-title">Strategy Suitability Scores</div>
      <div class="bar-chart">${renderScoreBars(m.strategy_scores, m.strategy_used)}</div>
    </div>
  `;
}

function renderScoreBars(scores, currentStrategy) {
  const sorted = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  const max = sorted[0]?.[1] || 100;
  return sorted.map(([name, score]) => {
    const isBest = score === max;
    const isCurrent = name === currentStrategy;
    return `
      <div class="bar-row">
        <span class="bar-label">${name.replace(/_/g,' ')}${isCurrent ? ' ◀' : ''}</span>
        <div class="bar-track">
          <div class="bar-fill ${isBest ? 'best' : ''}" style="width:${score}%"></div>
        </div>
        <span class="bar-score">${score.toFixed(0)}</span>
      </div>`;
  }).join('');
}

function metricCard(label, value, colorClass) {
  return `
    <div class="metric-card">
      <div class="metric-card-label">${label}</div>
      <div class="metric-card-value ${colorClass}">${value}</div>
    </div>`;
}

function colorPct(pct) {
  if (pct >= 80) return 'good';
  if (pct >= 55) return 'warn';
  return 'bad';
}

function colorCv(cv) {
  if (cv <= 0.2) return 'good';
  if (cv <= 0.5) return 'warn';
  return 'bad';
}

// ── Search ────────────────────────────────────────────────────────

function updateSearchSession(sessionId, strategy, chunkCount, model) {
  const el = document.getElementById('searchSessionInfo');
  el.className = 'session-info active';
  el.innerHTML = `
    ✅ Session active &nbsp;·&nbsp; 
    <strong>${chunkCount}</strong> chunks &nbsp;·&nbsp;
    Strategy: <strong>${strategy.replace('_',' ')}</strong> &nbsp;·&nbsp;
    Model: <strong>${model}</strong>
  `;
}

function toggleAlpha() {
  const type = document.getElementById('searchType').value;
  document.getElementById('alphaRow').classList.toggle('hidden', type !== 'hybrid');
}

async function runSearch() {
  const query = document.getElementById('searchQuery').value.trim();
  if (!query) { toast('Enter a query first.', 'error'); return; }
  if (!state.currentSession) { toast('No active session. Chunk a document first.', 'error'); return; }

  showLoading('Searching…');
  try {
    const res = await api('POST', '/api/search', {
      session_id: state.currentSession,
      query,
      search_type: document.getElementById('searchType').value,
      top_k: +document.getElementById('topK').value,
      alpha: +document.getElementById('alphaSlider').value,
    });

    renderSearchResults(res);
    document.getElementById('searchResultsBadge').textContent = res.total_results;
    document.getElementById('searchResultsBadge').classList.remove('hidden');
  } catch (err) {
    toast(`Search failed: ${err.message}`, 'error');
  } finally {
    hideLoading();
  }
}

function renderSearchResults(res) {
  const container = document.getElementById('searchResults');
  if (!res.results.length) {
    container.innerHTML = '<div class="empty-state">No results found.</div>';
    return;
  }

  const maxScore = Math.max(...res.results.map(r => r.score));

  container.innerHTML = res.results.map(r => {
    const pct = maxScore > 0 ? (r.score / maxScore * 100).toFixed(0) : 0;
    const scoreColor = r.score > 0.7 ? 'badge-green' : r.score > 0.4 ? 'badge-yellow' : 'badge-gray';
    const metaKeys = ['dense_rank', 'sparse_rank', 'rrf_score', 'token_count'].filter(k => r.metadata[k] !== undefined);
    const metaStr = metaKeys.map(k => `${k}: ${r.metadata[k]}`).join(' · ');

    return `
      <div class="result-item">
        <div class="result-header">
          <span class="result-rank">Rank #${r.rank}</span>
          <span class="badge badge-blue">Chunk #${r.chunk_index}</span>
          <span class="result-score ${scoreColor}">${r.search_type} · ${r.score.toFixed(4)}</span>
        </div>
        <div class="score-bar"><div class="score-bar-fill" style="width:${pct}%"></div></div>
        <div class="result-text">${escHtml(r.text)}</div>
        ${metaStr ? `<div class="result-meta">${metaStr}</div>` : ''}
      </div>`;
  }).join('');
}

// ── Compare ────────────────────────────────────────────────────────

async function runCompare() {
  const text = document.getElementById('compareText').value.trim();
  if (!text) { toast('Enter text to compare.', 'error'); return; }

  const strategies = Array.from(
    document.querySelectorAll('#strategyCheckboxes input:checked')
  ).map(cb => cb.value);

  if (strategies.length < 2) { toast('Select at least 2 strategies.', 'error'); return; }

  showLoading('Comparing strategies…');
  try {
    const res = await api('POST', '/api/compare', {
      text,
      strategies,
      chunk_size: +document.getElementById('compareChunkSize').value,
      overlap: 64,
      embedding_model: document.getElementById('compareModel').value,
      doc_type: 'text',
    });
    renderCompareResults(res);
  } catch (err) {
    toast(`Compare failed: ${err.message}`, 'error');
  } finally {
    hideLoading();
  }
}

function renderCompareResults(res) {
  const container = document.getElementById('compareResults');

  const tableRows = res.results
    .sort((a, b) => b.overall_quality_score - a.overall_quality_score)
    .map(r => {
      const isBest = r.strategy === res.best_strategy;
      const gradeClass = `badge-${r.quality_grade === 'A' ? 'green' : r.quality_grade === 'B' ? 'blue' : r.quality_grade === 'C' ? 'yellow' : 'red'}`;
      return `
        <tr class="${isBest ? 'best-row' : ''}">
          <td><strong>${r.strategy.replace(/_/g,' ')}</strong> ${isBest ? '🏆' : ''}</td>
          <td>${r.chunk_count}</td>
          <td>${r.avg_char_length}</td>
          <td>${r.chunk_size_cv.toFixed(3)}</td>
          <td>${r.semantic_cohesion_score}</td>
          <td>${r.coverage_pct}%</td>
          <td><strong>${r.overall_quality_score}</strong></td>
          <td><span class="badge ${gradeClass}">${r.quality_grade}</span></td>
        </tr>`;
    }).join('');

  const previewCards = res.results.map(r => `
    <div class="compare-strategy-card ${r.strategy === res.best_strategy ? 'is-best' : ''}">
      <div class="compare-strategy-name">
        ${r.strategy.replace(/_/g,' ')}
        ${r.strategy === res.best_strategy ? '<span class="badge badge-green">Best</span>' : ''}
        <span class="badge badge-gray">${r.chunk_count} chunks</span>
      </div>
      ${r.chunks_preview.map((p, i) =>
        `<div class="compare-chunk-preview"><strong>#${i}</strong> ${escHtml(p)}…</div>`
      ).join('')}
    </div>`).join('');

  container.innerHTML = `
    <div class="winner-card">
      <div class="winner-label">🏆 Best Strategy</div>
      <div class="winner-strategy">${res.best_strategy.replace(/_/g,' ')}</div>
      <div style="font-size:.8rem;color:#a0b2ff;margin-bottom:6px">Quality score: ${res.best_quality_score}/100</div>
      <div class="winner-reason">${escHtml(res.recommendation_reason)}</div>
    </div>

    <div class="card">
      <h3 class="card-header">Metrics Comparison</h3>
      <div class="compare-table-wrapper">
        <table class="compare-table">
          <thead>
            <tr>
              <th>Strategy</th><th>Chunks</th><th>Avg Chars</th>
              <th>CV</th><th>Coherence</th><th>Coverage</th>
              <th>Quality</th><th>Grade</th>
            </tr>
          </thead>
          <tbody>${tableRows}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h3 class="card-header">Chunk Previews</h3>
      <div class="compare-preview-list">${previewCards}</div>
    </div>
  `;
}

// ── Toast ─────────────────────────────────────────────────────────

let _toastTimer = null;
function toast(msg, type = '') {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = `toast ${type}`;
  el.classList.remove('hidden');
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => el.classList.add('hidden'), 4000);
}

// ── Loading ────────────────────────────────────────────────────────

function showLoading(msg = 'Processing…') {
  document.getElementById('loadingMsg').textContent = msg;
  document.getElementById('loadingOverlay').classList.remove('hidden');
}

function hideLoading() {
  document.getElementById('loadingOverlay').classList.add('hidden');
}

// ── Utilities ──────────────────────────────────────────────────────

function escHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function formatNum(n) {
  return n.toLocaleString();
}

// ── Boot ──────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', init);
