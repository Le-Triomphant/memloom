"""Embedded single-page HTML/CSS/JS frontend for the local loopback `memloom web` console."""

from __future__ import annotations

import html


def render_console_html(*, csrf_token: str) -> str:
    """Render the self-contained SPA with the startup Session Token embedded in a meta tag."""
    escaped_token = html.escape(csrf_token, quote=True)
    return _CONSOLE_HTML_TEMPLATE.replace("__CSRF_TOKEN__", escaped_token)


_CONSOLE_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="memloom-csrf-token" content="__CSRF_TOKEN__">
<title>memloom · Local Console</title>
<style>
  :root {
    --bg: #0f1419;
    --surface: #171e26;
    --surface-2: #1f2934;
    --border: #2c3846;
    --text: #e6edf3;
    --muted: #8b9bb0;
    --accent: #3b82f6;
    --accent-hover: #2563eb;
    --ok: #22c55e;
    --warn: #f59e0b;
    --err: #ef4444;
    --purple: #a855f7;
    --teal: #14b8a6;
    --radius: 10px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: var(--sans);
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 24px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 20;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 1.08rem;
  }
  .brand .pill {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(59,130,246,0.16);
    color: #93c5fd;
    border: 1px solid rgba(59,130,246,0.35);
  }
  nav {
    display: flex;
    gap: 8px;
  }
  nav button {
    background: transparent;
    color: var(--muted);
    border: 1px solid transparent;
    padding: 7px 14px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 0.9rem;
    font-weight: 600;
  }
  nav button.active {
    background: var(--surface-2);
    color: var(--text);
    border-color: var(--border);
  }
  nav button:hover:not(.active) {
    color: var(--text);
  }
  main {
    max-width: 1220px;
    margin: 0 auto;
    padding: 20px 24px 48px;
  }
  .panel { display: none; }
  .panel.active { display: block; }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px;
    margin-bottom: 18px;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px;
    margin-bottom: 16px;
  }
  .card h2, .card h3 {
    margin: 0 0 10px;
    font-size: 1rem;
    font-weight: 650;
  }
  .kpi-label {
    font-size: 0.78rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .kpi-val {
    font-size: 1.55rem;
    font-weight: 700;
    margin-top: 4px;
  }
  .kpi-sub {
    font-size: 0.8rem;
    color: var(--muted);
    margin-top: 4px;
  }
  .badge {
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text);
    margin-right: 5px;
    margin-bottom: 4px;
  }
  .badge.ok { background: rgba(34,197,94,0.16); color: #86efac; border-color: rgba(34,197,94,0.4); }
  .badge.warn { background: rgba(245,158,11,0.16); color: #fcd34d; border-color: rgba(245,158,11,0.4); }
  .badge.err { background: rgba(239,68,68,0.16); color: #fca5a5; border-color: rgba(239,68,68,0.4); }
  .badge.local-only { background: rgba(168,85,247,0.18); color: #d8b4fe; border-color: rgba(168,85,247,0.45); }
  .badge.procedural { background: rgba(20,184,166,0.18); color: #5eead4; border-color: rgba(20,184,166,0.45); }
  .badge.pinned { background: rgba(59,130,246,0.18); color: #93c5fd; border-color: rgba(59,130,246,0.45); }
  .row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
  }
  .form-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 12px;
  }
  label.field {
    display: flex;
    flex-direction: column;
    gap: 5px;
    font-size: 0.84rem;
    color: var(--muted);
  }
  input[type="text"], input[type="password"], input[type="number"], select, textarea {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
    font-size: 0.88rem;
    font-family: inherit;
  }
  textarea { min-height: 70px; font-family: var(--mono); font-size: 0.82rem; }
  label.check {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.85rem;
    color: var(--text);
    cursor: pointer;
  }
  button.btn {
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 13px;
    font-size: 0.86rem;
    font-weight: 600;
    cursor: pointer;
  }
  button.btn:hover { border-color: #4b5d73; }
  button.btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.btn.primary:hover { background: var(--accent-hover); }
  button.btn.ok { background: rgba(34,197,94,0.18); border-color: rgba(34,197,94,0.45); color: #86efac; }
  button.btn.danger { background: rgba(239,68,68,0.18); border-color: rgba(239,68,68,0.45); color: #fca5a5; }
  .item-card {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    margin-bottom: 10px;
    cursor: pointer;
  }
  .item-card:hover { border-color: var(--accent); }
  .item-title { font-weight: 650; margin-bottom: 4px; }
  .item-snippet { color: var(--muted); font-size: 0.86rem; white-space: pre-wrap; }
  .split {
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 900px) { .split { grid-template-columns: 1fr; } }
  pre.code {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    overflow: auto;
    font-family: var(--mono);
    font-size: 0.8rem;
    max-height: 420px;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .toast {
    position: fixed;
    bottom: 18px;
    right: 22px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 0.88rem;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    display: none;
    z-index: 40;
    max-width: 440px;
  }
  .toast.show { display: block; }
  .toast.ok { border-color: var(--ok); }
  .toast.err { border-color: var(--err); }
  .muted { color: var(--muted); font-size: 0.85rem; }
  .list-tight { margin: 6px 0 0; padding-left: 18px; font-size: 0.86rem; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>memloom</span>
    <span class="pill">Loopback Console</span>
  </div>
  <nav>
    <button type="button" class="active" data-tab="health">Health &amp; Reviews</button>
    <button type="button" data-tab="memories">Memory Browser</button>
    <button type="button" data-tab="config">Config Center</button>
  </nav>
</header>

<main>
  <!-- TAB 1: HEALTH & REVIEWS -->
  <section id="tab-health" class="panel active">
    <div class="row" style="justify-content: space-between; margin-bottom: 12px;">
      <div class="muted" id="health-meta">Loading health status...</div>
      <button type="button" class="btn" id="btn-refresh-health">Refresh</button>
    </div>
    <div class="grid" id="health-kpis"></div>

    <div class="split">
      <div>
        <div class="card">
          <div class="row" style="justify-content: space-between;">
            <h2>Consolidation Resilience &amp; Circuit Breaker</h2>
            <button type="button" class="btn" id="btn-reset-circuit">Reset Circuit</button>
          </div>
          <div id="circuit-body" class="muted">Loading...</div>
        </div>
        <div class="card">
          <h2>Doctor Diagnostics</h2>
          <div id="doctor-body" class="muted">Loading...</div>
        </div>
      </div>

      <div class="card">
        <div class="row" style="justify-content: space-between; margin-bottom: 10px;">
          <h2 style="margin: 0;">Review Queue</h2>
          <select id="review-status-filter">
            <option value="pending" selected>Pending</option>
            <option value="approved">Approved</option>
            <option value="rejected">Rejected</option>
            <option value="all">All</option>
          </select>
        </div>
        <div id="review-list" class="muted">Loading...</div>
      </div>
    </div>
  </section>

  <!-- TAB 2: MEMORY BROWSER -->
  <section id="tab-memories" class="panel">
    <div class="card">
      <div class="form-grid" style="margin-bottom: 10px;">
        <label class="field">
          Search Query (leave empty to browse recent items)
          <input type="text" id="mem-query" placeholder="e.g. deployment, preferences, SQLite...">
        </label>
        <label class="field">
          Retrieval Mode
          <select id="mem-mode">
            <option value="hybrid" selected>hybrid</option>
            <option value="local">local</option>
            <option value="fts">fts</option>
          </select>
        </label>
        <label class="field">
          Scope Filter
          <input type="text" id="mem-scope" placeholder="e.g. global or project/demo">
        </label>
        <label class="field">
          Layer Filter
          <select id="mem-layer">
            <option value="">All Layers</option>
            <option value="episodic">episodic</option>
            <option value="semantic">semantic</option>
            <option value="procedural">procedural</option>
            <option value="working">working</option>
          </select>
        </label>
      </div>
      <div class="row" style="justify-content: space-between;">
        <div class="row">
          <label class="check"><input type="checkbox" id="mem-strict-scope"> strict_scope</label>
          <label class="check"><input type="checkbox" id="mem-include-archived"> include_archived</label>
          <label class="check"><input type="checkbox" id="mem-include-expired"> include_expired</label>
        </div>
        <button type="button" class="btn primary" id="btn-search-mem">Search / Browse</button>
      </div>
    </div>

    <div class="split">
      <div class="card">
        <div class="row" style="justify-content: space-between; margin-bottom: 10px;">
          <h2 style="margin: 0;">Results</h2>
          <span class="muted" id="mem-results-meta"></span>
        </div>
        <div id="mem-results" class="muted">Run a query or click Search / Browse.</div>
      </div>
      <div class="card">
        <h2>Item Detail &amp; Lifecycle</h2>
        <div id="mem-detail" class="muted">Select an item on the left to inspect its full content and lifecycle actions.</div>
      </div>
    </div>
  </section>

  <!-- TAB 3: CONFIG CENTER -->
  <section id="tab-config" class="panel">
    <div class="card">
      <div class="row" style="justify-content: space-between; margin-bottom: 10px;">
        <h2 style="margin: 0;">Primary Embedding Configuration</h2>
        <select id="preset-embed"><option value="">Apply Embed Preset...</option></select>
      </div>
      <div class="form-grid">
        <label class="field">Provider <input type="text" id="cfg-embed-provider"></label>
        <label class="field">API Base <input type="text" id="cfg-embed-base"></label>
        <label class="field">Model ID <input type="text" id="cfg-embed-model"></label>
        <label class="field">Target Dim <input type="number" id="cfg-embed-dim" min="1"></label>
        <label class="field">Batch Size <input type="number" id="cfg-embed-batch" min="1"></label>
        <label class="field">Timeout (s) <input type="number" id="cfg-embed-timeout" min="1" step="0.5"></label>
        <label class="field">API Key Env Var <input type="text" id="cfg-embed-env"></label>
        <label class="field">
          Secret Action (<span id="cfg-embed-secret-status"></span>)
          <select id="cfg-embed-secret-action">
            <option value="keep">Keep existing</option>
            <option value="set">Set new secret</option>
            <option value="clear">Clear secret</option>
          </select>
        </label>
        <label class="field">New API Key (write-only, never echoed) <input type="password" id="cfg-embed-secret-val" autocomplete="off" placeholder="Only used when action = Set"></label>
      </div>
      <div class="row" style="margin-top: 10px;">
        <label class="check"><input type="checkbox" id="cfg-embed-mrl"> supports_mrl</label>
      </div>
    </div>

    <div class="card">
      <div class="row" style="justify-content: space-between; margin-bottom: 10px;">
        <h2 style="margin: 0;">Sleep Consolidator Configuration</h2>
        <select id="preset-cons"><option value="">Apply Consolidator Preset...</option></select>
      </div>
      <div class="form-grid">
        <label class="field">API Base <input type="text" id="cfg-cons-base"></label>
        <label class="field">Model ID <input type="text" id="cfg-cons-model"></label>
        <label class="field">Timeout (s) <input type="number" id="cfg-cons-timeout" min="1" step="1"></label>
        <label class="field">Batch Limit <input type="number" id="cfg-cons-batch" min="1"></label>
        <label class="field">Min Batch Limit <input type="number" id="cfg-cons-min-batch" min="1"></label>
        <label class="field">API Key Env Var <input type="text" id="cfg-cons-env"></label>
        <label class="field">
          Secret Action (<span id="cfg-cons-secret-status"></span>)
          <select id="cfg-cons-secret-action">
            <option value="keep">Keep existing</option>
            <option value="set">Set new secret</option>
            <option value="clear">Clear secret</option>
          </select>
        </label>
        <label class="field">New API Key (write-only, never echoed) <input type="password" id="cfg-cons-secret-val" autocomplete="off" placeholder="Only used when action = Set"></label>
      </div>
      <div class="row" style="margin-top: 10px;">
        <label class="check"><input type="checkbox" id="cfg-cons-adaptive"> adaptive_batch_shrink (auto-shrink on timeout/524)</label>
      </div>
    </div>

    <div class="card">
      <h2>Offline CPU Fallback</h2>
      <div class="form-grid">
        <label class="field">Model Directory Name <input type="text" id="cfg-fb-dir"></label>
        <div class="field">
          <span>Provider Policy</span>
          <div class="muted" id="cfg-fb-info">Locked to CPUExecutionProvider</div>
        </div>
      </div>
      <div class="row" style="margin-top: 10px;">
        <label class="check"><input type="checkbox" id="cfg-fb-enabled"> Enable offline CPU fallback</label>
      </div>
    </div>

    <div class="row" style="margin-bottom: 14px;">
      <button type="button" class="btn" id="btn-cfg-dryrun">Preview Changes (Dry-Run)</button>
      <button type="button" class="btn primary" id="btn-cfg-save">Save Configuration</button>
      <button type="button" class="btn ok" id="btn-cfg-probe">Test Connectivity</button>
    </div>

    <div class="card" id="cfg-output-card" style="display: none;">
      <h3 id="cfg-output-title">Result</h3>
      <pre class="code" id="cfg-output-body"></pre>
    </div>
  </section>
</main>

<div id="toast" class="toast"></div>

<script>
(function () {
  const tokenMeta = document.querySelector('meta[name="memloom-csrf-token"]');
  const CSRF_TOKEN = tokenMeta ? tokenMeta.getAttribute('content') : '';
  let presetsCache = { embedding: [], consolidator: [] };
  let selectedItemId = null;

  function showToast(msg, kind = 'ok') {
    const el = document.getElementById('toast');
    el.textContent = msg;
    el.className = 'toast show ' + kind;
    clearTimeout(el._timer);
    el._timer = setTimeout(() => { el.className = 'toast'; }, 4200);
  }

  function esc(str) {
    return String(str == null ? '' : str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  async function apiGet(path) {
    const res = await fetch(path, { credentials: 'same-origin' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    return data;
  }

  async function apiPost(path, payload) {
    const res = await fetch(path, {
      method: 'POST',
      credentials: 'same-origin',
      headers: {
        'Content-Type': 'application/json',
        'X-Memloom-Token': CSRF_TOKEN,
      },
      body: JSON.stringify(payload || {}),
    });
    const data = await res.json();
    if (!res.ok) {
      const errMsg = Array.isArray(data.errors) ? data.errors.join('; ') : (data.error || ('HTTP ' + res.status));
      throw new Error(errMsg);
    }
    return data;
  }

  // Tab switching
  document.querySelectorAll('nav button[data-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
      if (btn.dataset.tab === 'health') { loadHealth(); loadReviews(); }
      if (btn.dataset.tab === 'memories') { searchMemories(); }
      if (btn.dataset.tab === 'config') { loadConfig(); }
    });
  });

  // --- HEALTH & REVIEWS ---
  async function loadHealth() {
    try {
      const data = await apiGet('/api/health');
      const meta = document.getElementById('health-meta');
      if (!data.initialized) {
        meta.textContent = 'Workspace not initialized yet (run `memloom init` after configuring endpoints).';
        document.getElementById('health-kpis').innerHTML = '';
        document.getElementById('circuit-body').innerHTML = '<div class="muted">No consolidation state yet.</div>';
        document.getElementById('doctor-body').innerHTML = '<div class="muted">Initialize the vault to inspect database health.</div>';
        return;
      }
      const st = data.status;
      const doc = data.doctor;
      const tick = data.tick_state || {};
      meta.textContent = 'Checked at ' + (doc.checked_at || 'now') + ' · Overall: ' + (doc.status || 'unknown').toUpperCase();

      const covEntries = Object.entries(st.vector_coverage_by_role || {})
        .map(([k, v]) => k + ': ' + (Number(v) * 100).toFixed(1) + '%')
        .join(' · ') || 'n/a';
      const pendEntries = Object.entries(st.pending_embed_by_role || {})
        .map(([k, v]) => k + ': ' + v)
        .join(' · ') || '0';
      const deadLetters = (((doc.checks || {}).pending_embed || {}).dead_letter_total) || 0;

      document.getElementById('health-kpis').innerHTML = [
        kpi('Total Items / Chunks', st.total_items + ' / ' + st.total_chunks, 'local_only: ' + st.local_only_count),
        kpi('Vector Coverage', covEntries, 'Pending embed: ' + pendEntries),
        kpi('Consolidation Backlog', String(st.inbox_pending_count), 'Oldest: ' + (st.oldest_pending_age_hours != null ? st.oldest_pending_age_hours + 'h' : 'none')),
        kpi('Pending Reviews / Dead Letters', st.review_pending_count + ' / ' + deadLetters, 'Doctor: ' + doc.status),
      ].join('');

      const circuitBadge = tick.circuit_open
        ? '<span class="badge err">CIRCUIT OPEN</span>'
        : (tick.circuit_state === 'half_open'
            ? '<span class="badge warn">HALF-OPEN</span>'
            : '<span class="badge ok">CLOSED</span>');
      const batchBadge = tick.batch_degraded
        ? '<span class="badge warn">DEGRADED ' + tick.effective_batch_limit + '/' + tick.configured_batch_limit + '</span>'
        : '<span class="badge ok">BATCH ' + tick.effective_batch_limit + '/' + tick.configured_batch_limit + '</span>';
      document.getElementById('circuit-body').innerHTML =
        '<div>' + circuitBadge + batchBadge + '</div>' +
        '<ul class="list-tight">' +
          '<li>Consecutive failures: <strong>' + esc(tick.consecutive_failures) + ' / ' + esc(tick.max_consecutive_failures) + '</strong></li>' +
          '<li>Last failure kind: <code>' + esc(tick.last_failure_kind || 'none') + '</code>' + (tick.last_http_status ? ' (HTTP ' + esc(tick.last_http_status) + ')' : '') + '</li>' +
          '<li>Next retry after: ' + esc(tick.next_retry_after || 'immediate') + '</li>' +
          '<li>Last success: ' + esc(tick.last_success_at || 'never') + '</li>' +
          (tick.last_error ? '<li>Last error: <code>' + esc(tick.last_error) + '</code></li>' : '') +
        '</ul>';

      const errs = (doc.errors || []).map(e => '<li style="color:#fca5a5;">' + esc(e) + '</li>').join('');
      const warns = (doc.warnings || []).map(w => '<li style="color:#fcd34d;">' + esc(w) + '</li>').join('');
      const docBadge = doc.status === 'healthy' ? 'ok' : (doc.status === 'warn' ? 'warn' : 'err');
      document.getElementById('doctor-body').innerHTML =
        '<div><span class="badge ' + docBadge + '">' + esc(doc.status.toUpperCase()) + '</span>' +
        '<span class="badge">dead_letters: ' + esc(deadLetters) + '</span>' +
        '<span class="badge">schema_v' + esc((((doc.checks || {}).db_schema || {}).current_version) || '?') + '</span></div>' +
        (errs ? '<h4>Errors</h4><ul class="list-tight">' + errs + '</ul>' : '') +
        (warns ? '<h4>Warnings</h4><ul class="list-tight">' + warns + '</ul>' : '') +
        (!errs && !warns ? '<p class="muted">All diagnostic checks passed.</p>' : '');
    } catch (err) {
      showToast('Health load failed: ' + err.message, 'err');
    }
  }

  function kpi(label, val, sub) {
    return '<div class="card" style="margin-bottom:0;"><div class="kpi-label">' + esc(label) +
      '</div><div class="kpi-val">' + esc(val) + '</div><div class="kpi-sub">' + esc(sub) + '</div></div>';
  }

  async function loadReviews() {
    const status = document.getElementById('review-status-filter').value;
    try {
      const data = await apiGet('/api/reviews?status=' + encodeURIComponent(status));
      const box = document.getElementById('review-list');
      const entries = data.entries || [];
      if (!entries.length) {
        box.innerHTML = '<div class="muted">No review proposals for status "' + esc(status) + '".</div>';
        return;
      }
      box.innerHTML = entries.map(e => {
        const badgeCls = e.status === 'pending' ? 'warn' : (e.status === 'approved' ? 'ok' : 'err');
        const actions = e.status === 'pending'
          ? '<div class="row" style="margin-top:8px;">' +
              '<button type="button" class="btn ok" data-rev-act="approve" data-rev-id="' + esc(e.review_id) + '">Approve</button>' +
              '<button type="button" class="btn danger" data-rev-act="reject" data-rev-id="' + esc(e.review_id) + '">Reject</button>' +
            '</div>'
          : '';
        return '<div class="item-card" style="cursor:default;">' +
          '<div><span class="badge ' + badgeCls + '">' + esc(e.status) + '</span>' +
          '<span class="badge procedural">' + esc(e.action_type) + '</span>' +
          '<span class="muted">' + esc(e.review_id) + '</span></div>' +
          '<div class="item-title">' + esc(e.proposed_title || e.proposed_slug || e.target_item_id || '(proposal)') + '</div>' +
          '<div class="item-snippet">' + esc(e.reason || '') + '</div>' +
          (e.proposed_content ? '<pre class="code" style="margin-top:8px;max-height:140px;">' + esc(e.proposed_content) + '</pre>' : '') +
          actions +
        '</div>';
      }).join('');
      box.querySelectorAll('button[data-rev-act]').forEach(btn => {
        btn.addEventListener('click', async () => {
          const action = btn.dataset.revAct;
          const revId = btn.dataset.revId;
          const note = window.prompt('Optional review note for ' + action + ':', '') || '';
          try {
            await apiPost('/api/reviews/' + encodeURIComponent(revId) + '/decision', { action, note });
            showToast('Review ' + revId + ' ' + action + 'd', 'ok');
            loadReviews();
            loadHealth();
          } catch (err) {
            showToast('Decision failed: ' + err.message, 'err');
          }
        });
      });
    } catch (err) {
      showToast('Reviews load failed: ' + err.message, 'err');
    }
  }

  document.getElementById('btn-refresh-health').addEventListener('click', () => { loadHealth(); loadReviews(); });
  document.getElementById('review-status-filter').addEventListener('change', loadReviews);
  document.getElementById('btn-reset-circuit').addEventListener('click', async () => {
    try {
      await apiPost('/api/tick/reset-circuit', { reset_batch_limit: false });
      showToast('Circuit breaker reset.', 'ok');
      loadHealth();
    } catch (err) {
      showToast('Reset failed: ' + err.message, 'err');
    }
  });

  // --- MEMORY BROWSER ---
  async function searchMemories() {
    const params = new URLSearchParams();
    const q = document.getElementById('mem-query').value.trim();
    if (q) params.set('q', q);
    params.set('mode', document.getElementById('mem-mode').value);
    const scope = document.getElementById('mem-scope').value.trim();
    if (scope) params.set('scope', scope);
    const layer = document.getElementById('mem-layer').value;
    if (layer) params.set('layer', layer);
    if (document.getElementById('mem-strict-scope').checked) params.set('strict_scope', '1');
    if (document.getElementById('mem-include-archived').checked) params.set('include_archived', '1');
    if (document.getElementById('mem-include-expired').checked) params.set('include_expired', '1');
    try {
      const data = await apiGet('/api/memories?' + params.toString());
      document.getElementById('mem-results-meta').textContent =
        (data.mode_used || 'browse') + ' · ' + (data.items || []).length + ' items';
      const box = document.getElementById('mem-results');
      const items = data.items || [];
      if (!items.length) {
        box.innerHTML = '<div class="muted">No matching memories found.</div>';
        return;
      }
      box.innerHTML = items.map(it => {
        let badges = '<span class="badge">' + esc(it.layer) + '</span>' +
          '<span class="badge">' + esc(it.status) + '</span>' +
          '<span class="badge">scope:' + esc(it.scope || 'global') + '</span>';
        if (it.local_only) badges += '<span class="badge local-only">local_only</span>';
        if (it.procedural_rule) badges += '<span class="badge procedural">procedural_rule</span>';
        if (it.pinned) badges += '<span class="badge pinned">pinned</span>';
        return '<div class="item-card" data-item-id="' + esc(it.item_id) + '">' +
          '<div>' + badges + '</div>' +
          '<div class="item-title">' + esc(it.title || it.item_id) + '</div>' +
          '<div class="item-snippet">' + esc(it.snippet || it.l0_summary || '') + '</div>' +
        '</div>';
      }).join('');
      box.querySelectorAll('.item-card[data-item-id]').forEach(card => {
        card.addEventListener('click', () => loadMemoryDetail(card.dataset.itemId));
      });
    } catch (err) {
      showToast('Memory search failed: ' + err.message, 'err');
    }
  }

  async function loadMemoryDetail(itemId) {
    selectedItemId = itemId;
    try {
      const data = await apiGet('/api/memories/' + encodeURIComponent(itemId));
      const it = data.item;
      const box = document.getElementById('mem-detail');
      let badges = '<span class="badge">' + esc(it.layer) + '</span>' +
        '<span class="badge">' + esc(it.status) + '</span>' +
        '<span class="badge">scope:' + esc(it.scope || 'global') + '</span>';
      if (it.local_only) badges += '<span class="badge local-only">local_only</span>';
      if (it.procedural_rule) badges += '<span class="badge procedural">procedural_rule</span>';
      if (it.pinned) badges += '<span class="badge pinned">pinned</span>';

      const pinAct = it.pinned ? 'unpin' : 'pin';
      const archAct = it.status === 'archived' ? 'unarchive' : 'archive';
      box.innerHTML =
        '<div>' + badges + '</div>' +
        '<h3 style="margin-top:8px;">' + esc(it.title || it.item_id) + '</h3>' +
        '<div class="muted" style="margin-bottom:8px;">ID: <code>' + esc(it.item_id) + '</code> · Updated: ' + esc(it.updated_at) + '</div>' +
        '<pre class="code">' + esc(it.content || it.l0_summary || '') + '</pre>' +
        '<div class="row" style="margin-top:10px;">' +
          '<button type="button" class="btn" data-lc="' + pinAct + '">' + pinAct.toUpperCase() + '</button>' +
          '<button type="button" class="btn" data-lc="' + archAct + '">' + archAct.toUpperCase() + '</button>' +
        '</div>';
      box.querySelectorAll('button[data-lc]').forEach(btn => {
        btn.addEventListener('click', async () => {
          const action = btn.dataset.lc;
          const reason = window.prompt('Optional audit reason for ' + action + ':', '') || '';
          try {
            await apiPost('/api/memories/' + encodeURIComponent(itemId) + '/lifecycle', { action, reason });
            showToast('Applied ' + action + ' to ' + itemId, 'ok');
            loadMemoryDetail(itemId);
            searchMemories();
          } catch (err) {
            showToast('Lifecycle action failed: ' + err.message, 'err');
          }
        });
      });
    } catch (err) {
      showToast('Failed to load detail: ' + err.message, 'err');
    }
  }

  document.getElementById('btn-search-mem').addEventListener('click', searchMemories);
  document.getElementById('mem-query').addEventListener('keydown', e => {
    if (e.key === 'Enter') searchMemories();
  });

  // --- CONFIG CENTER ---
  async function loadConfig() {
    try {
      const data = await apiGet('/api/config');
      presetsCache = data.presets || { embedding: [], consolidator: [] };
      const embSel = document.getElementById('preset-embed');
      embSel.innerHTML = '<option value="">Apply Embed Preset...</option>' +
        presetsCache.embedding.map(p => '<option value="' + esc(p.key) + '">' + esc(p.label) + '</option>').join('');
      const consSel = document.getElementById('preset-cons');
      consSel.innerHTML = '<option value="">Apply Consolidator Preset...</option>' +
        presetsCache.consolidator.map(p => '<option value="' + esc(p.key) + '">' + esc(p.label) + '</option>').join('');

      const s = data.summary;
      const pe = s.primary_embed;
      const co = s.consolidator;
      const fb = s.offline_fallback;
      document.getElementById('cfg-embed-provider').value = pe.provider || '';
      document.getElementById('cfg-embed-base').value = pe.api_base || '';
      document.getElementById('cfg-embed-model').value = pe.model_id || '';
      document.getElementById('cfg-embed-dim').value = pe.target_dim || 1536;
      document.getElementById('cfg-embed-batch').value = pe.batch_size || 16;
      document.getElementById('cfg-embed-timeout').value = pe.timeout_s || 30;
      document.getElementById('cfg-embed-env').value = pe.api_key_env || 'MEMORY_API_KEY';
      document.getElementById('cfg-embed-mrl').checked = !!pe.supports_mrl;
      document.getElementById('cfg-embed-secret-status').textContent = pe.secret_masked + ' · ' + pe.secret_source;
      document.getElementById('cfg-embed-secret-action').value = 'keep';
      document.getElementById('cfg-embed-secret-val').value = '';

      document.getElementById('cfg-cons-base').value = co.api_base || '';
      document.getElementById('cfg-cons-model').value = co.model_id || '';
      document.getElementById('cfg-cons-timeout').value = co.timeout_s || 180;
      document.getElementById('cfg-cons-batch').value = co.batch_limit || 8;
      document.getElementById('cfg-cons-min-batch').value = co.min_batch_limit || 1;
      document.getElementById('cfg-cons-adaptive').checked = co.adaptive_batch_shrink !== false;
      document.getElementById('cfg-cons-env').value = co.api_key_env || 'MEMORY_CONSOLIDATE_API_KEY';
      document.getElementById('cfg-cons-secret-status').textContent = co.secret_masked + ' · ' + co.secret_source;
      document.getElementById('cfg-cons-secret-action').value = 'keep';
      document.getElementById('cfg-cons-secret-val').value = '';

      document.getElementById('cfg-fb-dir').value = fb.model_dir || '';
      document.getElementById('cfg-fb-enabled').checked = !!fb.enabled;
      document.getElementById('cfg-fb-info').textContent =
        fb.provider + ' · model present: ' + (fb.model_path_exists ? 'yes' : 'no');
    } catch (err) {
      showToast('Config load failed: ' + err.message, 'err');
    }
  }

  document.getElementById('preset-embed').addEventListener('change', e => {
    const p = presetsCache.embedding.find(x => x.key === e.target.value);
    if (!p) return;
    if (p.provider) document.getElementById('cfg-embed-provider').value = p.provider;
    if (p.api_base) document.getElementById('cfg-embed-base').value = p.api_base;
    if (p.model_id) document.getElementById('cfg-embed-model').value = p.model_id;
    if (p.target_dim) document.getElementById('cfg-embed-dim').value = p.target_dim;
    if (p.batch_size) document.getElementById('cfg-embed-batch').value = p.batch_size;
    document.getElementById('cfg-embed-mrl').checked = !!p.supports_mrl;
  });

  document.getElementById('preset-cons').addEventListener('change', e => {
    const p = presetsCache.consolidator.find(x => x.key === e.target.value);
    if (!p) return;
    if (p.api_base) document.getElementById('cfg-cons-base').value = p.api_base;
    if (p.model_id) document.getElementById('cfg-cons-model').value = p.model_id;
  });

  function collectConfigPayload(dryRun) {
    const embAct = document.getElementById('cfg-embed-secret-action').value;
    const consAct = document.getElementById('cfg-cons-secret-action').value;
    return {
      dry_run: !!dryRun,
      primary_embed: {
        provider: document.getElementById('cfg-embed-provider').value.trim(),
        api_base: document.getElementById('cfg-embed-base').value.trim(),
        model_id: document.getElementById('cfg-embed-model').value.trim(),
        target_dim: Number(document.getElementById('cfg-embed-dim').value),
        supports_mrl: document.getElementById('cfg-embed-mrl').checked,
        batch_size: Number(document.getElementById('cfg-embed-batch').value),
        timeout_s: Number(document.getElementById('cfg-embed-timeout').value),
        api_key_env: document.getElementById('cfg-embed-env').value.trim(),
        secret: {
          action: embAct,
          value: embAct === 'set' ? document.getElementById('cfg-embed-secret-val').value : null,
        },
      },
      consolidator: {
        api_base: document.getElementById('cfg-cons-base').value.trim(),
        model_id: document.getElementById('cfg-cons-model').value.trim(),
        timeout_s: Number(document.getElementById('cfg-cons-timeout').value),
        batch_limit: Number(document.getElementById('cfg-cons-batch').value),
        min_batch_limit: Number(document.getElementById('cfg-cons-min-batch').value),
        adaptive_batch_shrink: document.getElementById('cfg-cons-adaptive').checked,
        api_key_env: document.getElementById('cfg-cons-env').value.trim(),
        secret: {
          action: consAct,
          value: consAct === 'set' ? document.getElementById('cfg-cons-secret-val').value : null,
        },
      },
      offline_fallback: {
        enabled: document.getElementById('cfg-fb-enabled').checked,
        model_dir: document.getElementById('cfg-fb-dir').value.trim(),
      },
    };
  }

  function showCfgOutput(title, obj) {
    document.getElementById('cfg-output-card').style.display = 'block';
    document.getElementById('cfg-output-title').textContent = title;
    document.getElementById('cfg-output-body').textContent = JSON.stringify(obj, null, 2);
  }

  document.getElementById('btn-cfg-dryrun').addEventListener('click', async () => {
    try {
      const res = await apiPost('/api/config', collectConfigPayload(true));
      showCfgOutput('Dry-Run Preview (No files modified)', res);
      showToast('Dry-run preview generated.', 'ok');
    } catch (err) {
      showToast('Validation failed: ' + err.message, 'err');
    }
  });

  document.getElementById('btn-cfg-save').addEventListener('click', async () => {
    try {
      const res = await apiPost('/api/config', collectConfigPayload(false));
      showCfgOutput('Configuration Saved', res);
      showToast('Configuration updated atomically.', 'ok');
      loadConfig();
    } catch (err) {
      showToast('Save failed: ' + err.message, 'err');
    }
  });

  document.getElementById('btn-cfg-probe').addEventListener('click', async () => {
    try {
      const res = await apiPost('/api/config/probe', { test_embed: true, test_consolidator: true });
      showCfgOutput('Connectivity Probe Report', res);
      showToast(res.all_ok ? 'All endpoints reachable.' : 'Some probes failed (see report).', res.all_ok ? 'ok' : 'err');
    } catch (err) {
      showToast('Probe failed: ' + err.message, 'err');
    }
  });

  // Initial load
  loadHealth();
  loadReviews();
})();
</script>
</body>
</html>
"""
