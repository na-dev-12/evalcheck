"""Self-contained interactive HTML audit & diff reports for evalcheck.

Pure Python standard library, zero external CDN/network assets, strict HTML and
embedded-JSON escaping (`html.escape` + `<`/`>`/`&` unicode escapes + DOM `.textContent`
updates only) so untrusted prompt IDs, task names, or file paths can never inject HTML/JS.
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from evalcheck import __version__


def _esc(value: Any) -> str:
    """Strictly HTML-escape arbitrary text and attribute values."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def _safe_json_embed(data: Any) -> str:
    """Serialize JSON safely for embedding inside `<script type='application/json'>`."""
    raw = json.dumps(data, ensure_ascii=True, allow_nan=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _fmt_pct(val: Any, digits: int = 2) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return str(val)
    return f"{val * 100.0:.{digits}f}%"


def _fmt_pp(val: Any, digits: int = 2) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return str(val)
    return f"{val:+.{digits}f} pp"


def _fmt_p(val: Any) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return str(val)
    if val == 0.0:
        return "< 1e-300"
    if val < 1e-4:
        return f"{val:.2e}"
    return f"{val:.4f}"


def _fmt_int(val: Any) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, bool) or not isinstance(val, int):
        return str(val)
    return f"{val:,}"


def _fmt_float(val: Any, digits: int = 4) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return str(val)
    return f"{val:.{digits}f}"


def _num_attr(val: Any, default: str = "NaN") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return str(val)
    return _esc(default)


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return default


def _status_badge(status: str) -> str:
    st = str(status).lower()
    if st in ("ok", "pass", "passed", "executed", "improvement"):
        cls = "badge-pass"
    elif st in ("incomplete", "mismatch", "fail", "failed", "error", "regression"):
        cls = "badge-fail"
    elif st in ("renamed_keys", "warn", "warning", "mirage"):
        cls = "badge-warn"
    else:
        cls = "badge-neutral"
    return f'<span class="badge {cls}">{_esc(status.upper())}</span>'


HTML_PROMPT_TABLE_CAP = 5000


_CSS = """
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --surface-alt: #f1f5f9;
  --border: #e2e8f0;
  --border-strong: #cbd5e1;
  --ink: #0f172a;
  --ink-muted: #475569;
  --ink-subtle: #64748b;
  --pass: #059669;
  --pass-bg: #ecfdf5;
  --pass-border: #a7f3d0;
  --fail: #dc2626;
  --fail-bg: #fef2f2;
  --fail-border: #fecaca;
  --warn: #d97706;
  --warn-bg: #fffbeb;
  --warn-border: #fde68a;
  --info: #0284c7;
  --info-bg: #f0f9ff;
  --info-border: #bae6fd;
  --slate-bar: #64748b;
  --slate-muted-bar: #94a3b8;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  --sans: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --radius: 10px;
  --shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
}

[data-theme="dark"] {
  --bg: #0b1120;
  --surface: #111827;
  --surface-alt: #1e293b;
  --border: #1f2937;
  --border-strong: #334155;
  --ink: #f1f5f9;
  --ink-muted: #94a3b8;
  --ink-subtle: #64748b;
  --pass: #10b981;
  --pass-bg: rgba(16, 185, 129, 0.14);
  --pass-border: rgba(16, 185, 129, 0.35);
  --fail: #f87171;
  --fail-bg: rgba(248, 113, 113, 0.14);
  --fail-border: rgba(248, 113, 113, 0.35);
  --warn: #fbbf24;
  --warn-bg: rgba(251, 191, 36, 0.14);
  --warn-border: rgba(251, 191, 36, 0.35);
  --info: #38bdf8;
  --info-bg: rgba(56, 189, 248, 0.14);
  --info-border: rgba(56, 189, 248, 0.35);
  --slate-bar: #64748b;
  --slate-muted-bar: #475569;
  --shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
}

*, *::before, *::after { box-sizing: border-box; }

html, body {
  margin: 0;
  padding: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--sans);
  font-size: 14px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}

.page {
  max-width: 1280px;
  margin: 0 auto;
  padding: 20px 20px 56px;
}

.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding-bottom: 14px;
  margin-bottom: 18px;
  border-bottom: 1px solid var(--border);
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.brand-mark {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border-radius: 6px;
  background: var(--ink);
  color: var(--bg);
  font-family: var(--mono);
  font-weight: 700;
  font-size: 13px;
}

.brand-title {
  font-size: 16px;
  font-weight: 700;
  letter-spacing: -0.01em;
}

.brand-ver {
  font-family: var(--mono);
  font-size: 12px;
  color: var(--ink-muted);
  background: var(--surface-alt);
  border: 1px solid var(--border);
  padding: 2px 7px;
  border-radius: 999px;
}

.toolbar {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}

.btn {
  appearance: none;
  background: var(--surface);
  color: var(--ink);
  border: 1px solid var(--border-strong);
  border-radius: 7px;
  padding: 6px 11px;
  font-size: 12px;
  font-weight: 600;
  font-family: var(--sans);
  cursor: pointer;
  transition: background 0.12s ease, border-color 0.12s ease;
}

.btn:hover { background: var(--surface-alt); }
.btn.active { background: var(--ink); color: var(--bg); border-color: var(--ink); }

.verdict {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  padding: 18px 20px;
  border-radius: var(--radius);
  border: 1px solid var(--border);
  background: var(--surface);
  box-shadow: var(--shadow);
  margin-bottom: 18px;
}

.verdict.pass { border-left: 4px solid var(--pass); }
.verdict.fail { border-left: 4px solid var(--fail); }
.verdict.warn { border-left: 4px solid var(--warn); }

.verdict-main { min-width: 0; flex: 1 1 320px; }
.verdict-title-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 6px; }
.verdict h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }

.meta-line {
  font-family: var(--mono);
  font-size: 12px;
  color: var(--ink-muted);
  overflow-wrap: anywhere;
  word-break: normal;
}

.badge {
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: 999px;
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.03em;
  border: 1px solid transparent;
  white-space: nowrap;
}

.badge-pass { background: var(--pass-bg); color: var(--pass); border-color: var(--pass-border); }
.badge-fail { background: var(--fail-bg); color: var(--fail); border-color: var(--fail-border); }
.badge-warn { background: var(--warn-bg); color: var(--warn); border-color: var(--warn-border); }
.badge-info { background: var(--info-bg); color: var(--info); border-color: var(--info-border); }
.badge-neutral { background: var(--surface-alt); color: var(--ink-muted); border-color: var(--border); }

.alert {
  padding: 12px 15px;
  border-radius: 8px;
  margin-bottom: 18px;
  border: 1px solid var(--border);
  font-size: 13px;
}

.alert-fail { background: var(--fail-bg); border-color: var(--fail-border); color: var(--fail); }
.alert-warn { background: var(--warn-bg); border-color: var(--warn-border); color: var(--warn); }
.alert-info { background: var(--info-bg); border-color: var(--info-border); color: var(--info); }
.alert strong { font-weight: 700; }
.alert ul { margin: 6px 0 0 18px; padding: 0; }
.alert li { margin: 2px 0; font-family: var(--mono); font-size: 12px; }

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
  margin-bottom: 20px;
}

.kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 16px;
  box-shadow: var(--shadow);
  min-width: 0;
}

.kpi-label {
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--ink-muted);
  margin-bottom: 6px;
}

.kpi-value {
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
  font-size: 22px;
  font-weight: 700;
  line-height: 1.2;
  color: var(--ink);
  word-break: break-word;
}

.kpi-value.pos { color: var(--pass); }
.kpi-value.neg { color: var(--fail); }
.kpi-value.warn { color: var(--warn); }

.kpi-sub {
  margin-top: 5px;
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
  font-size: 11.5px;
  color: var(--ink-muted);
  word-break: break-word;
}

.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px 20px;
  box-shadow: var(--shadow);
  margin-bottom: 18px;
}

.card-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 14px;
}

.card h2 {
  margin: 0;
  font-size: 15px;
  font-weight: 700;
  letter-spacing: -0.01em;
}

.card-sub {
  font-size: 12px;
  color: var(--ink-muted);
}

.stacked-bar-wrap {
  margin: 10px 0 14px;
}

.stacked-bar {
  display: flex;
  width: 100%;
  height: 28px;
  border-radius: 7px;
  overflow: hidden;
  background: var(--surface-alt);
  border: 1px solid var(--border);
}

.bar-seg {
  height: 100%;
  transition: opacity 0.12s ease;
  cursor: pointer;
  min-width: 0;
}

.bar-seg:hover { opacity: 0.85; }
.seg-both-correct { background: #0284c7; }
.seg-repairs { background: #059669; }
.seg-regressions { background: #dc2626; }
.seg-both-wrong-same { background: #64748b; }
.seg-mirage { background: #d97706; }
.seg-unknown { background: #94a3b8; }

.matrix-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 10px;
  margin-top: 12px;
}

.matrix-cell {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 11px 12px;
  background: var(--surface-alt);
  cursor: pointer;
  transition: border-color 0.12s ease, transform 0.12s ease;
}

.matrix-cell:hover, .matrix-cell.selected {
  border-color: var(--ink);
}

.matrix-cell-head {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 12px;
  font-weight: 600;
  color: var(--ink);
  margin-bottom: 4px;
}

.swatch {
  width: 10px;
  height: 10px;
  border-radius: 3px;
  flex: 0 0 auto;
}

.matrix-cell-num {
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
  font-size: 18px;
  font-weight: 700;
}

.matrix-cell-pct {
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--ink-muted);
}

.matrix-detail {
  margin-top: 10px;
  padding: 9px 12px;
  border-radius: 7px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  font-family: var(--mono);
  font-size: 12px;
  color: var(--ink-muted);
}

.controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 12px;
}

.search-input {
  flex: 1 1 200px;
  max-width: 340px;
  padding: 6px 10px;
  border-radius: 7px;
  border: 1px solid var(--border-strong);
  background: var(--bg);
  color: var(--ink);
  font-family: var(--mono);
  font-size: 12.5px;
}

.search-input:focus {
  outline: 2px solid var(--info);
  outline-offset: -1px;
}

.filter-group {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.table-wrap {
  width: 100%;
  overflow-x: auto;
  border: 1px solid var(--border);
  border-radius: 8px;
}

table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}

th, td {
  padding: 9px 11px;
  text-align: left;
  border-bottom: 1px solid var(--border);
  vertical-align: middle;
}

th {
  background: var(--surface-alt);
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--ink-muted);
  white-space: nowrap;
  user-select: none;
}

th.sortable { cursor: pointer; }
th.sortable:hover { color: var(--ink); }
th .sort-ind { margin-left: 4px; opacity: 0.5; font-size: 10px; }
th.sort-asc .sort-ind, th.sort-desc .sort-ind { opacity: 1; color: var(--ink); }

tbody tr:last-child td { border-bottom: none; }
tbody tr:hover { background: var(--surface-alt); }

.num {
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
  text-align: right;
  white-space: nowrap;
}

.mono {
  font-family: var(--mono);
  font-size: 12px;
  word-break: break-word;
}

.pos-text { color: var(--pass); font-weight: 600; }
.neg-text { color: var(--fail); font-weight: 600; }
.warn-text { color: var(--warn); font-weight: 600; }

.delta-bar-cell {
  min-width: 110px;
}

.delta-track {
  position: relative;
  height: 8px;
  border-radius: 4px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  overflow: hidden;
}

.delta-fill-pos {
  position: absolute;
  left: 50%;
  top: 0;
  bottom: 0;
  background: var(--pass);
}

.delta-fill-neg {
  position: absolute;
  right: 50%;
  top: 0;
  bottom: 0;
  background: var(--fail);
}

.delta-mid {
  position: absolute;
  left: 50%;
  top: 0;
  bottom: 0;
  width: 1px;
  background: var(--border-strong);
}

.empty-state {
  padding: 16px;
  text-align: center;
  color: var(--ink-muted);
  font-size: 13px;
}

.footer {
  margin-top: 28px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 10px;
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--ink-subtle);
}

@media (max-width: 640px) {
  .page { padding: 12px 12px 40px; }
  .verdict { padding: 14px; }
  .card { padding: 14px; }
  .kpi-value { font-size: 19px; }
  th, td { padding: 7px 8px; font-size: 12px; }
  .search-input { max-width: none; }
}
"""

_JS = r"""
(function () {
  "use strict";

  var root = document.documentElement;
  var themeBtn = document.getElementById("btn-theme");
  function applyTheme(t) {
    root.setAttribute("data-theme", t);
    if (themeBtn) {
      themeBtn.textContent = t === "dark" ? "Light mode" : "Dark mode";
    }
  }
  var prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  applyTheme(prefersDark ? "dark" : "light");
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var cur = root.getAttribute("data-theme") === "dark" ? "dark" : "light";
      applyTheme(cur === "dark" ? "light" : "dark");
    });
  }

  var dataEl = document.getElementById("evalcheck-data");
  var rawJsonText = dataEl ? dataEl.textContent || "{}" : "{}";

  var copyBtn = document.getElementById("btn-copy-json");
  if (copyBtn) {
    function markCopied() {
      copyBtn.textContent = "Copied JSON";
      setTimeout(function () { copyBtn.textContent = "Copy JSON"; }, 1600);
    }
    function fallbackCopy(text) {
      var ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "-9999px";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      ta.focus();
      ta.select();
      var ok = false;
      try {
        ok = document.execCommand("copy");
      } catch (_err) {
        ok = false;
      }
      document.body.removeChild(ta);
      if (ok) { markCopied(); }
    }
    copyBtn.addEventListener("click", function () {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(rawJsonText).then(markCopied, function () {
          fallbackCopy(rawJsonText);
        });
      } else {
        fallbackCopy(rawJsonText);
      }
    });
  }

  var dlBtn = document.getElementById("btn-download-json");
  if (dlBtn) {
    dlBtn.addEventListener("click", function () {
      var blob = new Blob([rawJsonText], { type: "application/json;charset=utf-8" });
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = "evalcheck-report.json";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    });
  }

  // Interactive Transition Matrix detail readout
  var detailBox = document.getElementById("transition-detail");
  var matrixCells = document.querySelectorAll("[data-trans-key]");
  if (detailBox && matrixCells.length) {
    function selectCell(key) {
      matrixCells.forEach(function (el) {
        if (el.getAttribute("data-trans-key") === key) {
          el.classList.add("selected");
          var desc = el.getAttribute("data-trans-desc") || "";
          if (desc) { detailBox.textContent = desc; }
        } else {
          el.classList.remove("selected");
        }
      });
    }
    matrixCells.forEach(function (el) {
      el.addEventListener("click", function () {
        selectCell(el.getAttribute("data-trans-key"));
      });
      el.addEventListener("mouseenter", function () {
        var desc = el.getAttribute("data-trans-desc") || "";
        if (desc) { detailBox.textContent = desc; }
      });
    });
  }

  // Interactive search, filter, and sorting for every [data-interactive-table]
  var containers = document.querySelectorAll("[data-table-container]");
  containers.forEach(function (box) {
    var table = box.querySelector("table");
    if (!table || !table.tBodies.length) { return; }
    var tbody = table.tBodies[0];
    var allRows = Array.prototype.slice.call(tbody.rows);
    var searchInput = box.querySelector("[data-table-search]");
    var filterBtns = box.querySelectorAll("[data-table-filter]");
    var countBadge = box.querySelector("[data-table-count]");
    var activeFilter = "all";

    function applyFilter() {
      var q = searchInput ? searchInput.value.trim().toLowerCase() : "";
      var visible = 0;
      allRows.forEach(function (tr) {
        var fVal = (tr.getAttribute("data-filter") || "").toLowerCase();
        var text = (tr.getAttribute("data-search") || tr.textContent || "").toLowerCase();
        var okFilter = activeFilter === "all" || fVal === activeFilter;
        var okSearch = !q || text.indexOf(q) !== -1;
        var show = okFilter && okSearch;
        tr.style.display = show ? "" : "none";
        if (show) { visible += 1; }
      });
      if (countBadge) {
        countBadge.textContent = visible + " / " + allRows.length + " rows";
      }
    }

    if (searchInput) {
      searchInput.addEventListener("input", applyFilter);
    }
    filterBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        activeFilter = (btn.getAttribute("data-table-filter") || "all").toLowerCase();
        filterBtns.forEach(function (b) { b.classList.remove("active"); });
        btn.classList.add("active");
        applyFilter();
      });
    });

    var headers = table.querySelectorAll("thead th.sortable");
    var activeHeader = null;
    var activeDir = 0;
    headers.forEach(function (th) {
      th.addEventListener("click", function () {
        var realIdx = th.cellIndex;
        var isNum = th.getAttribute("data-sort-type") === "num";
        var dir = activeHeader === th ? (activeDir === 1 ? -1 : 1) : 1;
        activeHeader = th;
        activeDir = dir;
        headers.forEach(function (h) {
          h.classList.remove("sort-asc", "sort-desc");
          var ind = h.querySelector(".sort-ind");
          if (ind) { ind.textContent = "↕"; }
        });
        th.classList.add(dir === 1 ? "sort-asc" : "sort-desc");
        var myInd = th.querySelector(".sort-ind");
        if (myInd) { myInd.textContent = dir === 1 ? "▲" : "▼"; }

        allRows.sort(function (a, b) {
          var ca = a.cells[realIdx];
          var cb = b.cells[realIdx];
          if (isNum) {
            var va = parseFloat(ca ? (ca.getAttribute("data-val") || ca.textContent) : "NaN");
            var vb = parseFloat(cb ? (cb.getAttribute("data-val") || cb.textContent) : "NaN");
            var na = Number.isNaN(va);
            var nb = Number.isNaN(vb);
            if (na && nb) { return 0; }
            if (na) { return 1; }
            if (nb) { return -1; }
            return (va - vb) * dir;
          }
          var sa = (ca ? (ca.getAttribute("data-val") || ca.textContent) : "").toLowerCase();
          var sb = (cb ? (cb.getAttribute("data-val") || cb.textContent) : "").toLowerCase();
          if (sa < sb) { return -1 * dir; }
          if (sa > sb) { return 1 * dir; }
          return 0;
        });
        allRows.forEach(function (tr) { tbody.appendChild(tr); });
      });
    });

    applyFilter();
  });
})();
"""


def _wrap_html_page(
    *,
    title: str,
    command: str,
    body_html: str,
    payload: dict[str, Any],
) -> str:
    safe_json = _safe_json_embed(payload)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en" data-theme="light">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_esc(title)}</title>\n"
        f"<style>{_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '<div class="page">\n'
        '  <header class="topbar">\n'
        '    <div class="brand">\n'
        '      <span class="brand-mark" aria-hidden="true">ec</span>\n'
        f'      <span class="brand-title">evalcheck {_esc(command)}</span>\n'
        f'      <span class="brand-ver">v{_esc(__version__)}</span>\n'
        "    </div>\n"
        '    <div class="toolbar">\n'
        '      <button type="button" class="btn" id="btn-copy-json">Copy JSON</button>\n'
        '      <button type="button" class="btn" id="btn-download-json">Download JSON</button>\n'
        '      <button type="button" class="btn" id="btn-theme">Dark mode</button>\n'
        "    </div>\n"
        "  </header>\n"
        f"{body_html}\n"
        '  <footer class="footer">\n'
        f'    <span>Generated by evalcheck v{_esc(__version__)} &middot; zero external dependencies &middot; self-contained HTML</span>\n'
        f'    <span>Command: {_esc(command)}</span>\n'
        "  </footer>\n"
        "</div>\n"
        f'<script id="evalcheck-data" type="application/json">{safe_json}</script>\n'
        f"<script>{_JS}</script>\n"
        "</body>\n"
        "</html>\n"
    )


def _kpi_card(label: str, value: str, sub: str = "", value_cls: str = "") -> str:
    vc = f" {value_cls}" if value_cls else ""
    sub_html = f'<div class="kpi-sub">{_esc(sub)}</div>' if sub else ""
    return (
        '<div class="kpi">'
        f'<div class="kpi-label">{_esc(label)}</div>'
        f'<div class="kpi-value{vc}">{_esc(value)}</div>'
        f"{sub_html}"
        "</div>"
    )


def _gate_failures_box(failures: list[str], title: str = "Gate Failures") -> str:
    if not failures:
        return ""
    items = "".join(f"<li>{_esc(f)}</li>" for f in failures)
    return f'<div class="alert alert-fail"><strong>{_esc(title)} ({len(failures)})</strong><ul>{items}</ul></div>'


def _delta_bar_html(delta_pp: float) -> str:
    mag = min(50.0, abs(delta_pp) * 0.5)
    fill = (
        f'<span class="delta-fill-pos" style="width:{mag:.2f}%"></span>'
        if delta_pp >= 0.0
        else f'<span class="delta-fill-neg" style="width:{mag:.2f}%"></span>'
    )
    return f'<div class="delta-track"><span class="delta-mid"></span>{fill}</div>'


def render_compare_html(report: dict[str, Any]) -> str:
    """Render an interactive HTML diff report for `evalcheck compare`."""
    passed = bool(report.get("passed"))
    cov = report.get("coverage") or {}
    acc = report.get("accuracy") or {}
    sig = report.get("significance") or {}
    tr = report.get("transitions")
    trunc = report.get("truncation") or {}
    ext = report.get("extraction") or {}
    pd = report.get("prompt_deltas") or {}
    tokens = report.get("tokens")
    group_rows = report.get("group_breakdown") or []
    gate_failures = list(report.get("gate_failures") or [])

    verdict_cls = "pass" if passed else "fail"
    verdict_word = "PASSED" if passed else "GATE FAILED"
    pairing_mode = str(report.get("pairing_mode", "unknown"))
    run_a = str(report.get("run_a", "run_a"))
    run_b = str(report.get("run_b", "run_b"))

    k_a = cov.get("k_a") if isinstance(cov.get("k_a"), dict) else {}
    k_b = cov.get("k_b") if isinstance(cov.get("k_b"), dict) else {}

    parts: list[str] = []
    parts.append(
        f'<section class="verdict {verdict_cls}">'
        '<div class="verdict-main">'
        '<div class="verdict-title-row">'
        f"{_status_badge(verdict_word)}"
        f'<span class="badge badge-info">{_esc(pairing_mode)}</span>'
        + (
            '<span class="badge badge-pass">COVERAGE OK</span>'
            if cov.get("coverage_ok")
            else '<span class="badge badge-fail">COVERAGE MISMATCH</span>'
        )
        + "<h1>Paired Run Comparison</h1>"
        "</div>"
        f'<div class="meta-line">Baseline A: {_esc(run_a)}</div>'
        f'<div class="meta-line">Candidate B: {_esc(run_b)}</div>'
        f'<div class="meta-line">Matched: {_esc(_fmt_int(cov.get("matched_pairs")))} pairs across {_esc(_fmt_int(cov.get("matched_prompts")))} prompts '
        f'(k_A=[{_esc(k_a.get("min"))}..{_esc(k_a.get("max"))}], '
        f'k_B=[{_esc(k_b.get("min"))}..{_esc(k_b.get("max"))}])</div>'
        "</div>"
        "</section>"
    )

    parts.append(_gate_failures_box(gate_failures))
    compare_warnings = [str(w) for w in (report.get("warnings") or [])]
    if compare_warnings:
        warn_items = "".join(f"<li>{_esc(w)}</li>" for w in compare_warnings)
        parts.append(
            f'<div class="alert alert-warn"><strong>Warnings ({len(compare_warnings)})</strong><ul>{warn_items}</ul></div>'
        )

    # Consistency Mirage callout when headline accuracy barely moves yet error churn is non-trivial
    delta_pp = acc.get("delta_pp")
    if tr is not None and isinstance(delta_pp, (int, float)) and not isinstance(delta_pp, bool):
        churn_rate = _safe_float(tr.get("churn_rate"), 0.0)
        mirage_rate = _safe_float(tr.get("consistency_mirage_rate"), 0.0)
        if abs(delta_pp) <= 1.0 and churn_rate >= 0.10:
            parts.append(
                '<div class="alert alert-warn">'
                f"<strong>Consistency Mirage Alert:</strong> Headline accuracy changed by only "
                f"<strong>{_esc(_fmt_pp(delta_pp))}</strong>, yet <strong>{_esc(_fmt_pct(churn_rate))}</strong> of matched evaluations "
                f"changed outcome or wrong answer ({_esc(_fmt_int(tr.get('repairs')))} repairs, "
                f"{_esc(_fmt_int(tr.get('regressions')))} regressions, {_esc(_fmt_int(tr.get('wrong_a_to_wrong_b')))} wrong_A &rarr; wrong_B / "
                f"{_esc(_fmt_pct(mirage_rate))} error-mode shift)."
                "</div>"
            )

    # KPI Cards
    delta_num = float(delta_pp) if (isinstance(delta_pp, (int, float)) and not isinstance(delta_pp, bool)) else None
    delta_cls = "pos" if (delta_num is not None and delta_num > 0) else ("neg" if (delta_num is not None and delta_num < 0) else "")
    macro_delta_raw = acc.get("macro_prompt_delta")
    acc_delta_raw = acc.get("delta")
    macro_delta_pp = (
        float(macro_delta_raw) * 100.0
        if (isinstance(macro_delta_raw, (int, float)) and not isinstance(macro_delta_raw, bool))
        else None
    )
    has_distinct_macro = (
        isinstance(macro_delta_raw, (int, float))
        and not isinstance(macro_delta_raw, bool)
        and isinstance(acc_delta_raw, (int, float))
        and not isinstance(acc_delta_raw, bool)
        and abs(float(macro_delta_raw) - float(acc_delta_raw)) > 1e-12
    )
    is_macro_primary = sig.get("estimand") == "macro_prompt_rate" and has_distinct_macro

    ci_lo = sig.get("ci_95_low")
    ci_hi = sig.get("ci_95_high")
    ci_str = (
        f"95% CI [{float(ci_lo)*100:+.2f}, {float(ci_hi)*100:+.2f}] pp"
        if (
            isinstance(ci_lo, (int, float))
            and not isinstance(ci_lo, bool)
            and isinstance(ci_hi, (int, float))
            and not isinstance(ci_hi, bool)
        )
        else "95% CI n/a"
    )
    sig_se = sig.get("se")
    se_str = (
        f"SE {float(sig_se)*100:.2f} pp"
        if (isinstance(sig_se, (int, float)) and not isinstance(sig_se, bool))
        else "SE n/a"
    )
    counts_suffix = (
        f" ({_fmt_int(acc['correct_a'])} -> {_fmt_int(acc['correct_b'])})"
        if ("correct_a" in acc and "correct_b" in acc)
        else ""
    )
    kpis: list[str] = []
    if is_macro_primary:
        macro_cls = (
            "pos"
            if (macro_delta_pp is not None and macro_delta_pp > 0)
            else ("neg" if (macro_delta_pp is not None and macro_delta_pp < 0) else "")
        )
        kpis.append(
            _kpi_card(
                "Macro Prompt Delta (Primary)",
                _fmt_pp(macro_delta_pp),
                f"A {_fmt_pct(acc.get('macro_prompt_run_a'))} -> B {_fmt_pct(acc.get('macro_prompt_run_b'))} | "
                f"Micro {_fmt_pp(delta_pp)} (A {_fmt_pct(acc.get('run_a'))} -> B {_fmt_pct(acc.get('run_b'))}{counts_suffix})",
                macro_cls,
            )
        )
        kpis.append(
            _kpi_card(
                "Accuracy Delta (Micro)",
                _fmt_pp(delta_pp),
                f"A {_fmt_pct(acc.get('run_a'))} -> B {_fmt_pct(acc.get('run_b'))}{counts_suffix}",
                delta_cls,
            )
        )
        sig_sub = f"Macro {_fmt_pp(macro_delta_pp)} (Micro {_fmt_pp(delta_pp)}) | {se_str} | {ci_str}"
    else:
        macro_note = (
            f" | Macro {_fmt_pp(macro_delta_pp)}"
            if (has_distinct_macro and macro_delta_pp is not None)
            else ""
        )
        kpis.append(
            _kpi_card(
                "Accuracy Delta",
                _fmt_pp(delta_pp),
                f"A {_fmt_pct(acc.get('run_a'))} -> B {_fmt_pct(acc.get('run_b'))}{counts_suffix}{macro_note}",
                delta_cls,
            )
        )
        sig_sub = f"{se_str} | {ci_str}"

    kpis.append(
        _kpi_card(
            f"Primary p-value ({sig.get('method', 'none')})",
            _fmt_p(sig.get("p_value")),
            sig_sub,
            "neg" if (sig.get("significant") and sig.get("direction") == "regression") else ("pos" if (sig.get("significant") and sig.get("direction") == "improvement") else ""),
        )
    )
    if tr is not None:
        churn_r = tr.get("churn_rate")
        churn_num = float(churn_r) if (isinstance(churn_r, (int, float)) and not isinstance(churn_r, bool)) else None
        net_rep = tr.get("net_repairs", 0)
        net_str = f"{net_rep:+d}" if (isinstance(net_rep, int) and not isinstance(net_rep, bool)) else str(net_rep)
        kpis.append(
            _kpi_card(
                "Error Churn Rate",
                _fmt_pct(churn_r),
                f"Mirage (wrong A->B): {_fmt_pct(tr.get('consistency_mirage_rate'))} | Net: {net_str}",
                "warn" if (churn_num is not None and churn_num >= 0.15) else "",
            )
        )
    tr_d = trunc.get("delta_pp")
    tr_d_num = float(tr_d) if (isinstance(tr_d, (int, float)) and not isinstance(tr_d, bool)) else None
    kpis.append(
        _kpi_card(
            "Truncation Shift",
            _fmt_pp(tr_d),
            f"A {_fmt_pct((trunc.get('run_a') or {}).get('rate'))} -> B {_fmt_pct((trunc.get('run_b') or {}).get('rate'))}",
            "neg" if (tr_d_num is not None and tr_d_num > 0.0) else ("pos" if (tr_d_num is not None and tr_d_num < 0.0) else ""),
        )
    )
    ex_d = ext.get("delta_pp")
    ex_d_num = float(ex_d) if (isinstance(ex_d, (int, float)) and not isinstance(ex_d, bool)) else None
    kpis.append(
        _kpi_card(
            "Parse-Fail Shift",
            _fmt_pp(ex_d),
            f"A {_fmt_pct((ext.get('run_a') or {}).get('rate'))} -> B {_fmt_pct((ext.get('run_b') or {}).get('rate'))}",
            "neg" if (ex_d_num is not None and ex_d_num > 0.0) else ("pos" if (ex_d_num is not None and ex_d_num < 0.0) else ""),
        )
    )
    if tokens is not None:
        td = tokens.get("delta_mean")
        td_str = f"{float(td):+.1f}" if (isinstance(td, (int, float)) and not isinstance(td, bool)) else ("n/a" if td is None else str(td))
        kpis.append(
            _kpi_card(
                f"Tokens ({tokens.get('field', 'tokens')})",
                td_str,
                f"Mean A {_fmt_float(tokens.get('mean_a'), 1)} -> B {_fmt_float(tokens.get('mean_b'), 1)}",
            )
        )
    parts.append('<section class="kpi-grid">' + "".join(kpis) + "</section>")

    # 6-Way Error Transition Matrix / Consistency Mirage Visualizer
    if tr is not None and _safe_int(tr.get("n_matched"), 0) > 0:
        n_m = _safe_int(tr.get("n_matched"), 0)
        buckets = [
            (
                "both_correct",
                "Both Correct",
                _safe_int(tr.get("both_correct"), 0),
                "seg-both-correct",
                "Passed in both baseline A and candidate B.",
            ),
            (
                "repairs",
                "Repairs (0 -> 1)",
                _safe_int(tr.get("repairs"), 0),
                "seg-repairs",
                "Failed in baseline A and fixed in candidate B.",
            ),
            (
                "regressions",
                "Regressions (1 -> 0)",
                _safe_int(tr.get("regressions"), 0),
                "seg-regressions",
                "Passed in baseline A and broke in candidate B.",
            ),
            (
                "both_wrong_same",
                "Both Wrong (Same)",
                _safe_int(tr.get("both_wrong_same"), 0),
                "seg-both-wrong-same",
                "Wrong in both runs with the exact same extracted prediction.",
            ),
            (
                "wrong_a_to_wrong_b",
                "Wrong A -> Wrong B",
                _safe_int(tr.get("wrong_a_to_wrong_b"), 0),
                "seg-mirage",
                "Consistency Mirage: wrong in both runs, but candidate B switched to a DIFFERENT wrong answer.",
            ),
            (
                "both_wrong_unknown",
                "Both Wrong (Unparsed)",
                _safe_int(tr.get("both_wrong_unknown"), 0),
                "seg-unknown",
                "Wrong in both runs without comparable extracted answers on one or both sides.",
            ),
        ]
        bar_segs = []
        cells = []
        for key, label, cnt, seg_cls, desc in buckets:
            pct = (cnt / n_m) * 100.0 if n_m else 0.0
            detail_msg = f"{label}: {cnt:,} / {n_m:,} ({pct:.2f}%) — {desc}"
            if cnt > 0:
                bar_segs.append(
                    f'<div class="bar-seg {seg_cls}" style="width:{pct:.4f}%" '
                    f'data-trans-key="{_esc(key)}" data-trans-desc="{_esc(detail_msg)}" '
                    f'title="{_esc(detail_msg)}"></div>'
                )
            cells.append(
                f'<div class="matrix-cell" data-trans-key="{_esc(key)}" data-trans-desc="{_esc(detail_msg)}">'
                f'<div class="matrix-cell-head"><span class="swatch {seg_cls}"></span><span>{_esc(label)}</span></div>'
                f'<div class="matrix-cell-num">{cnt:,}</div>'
                f'<div class="matrix-cell-pct">{pct:.2f}% of matched</div>'
                "</div>"
            )
        mc_note = ""
        if "mcnemar" in sig and isinstance(sig["mcnemar"], dict):
            mc = sig["mcnemar"]
            mc_se = mc.get("paired_wald_se")
            mc_se_str = (
                f"{float(mc_se)*100:.2f} pp"
                if (isinstance(mc_se, (int, float)) and not isinstance(mc_se, bool))
                else "n/a"
            )
            mc_note = (
                f"Exact McNemar: b={_fmt_int(mc.get('repairs_b'))} repairs, c={_fmt_int(mc.get('regressions_c'))} regressions, "
                f"p={_fmt_p(mc.get('p_value'))}, paired Wald SE={mc_se_str}"
            )
        parts.append(
            '<section class="card">'
            '<div class="card-head">'
            "<h2>6-Way Error Transition Matrix &amp; Consistency Mirage</h2>"
            f'<span class="card-sub">{_esc(mc_note)}</span>'
            "</div>"
            '<div class="stacked-bar-wrap">'
            f'<div class="stacked-bar" role="img" aria-label="Error transition distribution">{"".join(bar_segs)}</div>'
            "</div>"
            f'<div class="matrix-grid">{"".join(cells)}</div>'
            f'<div class="matrix-detail" id="transition-detail">Hover or click any transition bucket to inspect its definition. '
            f'Total churn = {_esc(_fmt_int(tr.get("churn_count", 0)))}/{n_m:,} ({_esc(_fmt_pct(tr.get("churn_rate")))}).</div>'
            "</section>"
        )

    # Group-Level Breakdown Table (when --group-field was provided)
    if group_rows:
        cl = sig.get("clustered") or {}
        cl_sub = ""
        if cl:
            de_s = f"{cl['design_effect']:.2f}x" if isinstance(cl.get("design_effect"), (int, float)) else "n/a"
            se_s = f"{cl['cluster_se']*100:.2f} pp" if isinstance(cl.get("cluster_se"), (int, float)) else "n/a"
            cl_sub = f"Liang-Zeger cluster SE ({cl.get('group_field')}): {se_s}, groups={cl.get('n_groups')}, design effect={de_s}, p={_fmt_p(cl.get('p_value'))}"
        has_bin_cols = any("repairs" in g for g in group_rows)
        has_rollouts_ab = any("rollouts_a" in g and "rollouts_b" in g for g in group_rows)
        g_trs = []
        for g in group_rows:
            gd = _safe_float(g.get("delta_pp"), 0.0)
            g_filter = "regressed" if gd < 0 else ("improved" if gd > 0 else "unchanged")
            d_cls = "pos-text" if gd > 0 else ("neg-text" if gd < 0 else "")
            if has_rollouts_ab:
                ra_g = _safe_int(g.get("rollouts_a"), _safe_int(g.get("items"), 0))
                rb_g = _safe_int(g.get("rollouts_b"), _safe_int(g.get("items"), 0))
                items_sort_val = ra_g + rb_g
                items_disp = f"{ra_g:,} / {rb_g:,}"
            else:
                items_sort_val = _safe_int(g.get("items"), 0)
                items_disp = _esc(_fmt_int(g.get("items", 0)))
            extra_tds = ""
            if has_bin_cols:
                extra_tds = (
                    f'<td class="num" data-val="{_num_attr(g.get("repairs", 0))}">{_esc(_fmt_int(g.get("repairs", 0)))}</td>'
                    f'<td class="num" data-val="{_num_attr(g.get("regressions", 0))}">{_esc(_fmt_int(g.get("regressions", 0)))}</td>'
                    f'<td class="num" data-val="{_num_attr(g.get("wrong_a_to_wrong_b", 0))}">{_esc(_fmt_int(g.get("wrong_a_to_wrong_b", 0)))}</td>'
                    f'<td class="num" data-val="{_safe_float(g.get("churn_rate"), 0.0):.6f}">{_esc(_fmt_pct(g.get("churn_rate")))}</td>'
                )
            g_trs.append(
                f'<tr data-filter="{g_filter}" data-search="{_esc(g.get("group"))}">'
                f'<td class="mono">{_esc(g.get("group"))}</td>'
                f'<td class="num" data-val="{_num_attr(g.get("prompts", 0))}">{_esc(_fmt_int(g.get("prompts", 0)))}</td>'
                f'<td class="num" data-val="{items_sort_val}">{items_disp}</td>'
                f'<td class="num" data-val="{_safe_float(g.get("run_a_rate"), 0.0):.6f}">{_esc(_fmt_pct(g.get("run_a_rate")))}</td>'
                f'<td class="num" data-val="{_safe_float(g.get("run_b_rate"), 0.0):.6f}">{_esc(_fmt_pct(g.get("run_b_rate")))}</td>'
                f'<td class="num {d_cls}" data-val="{gd:.6f}">{_esc(_fmt_pp(gd))}</td>'
                f'<td class="delta-bar-cell">{_delta_bar_html(gd)}</td>'
                f"{extra_tds}"
                "</tr>"
            )
        items_col_label = "Rollouts (A / B)" if has_rollouts_ab else "Items"
        bin_ths = (
            '<th class="sortable num" data-sort-type="num">Repairs<span class="sort-ind">↕</span></th>'
            '<th class="sortable num" data-sort-type="num">Regressions<span class="sort-ind">↕</span></th>'
            '<th class="sortable num" data-sort-type="num">Wrong A&rarr;B<span class="sort-ind">↕</span></th>'
            '<th class="sortable num" data-sort-type="num">Churn<span class="sort-ind">↕</span></th>'
            if has_bin_cols
            else ""
        )
        parts.append(
            '<section class="card" data-table-container>'
            '<div class="card-head">'
            "<h2>Group-Level Breakdown</h2>"
            f'<span class="card-sub">{_esc(cl_sub)}</span>'
            "</div>"
            '<div class="controls">'
            '<input type="search" class="search-input" data-table-search placeholder="Filter groups...">'
            '<div class="filter-group">'
            '<button type="button" class="btn active" data-table-filter="all">All</button>'
            '<button type="button" class="btn" data-table-filter="regressed">Regressed</button>'
            '<button type="button" class="btn" data-table-filter="improved">Improved</button>'
            '<button type="button" class="btn" data-table-filter="unchanged">Unchanged</button>'
            "</div>"
            '<span class="badge badge-neutral" data-table-count></span>'
            "</div>"
            '<div class="table-wrap"><table><thead><tr>'
            '<th class="sortable">Group<span class="sort-ind">↕</span></th>'
            '<th class="sortable num" data-sort-type="num">Prompts<span class="sort-ind">↕</span></th>'
            f'<th class="sortable num" data-sort-type="num">{items_col_label}<span class="sort-ind">↕</span></th>'
            '<th class="sortable num" data-sort-type="num">Run A<span class="sort-ind">↕</span></th>'
            '<th class="sortable num" data-sort-type="num">Run B<span class="sort-ind">↕</span></th>'
            '<th class="sortable num" data-sort-type="num">Delta<span class="sort-ind">↕</span></th>'
            "<th>Visual</th>"
            f"{bin_ths}"
            "</tr></thead>"
            f'<tbody>{"".join(g_trs)}</tbody></table></div>'
            "</section>"
        )

    # Searchable, Sortable Per-Prompt Table (all matched prompts when --html-all-prompts was enabled, else top-N)
    all_prompts_raw = pd.get("all_prompts")
    use_all_prompts = isinstance(all_prompts_raw, list)
    if use_all_prompts:
        capped_prompts = [p for p in all_prompts_raw[:HTML_PROMPT_TABLE_CAP] if isinstance(p, dict)]
        combined_prompts: list[tuple[dict[str, Any], str]] = []
        for p in capped_prompts:
            d_val = _safe_float(p.get("delta"), 0.0)
            if d_val < 0.0:
                kind = "regression"
            elif d_val > 0.0:
                kind = "improvement"
            else:
                kind = "unchanged"
            combined_prompts.append((p, kind))
    else:
        top_reg = [p for p in (pd.get("top_regressions") or []) if isinstance(p, dict)]
        top_imp = [p for p in (pd.get("top_improvements") or []) if isinstance(p, dict)]
        combined_prompts = [(p, "regression") for p in top_reg] + [(p, "improvement") for p in top_imp]
    has_group_col = any("group" in p for p, _ in combined_prompts)
    has_pair_cols = any("repairs" in p for p, _ in combined_prompts)

    p_trs = []
    for p, kind in combined_prompts:
        dpp = _safe_float(p.get("delta_pp"), 0.0)
        d_cls = "pos-text" if dpp > 0 else ("neg-text" if dpp < 0 else "")
        if "rollouts" in p:
            roll_num = _safe_int(p.get("rollouts"), 1)
            roll_disp = _esc(_fmt_int(p.get("rollouts", 1)))
        else:
            ra_p = p.get("rollouts_a", 1)
            rb_p = p.get("rollouts_b", ra_p)
            roll_num = _safe_int(ra_p, 1)
            roll_disp = (
                f"{_esc(_fmt_int(ra_p))}/{_esc(_fmt_int(rb_p))}"
                if ra_p != rb_p
                else _esc(_fmt_int(ra_p))
            )
        grp_td = f'<td class="mono">{_esc(p.get("group", ""))}</td>' if has_group_col else ""
        pair_tds = ""
        if has_pair_cols:
            pair_tds = (
                f'<td class="num" data-val="{_num_attr(p.get("repairs", 0))}">{_esc(_fmt_int(p.get("repairs", 0)))}</td>'
                f'<td class="num" data-val="{_num_attr(p.get("regressions", 0))}">{_esc(_fmt_int(p.get("regressions", 0)))}</td>'
                f'<td class="num" data-val="{_num_attr(p.get("wrong_a_to_wrong_b", 0))}">{_esc(_fmt_int(p.get("wrong_a_to_wrong_b", 0)))}</td>'
            )
        trunc_d = _safe_int(p.get("b_truncated"), 0) - _safe_int(p.get("a_truncated"), 0)
        pf_d = _safe_int(p.get("b_parse_failed"), 0) - _safe_int(p.get("a_parse_failed"), 0)
        dir_label = "REGRESSION" if kind == "regression" else ("IMPROVEMENT" if kind == "improvement" else "UNCHANGED")
        search_tok = f"{p.get('prompt_id', '')} {p.get('group', '')} {kind}"
        p_trs.append(
            f'<tr data-filter="{kind}" data-search="{_esc(search_tok)}">'
            f'<td class="mono">{_esc(p.get("prompt_id"))}</td>'
            f"{grp_td}"
            f"<td>{_status_badge(dir_label)}</td>"
            f'<td class="num" data-val="{roll_num}">{roll_disp}</td>'
            f'<td class="num" data-val="{_safe_float(p.get("run_a_rate"), 0.0):.6f}">{_esc(_fmt_pct(p.get("run_a_rate"), 1))}</td>'
            f'<td class="num" data-val="{_safe_float(p.get("run_b_rate"), 0.0):.6f}">{_esc(_fmt_pct(p.get("run_b_rate"), 1))}</td>'
            f'<td class="num {d_cls}" data-val="{dpp:.6f}">{_esc(_fmt_pp(dpp, 1))}</td>'
            f'<td class="delta-bar-cell">{_delta_bar_html(dpp)}</td>'
            f"{pair_tds}"
            f'<td class="num" data-val="{trunc_d}">{trunc_d:+d}</td>'
            f'<td class="num" data-val="{pf_d}">{pf_d:+d}</td>'
            "</tr>"
        )

    grp_th = '<th class="sortable">Group<span class="sort-ind">↕</span></th>' if has_group_col else ""
    pair_ths = (
        '<th class="sortable num" data-sort-type="num">Repairs<span class="sort-ind">↕</span></th>'
        '<th class="sortable num" data-sort-type="num">Regressions<span class="sort-ind">↕</span></th>'
        '<th class="sortable num" data-sort-type="num">Wrong A&rarr;B<span class="sort-ind">↕</span></th>'
        if has_pair_cols
        else ""
    )
    empty_prompt_msg = (
        "No scored matched prompts recorded."
        if use_all_prompts
        else "No per-prompt accuracy regressions or improvements recorded."
    )
    prompt_body = (
        '<div class="table-wrap"><table><thead><tr>'
        '<th class="sortable">Prompt ID<span class="sort-ind">↕</span></th>'
        f"{grp_th}"
        '<th class="sortable">Direction<span class="sort-ind">↕</span></th>'
        '<th class="sortable num" data-sort-type="num">k<span class="sort-ind">↕</span></th>'
        '<th class="sortable num" data-sort-type="num">Run A<span class="sort-ind">↕</span></th>'
        '<th class="sortable num" data-sort-type="num">Run B<span class="sort-ind">↕</span></th>'
        '<th class="sortable num" data-sort-type="num">Delta<span class="sort-ind">↕</span></th>'
        "<th>Visual</th>"
        f"{pair_ths}"
        '<th class="sortable num" data-sort-type="num">Trunc &Delta;<span class="sort-ind">↕</span></th>'
        '<th class="sortable num" data-sort-type="num">ParseFail &Delta;<span class="sort-ind">↕</span></th>'
        "</tr></thead>"
        f'<tbody>{"".join(p_trs)}</tbody></table></div>'
        if p_trs
        else f'<div class="empty-state">{empty_prompt_msg}</div>'
    )
    if use_all_prompts:
        total_all = _safe_int(pd.get("all_prompts_total"), len(all_prompts_raw))
        was_capped = bool(pd.get("all_prompts_truncated")) or len(all_prompts_raw) > HTML_PROMPT_TABLE_CAP
        cap_shown = len(combined_prompts)
        prompt_title = "All Matched Prompts"
        trunc_note = (
            f" &middot; Showing first {cap_shown:,} of {total_all:,} prompts (capped for browser performance)"
            if was_capped
            else f" &middot; Showing all {cap_shown:,} matched prompts"
        )
        unchanged_btn = '<button type="button" class="btn" data-table-filter="unchanged">Unchanged</button>'
    else:
        n_reg_total = _safe_int(pd.get("regressed"), 0)
        n_imp_total = _safe_int(pd.get("improved"), 0)
        top_n_disp = _esc(pd.get("top_n", 5))
        prompts_truncated = (len(top_reg) < n_reg_total) or (len(top_imp) < n_imp_total)
        prompt_title = "Per-Prompt Regressions &amp; Improvements"
        trunc_note = (
            f" &middot; Showing top {top_n_disp} regressions/improvements; pass --top-n for more"
            if prompts_truncated
            else f" (showing up to top-{top_n_disp} each)"
        )
        unchanged_btn = ""
    parts.append(
        '<section class="card" data-table-container>'
        '<div class="card-head">'
        f"<h2>{prompt_title}</h2>"
        f'<span class="card-sub">Regressed: {_esc(_fmt_int(pd.get("regressed")))} &middot; Improved: {_esc(_fmt_int(pd.get("improved")))} '
        f'&middot; Unchanged: {_esc(_fmt_int(pd.get("unchanged")))}{trunc_note}</span>'
        "</div>"
        '<div class="controls">'
        '<input type="search" class="search-input" data-table-search placeholder="Search prompt ID or group...">'
        '<div class="filter-group">'
        '<button type="button" class="btn active" data-table-filter="all">All</button>'
        '<button type="button" class="btn" data-table-filter="regression">Regressions</button>'
        '<button type="button" class="btn" data-table-filter="improvement">Improvements</button>'
        f"{unchanged_btn}"
        "</div>"
        '<span class="badge badge-neutral" data-table-count></span>'
        "</div>"
        f"{prompt_body}"
        "</section>"
    )

    return _wrap_html_page(
        title=f"evalcheck compare — {verdict_word}",
        command="compare",
        body_html="\n".join(parts),
        payload=report,
    )


def _render_omissions_sections(report: dict[str, Any], *, include_verdict: bool = True) -> str:
    passed = bool(report.get("passed"))
    summary = report.get("summary") or {}
    reps = list(report.get("reports") or [])
    fmt = str(report.get("format", "unknown"))
    target = str(report.get("target", ""))

    parts: list[str] = []
    if include_verdict:
        verdict_cls = "pass" if passed else "fail"
        verdict_word = "PASSED" if passed else "GATE FAILED"
        parts.append(
            f'<section class="verdict {verdict_cls}">'
            '<div class="verdict-main">'
            '<div class="verdict-title-row">'
            f"{_status_badge(verdict_word)}"
            f'<span class="badge badge-info">{_esc(fmt)}</span>'
            "<h1>Artifact Omissions &amp; Integrity Audit</h1>"
            "</div>"
            f'<div class="meta-line">Target: {_esc(target)}</div>'
            "</div>"
            "</section>"
        )

    tot_declared_tasks = sum(_safe_int(r.get("declared_tasks"), 0) for r in reps)
    tot_scored_tasks = sum(_safe_int(r.get("scored_tasks", r.get("result_tasks", 0)), 0) for r in reps)
    tot_missing_tasks = sum(
        _safe_int(r.get("missing_tasks_count"), len(r.get("missing") or []))
        if r.get("missing_tasks_count") is not None
        else len(r.get("missing") or [])
        for r in reps
    )
    tot_declared_rows = sum(_safe_int(r.get("declared_rows"), 0) for r in reps)
    tot_scored_rows = sum(_safe_int(r.get("scored_rows"), 0) for r in reps)
    tot_bin_checked = sum(_safe_int(r.get("binary_metrics_checked"), 0) for r in reps)
    tot_int_mismatches = sum(len(r.get("integer_count_mismatches") or []) for r in reps)
    max_int_err = max((_safe_float(r.get("max_integer_count_error"), 0.0) for r in reps), default=0.0)

    kpis = [
        _kpi_card("Checks", _fmt_int(report.get("total_checks", len(reps))), f"Format: {fmt}"),
        _kpi_card("OK", _fmt_int(summary.get("ok", 0)), f"Renamed only: {_fmt_int(summary.get('renamed_keys', 0))}", "pos" if passed else ""),
        _kpi_card(
            "Incomplete / Mismatch",
            f"{_fmt_int(summary.get('incomplete', 0))} / {_fmt_int(summary.get('mismatch', 0))}",
            "Must be 0 / 0 to pass",
            "neg" if (_safe_int(summary.get("incomplete"), 0) or _safe_int(summary.get("mismatch"), 0)) else "pos",
        ),
        _kpi_card(
            "Tasks Scored",
            f"{tot_scored_tasks:,} / {tot_declared_tasks:,}",
            f"Rows: {tot_scored_rows:,} / {tot_declared_rows:,}" if tot_declared_rows else "Task-level coverage",
            "neg" if (tot_scored_tasks < tot_declared_tasks or tot_missing_tasks > 0) else "pos",
        ),
    ]
    limited = report.get("limited") if isinstance(report.get("limited"), dict) else {}
    limited_fails = bool(limited.get("fail_on_limit"))
    if _safe_int(limited.get("tasks"), 0) > 0:
        kpis.append(
            _kpi_card(
                "Row Limit",
                f"{_safe_int(limited.get('tasks'), 0):,} task(s)",
                f"Rows scored: {_safe_int(limited.get('effective_rows'), 0):,} / {_safe_int(limited.get('original_rows'), 0):,}",
                "neg" if limited_fails else "",
            )
        )
    if tot_bin_checked > 0:
        kpis.append(
            _kpi_card(
                "Binary Int-Count Check",
                f"{tot_bin_checked:,} checked",
                f"Mismatches: {tot_int_mismatches:,} | max err: {max_int_err:.2e}",
                "neg" if tot_int_mismatches > 0 else "pos",
            )
        )
    parts.append('<section class="kpi-grid">' + "".join(kpis) + "</section>")

    # Checks overview table
    trs = []
    missing_rows: list[dict[str, Any]] = []
    agg_mismatch_rows: list[dict[str, Any]] = []
    child_group_rows: list[dict[str, Any]] = []
    duplicate_rows: list[dict[str, Any]] = []
    int_mismatch_rows: list[dict[str, Any]] = []
    renamed_rows: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []

    def _format_recomputed_map(rec: Any) -> str:
        if not isinstance(rec, dict) or not rec:
            return "n/a"
        return ", ".join(f"{k}={_fmt_float(v, 6)}" for k, v in rec.items())

    for r in reps:
        r_status = str(r.get("status", "unknown"))
        r_model = str(r.get("model") or Path(str(r.get("file", ""))).name or "unknown")
        r_mode = str(r.get("mode") or r.get("format") or fmt)
        r_group = r.get("group")
        if r_mode == "standalone":
            scope_str = "standalone"
            if r_group and r.get("group_aggregate") == "none":
                scope_str = f"{r_group} (no group score)"
            elif r_group and r.get("group_aggregate") == "missing":
                scope_str = f"{r_group} (group score missing)"
            mets = r.get("metrics_checked") or ([r["metric"]] if r.get("metric") else [])
            met_str = ", ".join(str(m) for m in mets) if mets else "n/a"
        elif r.get("format") == "lm-eval":
            scope_str = str(r_group or "")
            met_str = str(r.get("metric") or "")
        else:
            scope_str = Path(str(r.get("file", ""))).name
            met_str = "primary_score" if r.get("format") == "olmes" else "all"

        dt = _safe_int(r.get("declared_tasks"), 0)
        st = _safe_int(r.get("scored_tasks", r.get("result_tasks", 0)), 0)
        dr = _safe_int(r.get("declared_rows"), 0)
        sr = _safe_int(r.get("scored_rows"), 0)

        r_missing = list(r.get("missing") or [])
        missing_task_names = {m.get("task") for m in r_missing if isinstance(m, dict)}
        r_extra_invalid = [
            iv for iv in (r.get("invalid_values") or [])
            if not isinstance(iv, dict) or iv.get("task") not in missing_task_names
        ]
        r_missing_cg = list(r.get("missing_child_groups") or [])
        r_invalid_cg = list(r.get("invalid_child_groups") or [])
        r_int_mm = list(r.get("integer_count_mismatches") or [])
        r_missing_primary = list(r.get("missing_primary") or [])
        r_non_finite = list(r.get("non_finite_metrics") or [])
        r_inst_mm = list(r.get("instance_mismatches") or [])
        r_miss_cons = list(r.get("missing_from_consolidated") or [])
        r_miss_sum = list(r.get("missing_from_summary") or [])
        r_dup_tasks = list(r.get("duplicate_tasks") or [])
        r_dup_sum = list(r.get("duplicate_summary_tasks") or [])
        r_cons_mm = list(r.get("consolidated_score_mismatches") or [])
        r_limited = list(r.get("limited_tasks") or []) if limited_fails else []

        r_agg_issues = 0
        is_grouped_lme = r.get("format") == "lm-eval" and r.get("mode") != "standalone"
        if is_grouped_lme:
            pub_val = r.get("published")
            pub_missing_or_nf = pub_val is None
            recomp_str = _format_recomputed_map(r.get("recomputed_on_scored"))
            matches_pub = r.get("matches_published")
            if pub_missing_or_nf:
                r_agg_issues += 1
                agg_mismatch_rows.append({
                    "model": r_model,
                    "scope": scope_str,
                    "metric": met_str,
                    "published": "non-finite / missing",
                    "recomputed": recomp_str,
                    "reason": "non_finite_published_group_aggregate",
                })
            elif not (matches_pub or []):
                r_agg_issues += 1
                agg_mismatch_rows.append({
                    "model": r_model,
                    "scope": scope_str,
                    "metric": met_str,
                    "published": _fmt_float(pub_val, 6),
                    "recomputed": recomp_str,
                    "reason": "published_aggregate_mismatch",
                })
            if r.get("group_map_consistent") is False and not pub_missing_or_nf:
                r_agg_issues += 1
                agg_mismatch_rows.append({
                    "model": r_model,
                    "scope": scope_str,
                    "metric": met_str,
                    "published": _fmt_float(pub_val, 6),
                    "recomputed": recomp_str,
                    "reason": "groups_map_inconsistent",
                })

        if r.get("group_aggregate") == "missing":
            r_agg_issues += 1
            agg_mismatch_rows.append({
                "model": r_model,
                "scope": scope_str,
                "metric": met_str,
                "published": "non-finite / missing",
                "recomputed": "n/a",
                "reason": "group_score_missing",
            })

        le_agg_failures = [
            (mk_le, ac_le)
            for mk_le, ac_le in (r.get("all_aggregate_checks") or {}).items()
            if isinstance(ac_le, dict) and not ac_le.get("matches_equal_task")
        ]
        for mk_le, ac_le in le_agg_failures:
            agg_mismatch_rows.append({
                "model": r_model,
                "scope": f"{scope_str} [all]",
                "metric": mk_le,
                "published": _fmt_float(ac_le.get("published"), 6),
                "recomputed": _fmt_float(ac_le.get("equal_task_recomputed"), 6),
                "reason": (
                    f"lighteval_all_aggregate_mismatch "
                    f"({ac_le.get('contributing_tasks')}/{ac_le.get('total_result_tasks')} tasks)"
                ),
            })

        issue_cnt = (
            len(r_missing)
            + len(r_extra_invalid)
            + len(r_missing_cg)
            + len(r_invalid_cg)
            + r_agg_issues
            + len(r_int_mm)
            + len(r_missing_primary)
            + len(r_non_finite)
            + len(r_inst_mm)
            + len(r_miss_cons)
            + len(r_miss_sum)
            + len(r_dup_tasks)
            + len(r_dup_sum)
            + len(r_cons_mm)
            + len(le_agg_failures)
            + len(r_limited)
        )
        search_blob = f"{r_model} {r_mode} {scope_str} {met_str} {r_status} {r.get('file', '')}"
        trs.append(
            f'<tr data-filter="{_esc(r_status.lower())}" data-search="{_esc(search_blob)}">'
            f'<td class="mono">{_esc(r_model)}</td>'
            f'<td><span class="badge badge-neutral">{_esc(r_mode)}</span></td>'
            f'<td class="mono">{_esc(scope_str)}</td>'
            f'<td class="mono">{_esc(met_str)}</td>'
            f'<td class="num" data-val="{st}">{st:,} / {dt:,}</td>'
            f'<td class="num" data-val="{sr}">{f"{sr:,} / {dr:,}" if dr else "n/a"}</td>'
            f'<td class="num" data-val="{issue_cnt}">{issue_cnt:,}</td>'
            f"<td>{_status_badge(r_status)}</td>"
            "</tr>"
        )

        for m in r_missing:
            missing_rows.append({"model": r_model, **m})
        for lt in r_limited:
            if not isinstance(lt, dict):
                continue
            missing_rows.append({
                "model": r_model,
                "task": lt.get("task"),
                "config_key": lt.get("config_key"),
                "effective_rows": lt.get("effective_rows"),
                "reason": f"limited_run ({lt.get('effective_rows')}/{lt.get('original_rows')} rows)",
            })
        for cg in r_missing_cg:
            child_group_rows.append({
                "model": r_model,
                "parent_group": scope_str,
                "child_group": cg.get("group"),
                "metric": met_str,
                "published": "n/a",
                "reason": cg.get("reason", "missing_child_group"),
            })
        for icg in r_invalid_cg:
            child_group_rows.append({
                "model": r_model,
                "parent_group": scope_str,
                "child_group": icg.get("group"),
                "metric": met_str,
                "published": _fmt_float(icg.get("published"), 6),
                "reason": icg.get("reason", "invalid_child_group"),
            })
        for im in r_int_mm:
            int_mismatch_rows.append({"model": r_model, "scope": scope_str, **im})
        for rc in r.get("renamed_configs") or []:
            renamed_rows.append({"model": r_model, **rc})
        for iv in r.get("invalid_values") or []:
            invalid_rows.append({"model": r_model, **iv})
        for mp in r_missing_primary:
            missing_rows.append({"model": r_model, "task": mp.get("task"), "config_key": None, "effective_rows": None, "reason": mp.get("reason")})
        for mc in r_miss_cons:
            missing_rows.append({"model": r_model, "task": mc, "config_key": None, "effective_rows": None, "reason": "missing_from_metrics_all"})
        for ms in r_miss_sum:
            missing_rows.append({"model": r_model, "task": ms, "config_key": None, "effective_rows": None, "reason": "missing_from_metrics_json"})
        for dt_dup in r_dup_tasks:
            duplicate_rows.append({"model": r_model, "task": dt_dup, "source": scope_str, "reason": "duplicate_tasks"})
        for ds_dup in r_dup_sum:
            duplicate_rows.append({"model": r_model, "task": ds_dup, "source": "metrics.json", "reason": "duplicate_summary_tasks"})
        for im_o in r_inst_mm:
            missing_rows.append({
                "model": r_model,
                "task": im_o.get("task"),
                "config_key": None,
                "effective_rows": im_o.get("declared_instances") if isinstance(im_o.get("declared_instances"), int) else None,
                "reason": im_o.get("reason") or f"prediction_rows={im_o.get('prediction_rows')}",
            })
        for cm_o in r_cons_mm:
            invalid_rows.append({
                "model": r_model,
                "task": cm_o.get("task"),
                "metric": "primary_score",
                "value": f"metrics-all={cm_o.get('consolidated_primary_score')} != task_file={cm_o.get('task_file_primary_score')}",
            })
        for nf in r_non_finite:
            invalid_rows.append({"model": r_model, "task": nf.get("task"), "metric": nf.get("metric"), "value": nf.get("value")})

    parts.append(
        '<section class="card" data-table-container>'
        '<div class="card-head">'
        "<h2>Audit Checks Overview</h2>"
        f'<span class="card-sub">{len(reps):,} check(s)</span>'
        "</div>"
        '<div class="controls">'
        '<input type="search" class="search-input" data-table-search placeholder="Search model, group, metric, file...">'
        '<div class="filter-group">'
        '<button type="button" class="btn active" data-table-filter="all">All</button>'
        '<button type="button" class="btn" data-table-filter="ok">OK</button>'
        '<button type="button" class="btn" data-table-filter="incomplete">Incomplete</button>'
        '<button type="button" class="btn" data-table-filter="mismatch">Mismatch</button>'
        '<button type="button" class="btn" data-table-filter="renamed_keys">Renamed</button>'
        "</div>"
        '<span class="badge badge-neutral" data-table-count></span>'
        "</div>"
        '<div class="table-wrap"><table><thead><tr>'
        '<th class="sortable">Model / Artifact<span class="sort-ind">↕</span></th>'
        '<th class="sortable">Mode<span class="sort-ind">↕</span></th>'
        '<th class="sortable">Group / Scope<span class="sort-ind">↕</span></th>'
        '<th class="sortable">Metric(s)<span class="sort-ind">↕</span></th>'
        '<th class="sortable num" data-sort-type="num">Tasks<span class="sort-ind">↕</span></th>'
        '<th class="sortable num" data-sort-type="num">Rows<span class="sort-ind">↕</span></th>'
        '<th class="sortable num" data-sort-type="num">Issues<span class="sort-ind">↕</span></th>'
        '<th class="sortable">Status<span class="sort-ind">↕</span></th>'
        "</tr></thead>"
        f'<tbody>{"".join(trs)}</tbody></table></div>'
        "</section>"
    )

    if missing_rows:
        m_trs = []
        for m in missing_rows:
            reasons_txt = ", ".join(str(x) for x in m.get("reasons", [m.get("reason", "")]))
            if m.get("orphaned_suffixed_result_key"):
                reasons_txt += f" (orphaned result key: {m['orphaned_suffixed_result_key']})"
            m_trs.append(
                f'<tr data-filter="missing" data-search="{_esc(m.get("model"))} {_esc(m.get("task"))} {_esc(reasons_txt)}">'
                f'<td class="mono">{_esc(m.get("model"))}</td>'
                f'<td class="mono">{_esc(m.get("task"))}</td>'
                f'<td class="mono">{_esc(m.get("config_key") if m.get("config_key") is not None else "n/a")}</td>'
                f'<td class="num" data-val="{_num_attr(m.get("effective_rows"), "-1")}">'
                f'{_esc(_fmt_int(m.get("effective_rows")))}</td>'
                f'<td class="mono neg-text">{_esc(reasons_txt)}</td>'
                "</tr>"
            )
        parts.append(
            '<section class="card" data-table-container>'
            '<div class="card-head"><h2>Missing &amp; Incomplete Tasks</h2>'
            f'<span class="card-sub">{len(missing_rows):,} finding(s)</span></div>'
            '<div class="controls">'
            '<input type="search" class="search-input" data-table-search placeholder="Filter missing tasks...">'
            '<span class="badge badge-neutral" data-table-count></span>'
            "</div>"
            '<div class="table-wrap"><table><thead><tr>'
            '<th class="sortable">Model<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Task<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Config Key<span class="sort-ind">↕</span></th>'
            '<th class="sortable num" data-sort-type="num">Rows<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Reason(s)<span class="sort-ind">↕</span></th>'
            f'</tr></thead><tbody>{"".join(m_trs)}</tbody></table></div>'
            "</section>"
        )

    if agg_mismatch_rows:
        am_trs = []
        for am in agg_mismatch_rows:
            am_trs.append(
                f'<tr data-filter="mismatch" data-search="{_esc(am.get("model"))} {_esc(am.get("scope"))} {_esc(am.get("metric"))} {_esc(am.get("reason"))}">'
                f'<td class="mono">{_esc(am.get("model"))}</td>'
                f'<td class="mono">{_esc(am.get("scope"))}</td>'
                f'<td class="mono">{_esc(am.get("metric"))}</td>'
                f'<td class="mono">{_esc(am.get("published"))}</td>'
                f'<td class="mono">{_esc(am.get("recomputed"))}</td>'
                f'<td class="mono neg-text">{_esc(am.get("reason"))}</td>'
                "</tr>"
            )
        parts.append(
            '<section class="card" data-table-container>'
            '<div class="card-head"><h2>Aggregate Mismatches &amp; Drift</h2>'
            f'<span class="card-sub">{len(agg_mismatch_rows):,} finding(s)</span></div>'
            '<div class="controls">'
            '<input type="search" class="search-input" data-table-search placeholder="Filter aggregate mismatches...">'
            '<span class="badge badge-neutral" data-table-count></span>'
            "</div>"
            '<div class="table-wrap"><table><thead><tr>'
            '<th class="sortable">Model<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Group / Scope<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Metric<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Published<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Recomputed<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Reason<span class="sort-ind">↕</span></th>'
            f'</tr></thead><tbody>{"".join(am_trs)}</tbody></table></div>'
            "</section>"
        )

    if child_group_rows:
        cg_trs = []
        for cg in child_group_rows:
            cg_trs.append(
                f'<tr data-filter="child" data-search="{_esc(cg.get("model"))} {_esc(cg.get("parent_group"))} {_esc(cg.get("child_group"))} {_esc(cg.get("reason"))}">'
                f'<td class="mono">{_esc(cg.get("model"))}</td>'
                f'<td class="mono">{_esc(cg.get("parent_group"))}</td>'
                f'<td class="mono">{_esc(cg.get("child_group"))}</td>'
                f'<td class="mono">{_esc(cg.get("metric"))}</td>'
                f'<td class="mono">{_esc(cg.get("published"))}</td>'
                f'<td class="mono neg-text">{_esc(cg.get("reason"))}</td>'
                "</tr>"
            )
        parts.append(
            '<section class="card" data-table-container>'
            '<div class="card-head"><h2>Nested Child-Group Issues</h2>'
            f'<span class="card-sub">{len(child_group_rows):,} finding(s)</span></div>'
            '<div class="controls">'
            '<input type="search" class="search-input" data-table-search placeholder="Filter child-group issues...">'
            '<span class="badge badge-neutral" data-table-count></span>'
            "</div>"
            '<div class="table-wrap"><table><thead><tr>'
            '<th class="sortable">Model<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Parent Group<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Child Group<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Metric<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Published<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Reason<span class="sort-ind">↕</span></th>'
            f'</tr></thead><tbody>{"".join(cg_trs)}</tbody></table></div>'
            "</section>"
        )

    if duplicate_rows:
        dp_trs = []
        for dp in duplicate_rows:
            dp_trs.append(
                f'<tr data-filter="duplicate" data-search="{_esc(dp.get("model"))} {_esc(dp.get("task"))} {_esc(dp.get("source"))} {_esc(dp.get("reason"))}">'
                f'<td class="mono">{_esc(dp.get("model"))}</td>'
                f'<td class="mono">{_esc(dp.get("task"))}</td>'
                f'<td class="mono">{_esc(dp.get("source"))}</td>'
                f'<td class="mono neg-text">{_esc(dp.get("reason"))}</td>'
                "</tr>"
            )
        parts.append(
            '<section class="card" data-table-container>'
            '<div class="card-head"><h2>Duplicate Tasks</h2>'
            f'<span class="card-sub">{len(duplicate_rows):,} finding(s)</span></div>'
            '<div class="controls">'
            '<input type="search" class="search-input" data-table-search placeholder="Filter duplicate tasks...">'
            '<span class="badge badge-neutral" data-table-count></span>'
            "</div>"
            '<div class="table-wrap"><table><thead><tr>'
            '<th class="sortable">Model / Artifact<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Task<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Source<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Reason<span class="sort-ind">↕</span></th>'
            f'</tr></thead><tbody>{"".join(dp_trs)}</tbody></table></div>'
            "</section>"
        )

    if int_mismatch_rows:
        im_trs = []
        for im in int_mismatch_rows:
            im_val = _safe_float(im.get("value"), 0.0)
            im_nr = _safe_float(im.get("nearest_ratio"), 0.0)
            im_err = _safe_float(im.get("abs_error"), 0.0)
            im_trs.append(
                f'<tr data-filter="mismatch" data-search="{_esc(im.get("model"))} {_esc(im.get("scope", ""))} {_esc(im.get("task"))} {_esc(im.get("metric"))}">'
                f'<td class="mono">{_esc(im.get("model"))}</td>'
                f'<td class="mono">{_esc(im.get("task"))}</td>'
                f'<td class="mono">{_esc(im.get("metric"))}</td>'
                f'<td class="num" data-val="{im_val:.12f}">{_esc(_fmt_float(im.get("value"), 8))}</td>'
                f'<td class="num" data-val="{_num_attr(im.get("effective_rows"))}">{_esc(_fmt_int(im.get("effective_rows")))}</td>'
                f'<td class="num" data-val="{im_nr:.12f}">{_esc(im.get("nearest_count"))}/{_esc(im.get("effective_rows"))} ({_esc(_fmt_float(im.get("nearest_ratio"), 8))})</td>'
                f'<td class="num neg-text" data-val="{im_err:.12e}">{im_err:.3e}</td>'
                "</tr>"
            )
        parts.append(
            '<section class="card" data-table-container>'
            '<div class="card-head"><h2>Binary Integer-Count Compatibility Mismatches</h2>'
            f'<span class="card-sub">{len(int_mismatch_rows):,} finding(s)</span></div>'
            '<div class="controls">'
            '<input type="search" class="search-input" data-table-search placeholder="Filter mismatches...">'
            '<span class="badge badge-neutral" data-table-count></span>'
            "</div>"
            '<div class="table-wrap"><table><thead><tr>'
            '<th class="sortable">Model<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Task<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Metric<span class="sort-ind">↕</span></th>'
            '<th class="sortable num" data-sort-type="num">Published<span class="sort-ind">↕</span></th>'
            '<th class="sortable num" data-sort-type="num">Effective N<span class="sort-ind">↕</span></th>'
            '<th class="sortable num" data-sort-type="num">Nearest k/N<span class="sort-ind">↕</span></th>'
            '<th class="sortable num" data-sort-type="num">Abs Error<span class="sort-ind">↕</span></th>'
            f'</tr></thead><tbody>{"".join(im_trs)}</tbody></table></div>'
            "</section>"
        )

    if renamed_rows:
        rc_trs = []
        for rc in renamed_rows:
            rc_trs.append(
                f'<tr data-filter="renamed" data-search="{_esc(rc.get("model"))} {_esc(rc.get("task"))} {_esc(rc.get("config_key"))}">'
                f'<td class="mono">{_esc(rc.get("model"))}</td>'
                f'<td class="mono">{_esc(rc.get("task"))}</td>'
                f'<td class="mono warn-text">{_esc(rc.get("config_key"))}</td>'
                f'<td>{_status_badge("SUFFIX SHADOWING" if rc.get("suffix_shadowing") else "RENAMED")}</td>'
                "</tr>"
            )
        parts.append(
            '<section class="card" data-table-container>'
            '<div class="card-head"><h2>Renamed / Suffix-Shadowed Config Keys</h2>'
            f'<span class="card-sub">{len(renamed_rows):,} finding(s)</span></div>'
            '<div class="table-wrap"><table><thead><tr>'
            '<th class="sortable">Model<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Canonical Task<span class="sort-ind">↕</span></th>'
            '<th class="sortable">Config Key<span class="sort-ind">↕</span></th>'
            '<th>Type</th>'
            f'</tr></thead><tbody>{"".join(rc_trs)}</tbody></table></div>'
            "</section>"
        )

    if invalid_rows:
        iv_trs = []
        for iv in invalid_rows:
            iv_trs.append(
                f'<tr><td class="mono">{_esc(iv.get("model"))}</td>'
                f'<td class="mono">{_esc(iv.get("task"))}</td>'
                f'<td class="mono">{_esc(iv.get("metric", ""))}</td>'
                f'<td class="mono neg-text">{_esc(iv.get("value"))}</td></tr>'
            )
        parts.append(
            '<section class="card">'
            '<div class="card-head"><h2>Invalid / Non-Finite Metric Values</h2>'
            f'<span class="card-sub">{len(invalid_rows):,} finding(s)</span></div>'
            '<div class="table-wrap"><table><thead><tr>'
            "<th>Model</th><th>Task</th><th>Metric</th><th>Value</th>"
            f'</tr></thead><tbody>{"".join(iv_trs)}</tbody></table></div>'
            "</section>"
        )

    return "\n".join(parts)


def render_omissions_html(report: dict[str, Any]) -> str:
    """Render an interactive HTML report for `evalcheck omissions`."""
    verdict_word = "PASSED" if report.get("passed") else "GATE FAILED"
    body = _render_omissions_sections(report, include_verdict=True)
    return _wrap_html_page(
        title=f"evalcheck omissions — {verdict_word}",
        command="omissions",
        body_html=body,
        payload=report,
    )


def _render_rollout_sections(report: dict[str, Any], *, include_verdict: bool = True, source_label: str = "") -> str:
    passed = bool(report.get("passed"))
    tr = report.get("truncation") or {}
    ex = report.get("extraction") or {}
    ab = report.get("abstention") or {}
    rpp = report.get("rollouts_per_prompt") or {}
    issues = list(report.get("issues") or [])
    total = _safe_int(report.get("total_rollouts"), 0)

    parts: list[str] = []
    if include_verdict:
        verdict_cls = "pass" if passed else "fail"
        verdict_word = "PASSED" if passed else "GATE FAILED"
        parts.append(
            f'<section class="verdict {verdict_cls}">'
            '<div class="verdict-main">'
            '<div class="verdict-title-row">'
            f"{_status_badge(verdict_word)}"
            "<h1>Generative / CoT Rollout Audit</h1>"
            "</div>"
            + (f'<div class="meta-line">Source: {_esc(source_label)}</div>' if source_label else "")
            + f'<div class="meta-line">Rollouts: {total:,} &middot; Unique Prompts: {_esc(_fmt_int(report.get("unique_prompts")))} '
            f'&middot; k=[{_esc(rpp.get("min"))}..{_esc(rpp.get("max"))}]</div>'
            "</div></section>"
        )

    parts.append(_gate_failures_box(issues, title="Rollout Audit Issues"))

    mean_sc = report.get("overall_mean_score")
    if mean_sc is None and report.get("scored_subset_mean_score") is not None:
        mean_val = _fmt_pct(report["scored_subset_mean_score"])
        mean_sub = f"Scored subset ({_fmt_int(report.get('scored_rollouts', 0))}/{total:,})"
    else:
        mean_val = _fmt_pct(mean_sc)
        mean_sub = f"Empirical pass@k: {_fmt_pct(report.get('prompt_pass_at_k_empirical'))}"

    kpis = [
        _kpi_card("Rollouts", f"{total:,}", f"Prompts: {_fmt_int(report.get('unique_prompts'))} | k=[{rpp.get('min')}..{rpp.get('max')}]"),
        _kpi_card("Mean Score", mean_val, mean_sub),
        _kpi_card(
            "Truncation Rate",
            _fmt_pct(tr.get("rate")),
            f"{_fmt_int(tr.get('count'))} truncated | clean-stop score: {_fmt_pct(tr.get('mean_score_clean_stops'))}",
            "neg" if _safe_int(tr.get("count"), 0) > 0 else "pos",
        ),
        _kpi_card(
            "Parse-Fail Rate",
            _fmt_pct(ex.get("parse_fail_rate")),
            f"{_fmt_int(ex.get('parse_failed_count'))} failed | after-stop: {_fmt_pct(ex.get('parse_failed_after_stop_rate'))}",
            "neg" if _safe_int(ex.get("parse_failed_count"), 0) > 0 else "pos",
        ),
        _kpi_card(
            "Coverage / Selective Acc",
            _fmt_pct(ab.get("coverage")) if ab.get("coverage") is not None else "n/a",
            f"Selective: {_fmt_pct(ab.get('selective_accuracy') if ab.get('selective_accuracy') is not None else ab.get('selective_mean_score'))}",
        ),
    ]
    parts.append('<section class="kpi-grid">' + "".join(kpis) + "</section>")

    # Termination breakdown bar
    if total > 0:
        clean_c = _safe_int(tr.get("clean_stop_count"), 0)
        trunc_c = _safe_int(tr.get("count"), 0)
        err_c = _safe_int(tr.get("error_count"), 0)
        unk_c = _safe_int(tr.get("unknown_finish_count"), 0)
        miss_c = max(0, total - _safe_int(tr.get("telemetry_rows"), 0))
        t_buckets = [
            ("clean", "Clean Stop", clean_c, "seg-repairs"),
            ("trunc", "Truncated (Length)", trunc_c, "seg-regressions"),
            ("error", "Error", err_c, "seg-mirage"),
            ("unknown", "Unknown Finish", unk_c, "seg-both-wrong-same"),
            ("missing", "No Telemetry", miss_c, "seg-unknown"),
        ]
        segs = []
        cells = []
        for k, lbl, cnt, cls in t_buckets:
            pct = (cnt / total) * 100.0
            if cnt > 0:
                segs.append(f'<div class="bar-seg {cls}" style="width:{pct:.4f}%" title="{_esc(lbl)}: {cnt:,} ({pct:.2f}%)"></div>')
            cells.append(
                f'<div class="matrix-cell"><div class="matrix-cell-head"><span class="swatch {cls}"></span><span>{_esc(lbl)}</span></div>'
                f'<div class="matrix-cell-num">{cnt:,}</div><div class="matrix-cell-pct">{pct:.2f}%</div></div>'
            )
        parts.append(
            '<section class="card">'
            '<div class="card-head"><h2>Termination Breakdown</h2>'
            f'<span class="card-sub">Telemetry: {_esc(_fmt_int(tr.get("telemetry_rows")))}/{total:,}</span></div>'
            f'<div class="stacked-bar-wrap"><div class="stacked-bar">{"".join(segs)}</div></div>'
            f'<div class="matrix-grid">{"".join(cells)}</div>'
            "</section>"
        )

    if "calibration" in report:
        cal = report["calibration"]
        parts.append(
            '<section class="card"><div class="card-head"><h2>Binary Calibration</h2>'
            f'<span class="card-sub">n={_esc(_fmt_int(cal.get("scored_samples")))}</span></div>'
            '<div class="kpi-grid">'
            + _kpi_card("Brier Score", _fmt_float(cal.get("brier_score")))
            + _kpi_card("ECE (10-bin)", _fmt_float(cal.get("ece_10bin")))
            + _kpi_card("Mean Confidence", _fmt_pct(cal.get("mean_confidence")))
            + _kpi_card("Empirical Accuracy", _fmt_pct(cal.get("empirical_accuracy")))
            + "</div></section>"
        )

    if "paired_transitions" in report:
        pt = report["paired_transitions"]
        pt_rows = "".join(
            f'<tr><td class="mono">{_esc(k)}</td><td class="num">{_esc(_fmt_int(v))}</td></tr>'
            for k, v in sorted(pt.items())
        )
        parts.append(
            '<section class="card"><div class="card-head"><h2>Paired Transitions</h2></div>'
            '<div class="table-wrap"><table><thead><tr><th>Transition</th><th class="num">Count</th></tr></thead>'
            f"<tbody>{pt_rows}</tbody></table></div></section>"
        )

    return "\n".join(parts)


def render_rollout_html(report: dict[str, Any], *, source_label: str = "") -> str:
    """Render an interactive HTML report for `evalcheck rollout`."""
    verdict_word = "PASSED" if report.get("passed") else "GATE FAILED"
    body = _render_rollout_sections(report, include_verdict=True, source_label=source_label)
    return _wrap_html_page(
        title=f"evalcheck rollout — {verdict_word}",
        command="rollout",
        body_html=body,
        payload=report,
    )


def _render_stability_sections(report: dict[str, Any], *, include_verdict: bool = True, target_label: str = "") -> str:
    passed = bool(report.get("passed", True))
    gate_failures = list(report.get("gate_failures") or [])
    rev = report.get("reversals") or {}
    mr = report.get("margin_filtered_reversals") or {}
    tu = report.get("task_clustered_uncertainty") or {}
    ab = report.get("algebraic_bound_clustered_t") or {}
    fi = report.get("fragility_index") or {}

    parts: list[str] = []
    if include_verdict:
        verdict_cls = "pass" if passed else "fail"
        verdict_word = "PASSED" if passed else "GATE FAILED"
        parts.append(
            f'<section class="verdict {verdict_cls}">'
            '<div class="verdict-main">'
            '<div class="verdict-title-row">'
            f"{_status_badge(verdict_word)}"
            f'<span class="badge badge-info">leave-{_esc(report.get("k"))}-out</span>'
            "<h1>Ranking Stability &amp; Task-Clustered Uncertainty</h1>"
            "</div>"
            + (f'<div class="meta-line">Target: {_esc(target_label)}</div>' if target_label else "")
            + f'<div class="meta-line">Runs: {_esc(_fmt_int(report.get("runs")))} &middot; Unique Models: {_esc(_fmt_int(report.get("unique_models")))} '
            f'&middot; Tasks: {_esc(_fmt_int(report.get("tasks")))} &middot; Pairs: {_esc(_fmt_int(report.get("total_pairs")))} '
            f'&middot; Drops Evaluated: {_esc(_fmt_int(report.get("drops_evaluated")))}</div>'
            "</div></section>"
        )

    parts.append(_gate_failures_box(gate_failures))

    bound_val = (
        f"|t| < {float(ab['conservative_upper_bound']):.4f}"
        if (ab.get("applicable") and isinstance(ab.get("conservative_upper_bound"), (int, float)) and not isinstance(ab.get("conservative_upper_bound"), bool))
        else "n/a (weighted)"
    )
    med_pct_val = fi.get("median_pct_pairs_flipped", 0.0)
    med_pct_str = (
        f"{float(med_pct_val):.3f}%"
        if (isinstance(med_pct_val, (int, float)) and not isinstance(med_pct_val, bool))
        else str(med_pct_val)
    )
    min_marg_val = mr.get("min_margin_mean_scale", 0)
    min_marg_str = (
        f"{min_marg_val:g}"
        if (isinstance(min_marg_val, (int, float)) and not isinstance(min_marg_val, bool))
        else str(min_marg_val)
    )
    kpis = [
        _kpi_card("Median Reversals", _fmt_float(rev.get("median"), 1), f"Min {rev.get('min')} | p95 {rev.get('p95')} | Max {rev.get('max')}"),
        _kpi_card("Median Pairs Flipped", med_pct_str, f"Total pairs: {_fmt_int(report.get('total_pairs'))}"),
        _kpi_card(
            f"Clustered SE (df={tu.get('df')})",
            _fmt_float(tu.get("median_clustered_se_mean"), 6),
            f"t_0.975={_fmt_float(tu.get('t_crit_two_sided_05'), 4)} | Below t: {tu.get('below_t_crit_pct')}%",
        ),
        _kpi_card("Cauchy-Schwarz Bound", bound_val, f"Mean-scale margin >= {min_marg_str} (max={mr.get('max')})"),
    ]
    parts.append('<section class="kpi-grid">' + "".join(kpis) + "</section>")

    if "highlight" in report and report["highlight"] is not None:
        hl = report["highlight"]
        hl_pct = hl.get("midrank_percentile_pct", 0.0)
        hl_pct_str = (
            f"{float(hl_pct):.1f}%"
            if (isinstance(hl_pct, (int, float)) and not isinstance(hl_pct, bool))
            else _esc(hl_pct)
        )
        parts.append(
            '<div class="alert alert-info">'
            f"<strong>Highlighted Drop ({_esc(', '.join(str(x) for x in (hl.get('tasks') or [])))}):</strong> "
            f"{_esc(hl.get('reversals'))} reversals (fewer={_esc(hl.get('fewer'))}, equal={_esc(hl.get('equal'))}, more={_esc(hl.get('more'))}, "
            f"mid-rank percentile={hl_pct_str})."
            "</div>"
        )

    most_f = list(report.get("most_fragile") or [])
    least_f = list(report.get("least_fragile") or [])
    rows_combined = [("most_fragile", d) for d in most_f] + [("least_fragile", d) for d in least_f]
    max_rev = max((_safe_int(d.get("reversals"), 0) for _, d in rows_combined), default=1) or 1
    d_trs = []
    for kind, d in rows_combined:
        t_str = ", ".join(str(x) for x in d.get("tasks") or [])
        rv = _safe_int(d.get("reversals"), 0)
        bar_w = min(100.0, (rv / max_rev) * 100.0)
        d_trs.append(
            f'<tr data-filter="{kind}" data-search="{_esc(t_str)} {kind}">'
            f'<td class="mono">{_esc(t_str)}</td>'
            f'<td>{_status_badge("MOST FRAGILE" if kind == "most_fragile" else "LEAST FRAGILE")}</td>'
            f'<td class="num" data-val="{rv}">{_esc(_fmt_int(d.get("reversals", 0)))}</td>'
            f'<td class="delta-bar-cell"><div class="delta-track"><span style="display:block;height:100%;width:{bar_w:.1f}%;background:var(--info)"></span></div></td>'
            "</tr>"
        )
    parts.append(
        '<section class="card" data-table-container>'
        '<div class="card-head"><h2>Most &amp; Least Fragile Task Drops</h2>'
        f'<span class="card-sub">Showing top/bottom {len(most_f)} / {len(least_f)} drops</span></div>'
        '<div class="controls">'
        '<input type="search" class="search-input" data-table-search placeholder="Filter tasks...">'
        '<div class="filter-group">'
        '<button type="button" class="btn active" data-table-filter="all">All</button>'
        '<button type="button" class="btn" data-table-filter="most_fragile">Most Fragile</button>'
        '<button type="button" class="btn" data-table-filter="least_fragile">Least Fragile</button>'
        "</div>"
        '<span class="badge badge-neutral" data-table-count></span>'
        "</div>"
        '<div class="table-wrap"><table><thead><tr>'
        '<th class="sortable">Dropped Task(s)<span class="sort-ind">↕</span></th>'
        '<th class="sortable">Rank<span class="sort-ind">↕</span></th>'
        '<th class="sortable num" data-sort-type="num">Reversals<span class="sort-ind">↕</span></th>'
        "<th>Relative</th>"
        f'</tr></thead><tbody>{"".join(d_trs)}</tbody></table></div>'
        "</section>"
    )
    return "\n".join(parts)


def render_stability_html(report: dict[str, Any], *, target_label: str = "") -> str:
    """Render an interactive HTML report for `evalcheck stability`."""
    verdict_word = "PASSED" if report.get("passed", True) else "GATE FAILED"
    body = _render_stability_sections(report, include_verdict=True, target_label=target_label)
    return _wrap_html_page(
        title=f"evalcheck stability — {verdict_word}",
        command="stability",
        body_html=body,
        payload=report,
    )


def render_check_html(report: dict[str, Any], *, target_label: str = "") -> str:
    """Render an interactive HTML report for `evalcheck check`."""
    passed = bool(report.get("passed"))
    gate_failures = list(report.get("gate_failures") or [])
    om = report.get("omissions") or {}
    st = report.get("stability")
    rl = report.get("rollouts")

    verdict_cls = "pass" if passed else "fail"
    verdict_word = "PASSED" if passed else "GATE FAILED"
    parts: list[str] = [
        f'<section class="verdict {verdict_cls}">'
        '<div class="verdict-main">'
        '<div class="verdict-title-row">'
        f"{_status_badge(verdict_word)}"
        f'<span class="badge badge-info">{_esc(om.get("format", "unknown"))}</span>'
        "<h1>Unified CI Preflight Check</h1>"
        "</div>"
        f'<div class="meta-line">Target: {_esc(target_label or om.get("target", ""))}</div>'
        "</div></section>",
        _gate_failures_box(gate_failures),
    ]

    parts.append('<h2 style="margin:18px 0 10px;font-size:16px">1. Omissions &amp; Artifact Integrity</h2>')
    parts.append(_render_omissions_sections(om, include_verdict=False))

    if isinstance(st, dict):
        parts.append('<h2 style="margin:22px 0 10px;font-size:16px">2. Multi-Run Stability</h2>')
        if st.get("status") == "executed":
            parts.append(_render_stability_sections(st, include_verdict=False))
        else:
            parts.append(
                '<section class="card">'
                f'<div class="card-head"><h2>Stability</h2>{_status_badge("SKIPPED")}</div>'
                f'<div class="meta-line">Reason: {_esc(st.get("reason", "skipped"))}</div>'
                "</section>"
            )

    if isinstance(rl, dict):
        parts.append('<h2 style="margin:22px 0 10px;font-size:16px">3. Generative / CoT Rollouts</h2>')
        parts.append(_render_rollout_sections(rl, include_verdict=False))

    return _wrap_html_page(
        title=f"evalcheck check — {verdict_word}",
        command="check",
        body_html="\n".join(parts),
        payload=report,
    )


def render_ties_html(report: dict[str, Any], *, source_label: str = "") -> str:
    """Render an interactive HTML report for `evalcheck ties` (single-run and paired TSV)."""
    passed = bool(report.get("passed", True))
    gate_failures = list(report.get("gate_failures") or [])
    tie_mode = str(report.get("mode", "single_run_tsv"))
    arith = str(report.get("arithmetic", "float64"))
    rows_total = _safe_int(report.get("rows"), 0)

    verdict_cls = "pass" if passed else "fail"
    verdict_word = "PASSED" if passed else "GATE FAILED"
    parts: list[str] = []

    if tie_mode == "paired_run_tsv":
        ov = report.get("overlap") or {}
        exp_sh = report.get("expected_uniform_shared_switches") or {}
        exp_in = report.get("expected_independent_random_switches") or {}
        parts.append(
            f'<section class="verdict {verdict_cls}">'
            '<div class="verdict-main">'
            '<div class="verdict-title-row">'
            f"{_status_badge(verdict_word)}"
            '<span class="badge badge-info">paired_run_tsv</span>'
            f'<span class="badge badge-neutral">{_esc(arith)}</span>'
            "<h1>Paired Tie-Breaking Switch Audit</h1>"
            "</div>"
            + (f'<div class="meta-line">Source: {_esc(source_label)}</div>' if source_label else "")
            + f'<div class="meta-line">Rows: {_esc(_fmt_int(report.get("rows")))} &middot; Arithmetic: {_esc(arith)}</div>'
            "</div></section>"
        )
        parts.append(_gate_failures_box(gate_failures))

        kpis = [
            _kpi_card("Rows Audited", _fmt_int(report.get("rows")), f"Arithmetic: {arith}"),
            _kpi_card(
                "Printed / Alpha Switches",
                f"{_fmt_int(report.get('printed_order_switches'))} / {_fmt_int(report.get('alphabetical_order_switches'))}",
                f"Both: {_fmt_int(ov.get('both'))} | Printed only: {_fmt_int(ov.get('printed_only'))} | Alpha only: {_fmt_int(ov.get('alphabetical_only'))}",
            ),
            _kpi_card(
                "Forced / Priority-Sensitive",
                f"{_fmt_int(report.get('forced_switches'))} / {_fmt_int(report.get('priority_sensitive_rows'))}",
                f"Identical tie both runs: {_fmt_int(report.get('identical_tie_both_runs'))}",
                "warn" if _safe_int(report.get("priority_sensitive_rows"), 0) > 0 else "",
            ),
            _kpi_card(
                "Expected Shared / Indep",
                f"{_fmt_float(exp_sh.get('float'), 2)} / {_fmt_float(exp_in.get('float'), 2)}",
                f"Exact: {exp_sh.get('exact_fraction', 'n/a')} vs {exp_in.get('exact_fraction', 'n/a')}",
            ),
        ]
        parts.append('<section class="kpi-grid">' + "".join(kpis) + "</section>")

        if rows_total > 0:
            ov_buckets = [
                ("both", "Both Switched", _safe_int(ov.get("both"), 0), "seg-both-correct"),
                ("printed_only", "Printed-Order Only", _safe_int(ov.get("printed_only"), 0), "seg-mirage"),
                ("alpha_only", "Alphabetical Only", _safe_int(ov.get("alphabetical_only"), 0), "seg-regressions"),
                ("neither", "Neither Switched", _safe_int(ov.get("neither"), 0), "seg-both-wrong-same"),
            ]
            segs = []
            cells = []
            for _k, lbl, cnt, cls in ov_buckets:
                pct = (cnt / rows_total) * 100.0
                if cnt > 0:
                    segs.append(f'<div class="bar-seg {cls}" style="width:{pct:.4f}%" title="{_esc(lbl)}: {cnt:,} ({pct:.2f}%)"></div>')
                cells.append(
                    f'<div class="matrix-cell"><div class="matrix-cell-head"><span class="swatch {cls}"></span><span>{_esc(lbl)}</span></div>'
                    f'<div class="matrix-cell-num">{cnt:,}</div><div class="matrix-cell-pct">{pct:.2f}%</div></div>'
                )
            parts.append(
                '<section class="card">'
                '<div class="card-head"><h2>Switch-Order Overlap Distribution</h2>'
                f'<span class="card-sub">{rows_total:,} paired row(s)</span></div>'
                f'<div class="stacked-bar-wrap"><div class="stacked-bar">{"".join(segs)}</div></div>'
                f'<div class="matrix-grid">{"".join(cells)}</div>'
                "</section>"
            )
    else:
        fl = report.get("first_to_last") or {}
        rb = report.get("rowwise_bounds") or {}
        exp_u = report.get("expected_uniform_correct") or {}
        labels_list = [str(x) for x in (report.get("labels") or [])]
        any_excess = bool(report.get("any_excessive_ties_detected"))
        tied_rows = _safe_int(report.get("tied_rows"), 0)
        untied_rows = _safe_int(report.get("untied_rows"), 0)
        f64_diffs = _safe_int(report.get("float64_vs_exact_topset_diffs"), 0)

        parts.append(
            f'<section class="verdict {verdict_cls}">'
            '<div class="verdict-main">'
            '<div class="verdict-title-row">'
            f"{_status_badge(verdict_word)}"
            '<span class="badge badge-info">single_run_tsv</span>'
            f'<span class="badge badge-neutral">{_esc(arith)}</span>'
            + ('<span class="badge badge-warn">EXCESSIVE TIES</span>' if any_excess else "")
            + "<h1>Tie-Breaking &amp; Near-Tie Sensitivity Audit</h1>"
            "</div>"
            + (f'<div class="meta-line">Source: {_esc(source_label)}</div>' if source_label else "")
            + f'<div class="meta-line">Rows: {_esc(_fmt_int(report.get("rows")))} &middot; Labels: {_esc(", ".join(labels_list))} '
            f'&middot; Threshold: {_esc(_fmt_pct(report.get("collapse_threshold"), 1))}</div>'
            "</div></section>"
        )
        parts.append(_gate_failures_box(gate_failures))

        net_d = fl.get("net_delta")
        net_str = f"{net_d:+d}" if (isinstance(net_d, int) and not isinstance(net_d, bool)) else str(net_d if net_d is not None else "n/a")
        kpis = [
            _kpi_card(
                "Tied Rows",
                f"{_fmt_int(report.get('tied_rows'))} / {_fmt_int(report.get('rows'))}",
                f"Tie rate: {_fmt_pct(report.get('tie_rate'), 3)} (threshold {_fmt_pct(report.get('collapse_threshold'), 1)})",
                "neg" if any_excess else ("warn" if tied_rows > 0 else "pos"),
            ),
            _kpi_card(
                "First vs Last Correct",
                f"{_fmt_int(report.get('first_correct'))} -> {_fmt_int(report.get('last_correct'))}",
                f"Net: {net_str} | Uniform exp: {_fmt_float(exp_u.get('float'), 2)} ({exp_u.get('exact_fraction', 'n/a')})",
            ),
            _kpi_card(
                "Rowwise Bounds",
                f"[{_fmt_int(rb.get('min_correct'))}, {_fmt_int(rb.get('max_correct'))}]",
                f"Binomial SE: {report.get('pooled_binomial_se_items', 'n/a')} items / {_fmt_float(report.get('pooled_binomial_se_pp'), 3)} pp",
            ),
            _kpi_card(
                "f64 vs Exact Diffs",
                _fmt_int(report.get("float64_vs_exact_topset_diffs")),
                f"Arithmetic: {arith}",
                "warn" if f64_diffs > 0 else "pos",
            ),
        ]
        if isinstance(report.get("alt_policy"), dict):
            ap = report["alt_policy"]
            ap_net = ap.get("net_delta")
            ap_net_str = f"{ap_net:+d}" if (isinstance(ap_net, int) and not isinstance(ap_net, bool)) else str(ap_net if ap_net is not None else "n/a")
            kpis.append(
                _kpi_card(
                    "Alt Policy Correct",
                    _fmt_int(ap.get("correct")),
                    f"{ap.get('name', 'alt')} | changed={_fmt_int(ap.get('changed_decisions'))}, net={ap_net_str}",
                )
            )
        parts.append('<section class="kpi-grid">' + "".join(kpis) + "</section>")

        if rows_total > 0:
            fl_g = _safe_int(fl.get("gained"), 0)
            fl_l = _safe_int(fl.get("lost"), 0)
            fl_bw = _safe_int(fl.get("both_wrong"), 0)
            t_buckets = [
                ("untied", "Untied Rows", untied_rows, "seg-both-correct"),
                ("gained", "First -> Last Gained", fl_g, "seg-repairs"),
                ("lost", "First -> Last Lost", fl_l, "seg-regressions"),
                ("both_wrong", "Tied Both Wrong", fl_bw, "seg-mirage"),
            ]
            segs = []
            cells = []
            for _k, lbl, cnt, cls in t_buckets:
                pct = (cnt / rows_total) * 100.0
                if cnt > 0:
                    segs.append(f'<div class="bar-seg {cls}" style="width:{pct:.4f}%" title="{_esc(lbl)}: {cnt:,} ({pct:.2f}%)"></div>')
                cells.append(
                    f'<div class="matrix-cell"><div class="matrix-cell-head"><span class="swatch {cls}"></span><span>{_esc(lbl)}</span></div>'
                    f'<div class="matrix-cell-num">{cnt:,}</div><div class="matrix-cell-pct">{pct:.2f}%</div></div>'
                )
            parts.append(
                '<section class="card">'
                '<div class="card-head"><h2>Row Tie &amp; First-to-Last Swing Distribution</h2>'
                f'<span class="card-sub">{rows_total:,} row(s)</span></div>'
                f'<div class="stacked-bar-wrap"><div class="stacked-bar">{"".join(segs)}</div></div>'
                f'<div class="matrix-grid">{"".join(cells)}</div>'
                "</section>"
            )

        if isinstance(report.get("shared_priority_bounds"), dict):
            sp = report["shared_priority_bounds"]
            sp_min = sp.get("min") or {}
            sp_max = sp.get("max") or {}
            w_min = "".join(str(x) for x in (sp_min.get("witness_order") or []))
            w_max = "".join(str(x) for x in (sp_max.get("witness_order") or []))
            parts.append(
                '<div class="alert alert-info">'
                f"<strong>Exact Shared Priority Bounds:</strong> [{_esc(_fmt_int(sp_min.get('correct')))}, {_esc(_fmt_int(sp_max.get('correct')))}] "
                f"(min witness: <code>{_esc(w_min)}</code>, max witness: <code>{_esc(w_max)}</code>)."
                "</div>"
            )

        near_ties = report.get("strict_near_ties") or {}
        if isinstance(near_ties, dict) and near_ties:
            nt_rows = "".join(
                f'<tr><td class="mono">{_esc(k)}</td>'
                f'<td class="num" data-val="{_num_attr(v)}">{_esc(_fmt_int(v))}</td>'
                f'<td class="num" data-val="{(_safe_int(v, 0) / rows_total * 100.0) if rows_total else 0.0:.4f}">'
                f'{((_safe_int(v, 0) / rows_total * 100.0) if rows_total else 0.0):.2f}%</td></tr>'
                for k, v in near_ties.items()
            )
            parts.append(
                '<section class="card" data-table-container>'
                '<div class="card-head"><h2>Strict Near-Tie Margins</h2>'
                f'<span class="card-sub">Untied rows with small top-2 score margin ({_esc(arith)})</span></div>'
                '<div class="table-wrap"><table><thead><tr>'
                '<th class="sortable">Margin Bucket<span class="sort-ind">↕</span></th>'
                '<th class="sortable num" data-sort-type="num">Rows<span class="sort-ind">↕</span></th>'
                '<th class="sortable num" data-sort-type="num">Share of Rows<span class="sort-ind">↕</span></th>'
                f"</tr></thead><tbody>{nt_rows}</tbody></table></div>"
                "</section>"
            )

        tie_sets = report.get("tie_sets") or {}
        if isinstance(tie_sets, dict) and tie_sets:
            ts_trs = []
            for tk, tc in tie_sets.items():
                tc_i = _safe_int(tc, 0)
                share = (tc_i / tied_rows * 100.0) if tied_rows else 0.0
                ts_trs.append(
                    f'<tr data-filter="tie" data-search="{_esc(tk)}">'
                    f'<td class="mono">{_esc(tk)}</td>'
                    f'<td class="num" data-val="{_num_attr(tc)}">{_esc(_fmt_int(tc))}</td>'
                    f'<td class="num" data-val="{share:.4f}">{share:.2f}%</td>'
                    "</tr>"
                )
            parts.append(
                '<section class="card" data-table-container>'
                '<div class="card-head"><h2>Tied Top-Label Sets</h2>'
                f'<span class="card-sub">{len(tie_sets):,} distinct tie set(s)</span></div>'
                '<div class="controls">'
                '<input type="search" class="search-input" data-table-search placeholder="Filter tie sets...">'
                '<span class="badge badge-neutral" data-table-count></span>'
                "</div>"
                '<div class="table-wrap"><table><thead><tr>'
                '<th class="sortable">Tie Set<span class="sort-ind">↕</span></th>'
                '<th class="sortable num" data-sort-type="num">Rows<span class="sort-ind">↕</span></th>'
                '<th class="sortable num" data-sort-type="num">Share of Ties<span class="sort-ind">↕</span></th>'
                f'</tr></thead><tbody>{"".join(ts_trs)}</tbody></table></div>'
                "</section>"
            )

        subj_macro = report.get("subject_macro")
        if isinstance(subj_macro, dict):
            hi_subjs = list(subj_macro.get("high_tie_subjects") or [])
            sm_parts = [
                f"{_esc(_fmt_int(subj_macro.get('subjects')))} subjects",
                f"First macro: {_esc(_fmt_float(subj_macro.get('first_macro_pct'), 4))}%",
                f"Last macro: {_esc(_fmt_float(subj_macro.get('last_macro_pct'), 4))}%",
            ]
            if "alt_macro_pct" in subj_macro:
                sm_parts.append(
                    f"Alt macro: {_esc(_fmt_float(subj_macro.get('alt_macro_pct'), 4))}% "
                    f"({_esc(_fmt_pp(subj_macro.get('alt_minus_first_pp'), 4))})"
                )
            sm_sub = " &middot; ".join(sm_parts)
            if hi_subjs:
                hs_trs = []
                for hs in hi_subjs:
                    tr_s = _safe_float(hs.get("tie_rate"), 0.0)
                    hs_trs.append(
                        f'<tr data-filter="high_tie" data-search="{_esc(hs.get("subject"))}">'
                        f'<td class="mono">{_esc(hs.get("subject"))}</td>'
                        f'<td class="num" data-val="{_num_attr(hs.get("ties"))}">{_esc(_fmt_int(hs.get("ties")))}</td>'
                        f'<td class="num" data-val="{_num_attr(hs.get("rows"))}">{_esc(_fmt_int(hs.get("rows")))}</td>'
                        f'<td class="num neg-text" data-val="{tr_s:.6f}">{_esc(_fmt_pct(hs.get("tie_rate"), 2))}</td>'
                        f'<td>{_status_badge("EXCESSIVE TIES")}</td>'
                        "</tr>"
                    )
                hs_body = (
                    '<div class="controls">'
                    '<input type="search" class="search-input" data-table-search placeholder="Filter subjects...">'
                    '<span class="badge badge-neutral" data-table-count></span>'
                    "</div>"
                    '<div class="table-wrap"><table><thead><tr>'
                    '<th class="sortable">Subject<span class="sort-ind">↕</span></th>'
                    '<th class="sortable num" data-sort-type="num">Tied Rows<span class="sort-ind">↕</span></th>'
                    '<th class="sortable num" data-sort-type="num">Total Rows<span class="sort-ind">↕</span></th>'
                    '<th class="sortable num" data-sort-type="num">Tie Rate<span class="sort-ind">↕</span></th>'
                    "<th>Status</th>"
                    f'</tr></thead><tbody>{"".join(hs_trs)}</tbody></table></div>'
                )
            else:
                hs_body = '<div class="empty-state">No subjects reached the excessive tie-rate threshold.</div>'
            parts.append(
                '<section class="card" data-table-container>'
                '<div class="card-head"><h2>Subject Macro &amp; High-Tie Subjects</h2>'
                f'<span class="card-sub">{sm_sub}</span></div>'
                f"{hs_body}"
                "</section>"
            )

    return _wrap_html_page(
        title=f"evalcheck ties — {verdict_word}",
        command="ties",
        body_html="\n".join(parts),
        payload=report,
    )


def render_html_report(command: str, report: dict[str, Any], *, label: str = "") -> str:
    """Dispatch HTML report rendering for any supported evalcheck command."""
    if command == "compare":
        return render_compare_html(report)
    if command == "omissions":
        return render_omissions_html(report)
    if command == "rollout":
        return render_rollout_html(report, source_label=label)
    if command == "stability":
        return render_stability_html(report, target_label=label)
    if command == "ties":
        return render_ties_html(report, source_label=label)
    if command in ("check", "audit"):
        return render_check_html(report, target_label=label)
    raise ValueError(f"unsupported HTML report command: {command!r}")


def write_html_report(target: Path, html_text: str) -> Path:
    """Atomically write an HTML report via temp-file + os.replace so repeated runs overwrite cleanly."""
    dest = Path(target)
    if dest.exists() and dest.is_dir():
        raise ValueError(f"--html-out path is a directory, not a file: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".evalcheck_html_", suffix=".tmp", dir=dest.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(html_text)
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return dest
