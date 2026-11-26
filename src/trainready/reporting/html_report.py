"""Self-contained offline static HTML report renderer."""

from __future__ import annotations

import html

from trainready.types import AuditReport, ComparisonCell


def _esc(val: object) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.2f}%"


def _fmt_num(val: int | float | None) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.2f}"
    return f"{val:,}"


def _render_comparison_table(cells: list[ComparisonCell], title: str) -> str:
    if not cells:
        return ""
    loss_mode = cells[0].loss_mode
    ret_label = (
        "Native-Mask Effective Target Retention"
        if loss_mode == "assistant"
        else "All-Token Causal Target Retention"
    )
    rows_html: list[str] = []
    for c in cells:
        tok_stats = (
            f"{_fmt_num(c.full_tokens_min)} / {_fmt_num(c.full_tokens_p50)} / "
            f"{_fmt_num(c.full_tokens_p95)} / {_fmt_num(c.full_tokens_max)}"
        )
        if c.retained_effective_targets is not None and c.original_effective_targets is not None:
            sup_counts = f" ({c.retained_effective_targets:,}/{c.original_effective_targets:,})"
        else:
            sup_counts = ""
        sup_cell = f"{_fmt_pct(c.supervision_retained_ratio)}{sup_counts}"
        any_cell = (
            f"{_fmt_pct(c.rows_retaining_any_targets_ratio)} "
            f"({c.rows_retaining_any_targets:,}/{c.rows_with_original_targets:,})"
        )
        all_cell = (
            f"{_fmt_pct(c.rows_retaining_all_targets_ratio)} "
            f"({c.rows_retaining_all_targets:,}/{c.rows_with_original_targets:,})"
        )
        rows_html.append(
            "<tr>"
            f"<td>{_esc(c.model_key)}</td>"
            f"<td>{c.max_length:,}</td>"
            f"<td>{_esc(c.coverage_tokenization)} / {_esc(c.coverage_targets)}</td>"
            f"<td>{c.tokenized_rows:,} / {c.valid_rows:,} "
            f"(unassessed: {c.unassessed_tokenization_rows:,})</td>"
            f"<td>{c.target_assessed_rows:,} / {c.valid_rows:,} "
            f"(unassessed: {c.unassessed_target_rows:,})</td>"
            f"<td>{tok_stats}</td>"
            f"<td>{c.truncated_rows:,} ({_fmt_pct(c.truncation_rate)})</td>"
            f"<td>{sup_cell}</td>"
            f"<td>{any_cell}</td>"
            f"<td>{all_cell}</td>"
            f"<td>{c.rows_partially_lost_target:,} / {c.rows_fully_lost_target:,}</td>"
            f"<td class='mono'>{_esc((c.tokenized_row_set_sha256 or '—')[:12])}</td>"
            f"<td class='mono'>{_esc((c.target_assessed_row_set_sha256 or '—')[:12])}</td>"
            "</tr>"
        )

    return f"""
    <section class="card">
      <h2>{_esc(title)}</h2>
      <p class="note">
        Metric column <strong>{_esc(ret_label)}</strong> reports retained causal target positions
        over target-assessed rows only; <strong>Unassessed is not zero</strong>. This measures
        structural target retention, not assistant-answer preservation or trainer parity.
      </p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Max Len</th>
              <th>Coverage (Tok / Tgt)</th>
              <th>Tokenized</th>
              <th>Target Assessed</th>
              <th>Full Tokens (min/p50/p95/max)</th>
              <th>Truncated</th>
              <th>{_esc(ret_label)}</th>
              <th>Rows Retaining Any Target</th>
              <th>Rows Retaining All Targets</th>
              <th>Partial / Full Loss Rows</th>
              <th>Tok Set SHA256</th>
              <th>Target Set SHA256</th>
            </tr>
          </thead>
          <tbody>
            {"".join(rows_html)}
          </tbody>
        </table>
      </div>
    </section>
    """


def render_audit_html(report: AuditReport) -> str:
    """Render an offline static HTML report with zero external network assets."""
    status_class = f"status-{report.status}"
    dataset_only_banner = (
        "<p class='banner'><strong>Dataset-Only Audit:</strong> No model tokenizer was configured. "
        "Model tokenization and target-retention checks were not requested.</p>"
        if report.scope == "dataset_only"
        else ""
    )

    cov_rows = "".join(
        f"<tr><td>{_esc(name)}</td>"
        f"<td><span class='badge cov-{_esc(val)}'>{_esc(val)}</span></td></tr>"
        for name, val in report.coverage.model_dump().items()
    )

    sev = report.issues.by_severity
    summary_counts_html = (
        f"Errors: <strong>{sev.get('ERROR', 0):,}</strong> | "
        f"Warnings: <strong>{sev.get('WARNING', 0):,}</strong> | "
        f"Info: <strong>{sev.get('INFO', 0):,}</strong> | "
        f"Examples omitted: <strong>{report.issues.examples_omitted:,}</strong>"
    )

    split_rows = []
    for sp_name, st in report.datasets.items():
        turns_cell = (
            f"{_fmt_num(st.turns.min)} / {_fmt_num(st.turns.mean)} / {_fmt_num(st.turns.max)}"
        )
        chars_cell = (
            f"{_fmt_num(st.content_chars.total)} "
            f"({_fmt_num(st.content_chars.min)} / {_fmt_num(st.content_chars.mean)} / "
            f"{_fmt_num(st.content_chars.max)})"
        )
        fmt_cell = ", ".join(f"{k}:{v:,}" for k, v in st.source_formats.items()) or "—"
        split_rows.append(
            "<tr>"
            f"<td>{_esc(sp_name)}</td>"
            f"<td>{st.rows:,}</td>"
            f"<td>{st.valid:,}</td>"
            f"<td>{st.invalid:,}</td>"
            f"<td>{st.blank_lines:,}</td>"
            f"<td>{_esc(fmt_cell)}</td>"
            f"<td>{turns_cell}</td>"
            f"<td>{chars_cell}</td>"
            f"<td>{st.exact_duplicate_rows:,}</td>"
            f"<td>{st.repeated_prompt_rows:,}</td>"
            "</tr>"
        )

    model_section = ""
    if report.models:
        m_rows = []
        for m in report.models:
            id_label = m.model_id if m.model_id is not None else f"{m.key} (local)"
            m_rows.append(
                "<tr>"
                f"<td>{_esc(m.key)}</td>"
                f"<td>{_esc(m.source_kind)}</td>"
                f"<td>{_esc(id_label)}</td>"
                f"<td>{_esc(m.status)}</td>"
                f"<td>{_esc(m.template_available)}</td>"
                f"<td>{_esc(m.native_assistant_mask_supported)}</td>"
                f"<td>{_fmt_num(m.declared_max_length)}</td>"
                f"<td class='mono'>{_esc((m.template_sha256 or '—')[:12])}</td>"
                f"<td class='mono'>{_esc((m.tokenizer_fingerprint or '—')[:12])}</td>"
                f"<td class='mono'>{_esc(m.failure_code or '—')}</td>"
                "</tr>"
            )
        model_section = f"""
        <section class="card">
          <h2>Configured Tokenizers</h2>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Key</th>
                  <th>Source</th>
                  <th>Model ID</th>
                  <th>Status</th>
                  <th>Template</th>
                  <th>Native Gen Block</th>
                  <th>Declared Max Len</th>
                  <th>Template SHA256</th>
                  <th>Fingerprint</th>
                  <th>Failure Code</th>
                </tr>
              </thead>
              <tbody>{"".join(m_rows)}</tbody>
            </table>
          </div>
        </section>
        """

    train_cells = [c for c in report.comparison if c.split == "train"]
    eval_cells = [c for c in report.comparison if c.split == "eval"]

    near_section = ""
    if report.near_summary is not None:
        ns = report.near_summary
        near_section = f"""
        <section class="card">
          <h2>Near-Duplicate &amp; Near-Leakage Summary</h2>
          <p class="note">
            Approximate lexical MinHash/LSH (num_perm={ns.num_perm}, seed={ns.seed},
            approximate={_esc(ns.approximate)}). May miss similar pairs even when completed.
          </p>
          <ul>
            <li>Threshold: {_esc(ns.threshold)}</li>
            <li>Eligible unique prompts: {ns.eligible_unique_prompts:,} |
              Indexed train prompts: {ns.indexed_train_prompts:,} |
              Assessed unique prompts: {ns.assessed_unique_prompts:,}</li>
            <li>Near-duplicate train rows: {ns.near_duplicate_pairs:,} |
              Near-leakage eval rows: {ns.near_leakage_pairs:,}</li>
            <li>Skipped short: {ns.skipped_short:,} | Skipped limits: {ns.skipped_limits:,} |
              Unassessed eval rows: {ns.unassessed_eval_rows:,} |
              Candidate queries capped: {ns.candidate_queries_capped:,}</li>
          </ul>
        </section>
        """

    rec_items = "".join(
        f"<li><strong class='mono'>{_esc(r.code)}</strong>: {_esc(r.message)}</li>"
        for r in report.recommendations
    )
    rec_section = (
        f"<section class='card'><h2>Recommendations</h2><ul>{rec_items}</ul></section>"
        if rec_items
        else "<section class='card'><h2>Recommendations</h2>"
        "<p class='note'>No issues triggered recommendations.</p></section>"
    )

    lim_items = "".join(f"<li>{_esc(lim)}</li>" for lim in report.limitations)
    lim_section = (
        f"<section class='card'><h2>Coverage &amp; Limitations</h2><ul>{lim_items}</ul></section>"
    )

    issue_rows = []
    for iss in report.issues.examples:
        row_lbl = f"{iss.row.split}:{iss.row.row}" if iss.row else "global"
        rel_lbl = f"{iss.related_row.split}:{iss.related_row.row}" if iss.related_row else "—"
        detail_str = ", ".join(f"{k}={v}" for k, v in iss.detail.items())
        issue_rows.append(
            "<tr>"
            f"<td><span class='sev-{_esc(iss.severity)}'>{_esc(iss.severity)}</span></td>"
            f"<td class='mono'>{_esc(iss.code)}</td>"
            f"<td>{_esc(iss.check)}</td>"
            f"<td>{_esc(row_lbl)}</td>"
            f"<td>{_esc(rel_lbl)}</td>"
            f"<td>{_esc(iss.model_key or '—')}</td>"
            f"<td>{_esc(iss.max_length if iss.max_length is not None else '—')}</td>"
            f"<td class='mono'>{_esc(detail_str)}</td>"
            "</tr>"
        )

    issue_body = (
        "".join(issue_rows) if issue_rows else "<tr><td colspan='8'>No issues recorded.</td></tr>"
    )
    total_issues = sum(sev.values())
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>TrainReady Preflight Report</title>
  <style>
    :root {{ --bg:#0f172a; --card:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --border:#334155; }}
    body {{
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background:var(--bg); color:var(--text); margin:0; padding:24px; line-height:1.5;
    }}
    .container {{ max-width:1240px; margin:0 auto; }}
    header {{
      display:flex; justify-content:space-between; align-items:center;
      flex-wrap:wrap; gap:12px; margin-bottom:20px;
    }}
    h1 {{ margin:0; font-size:1.6rem; }}
    h2 {{ margin-top:0; font-size:1.15rem; }}
    .card {{
      background:var(--card); border:1px solid var(--border);
      border-radius:10px; padding:16px 20px; margin-bottom:18px;
    }}
    .badge {{
      display:inline-block; padding:4px 10px; border-radius:999px;
      font-weight:600; font-size:0.85rem; text-transform:uppercase;
    }}
    .status-ready {{ background:#14532d; color:#bbf7d0; }}
    .status-review {{ background:#78350f; color:#fde68a; }}
    .status-incomplete {{ background:#1e3a8a; color:#bfdbfe; }}
    .status-not_ready {{ background:#7f1d1d; color:#fecaca; }}
    .sev-ERROR {{ color:#fca5a5; font-weight:700; }}
    .sev-WARNING {{ color:#fcd34d; font-weight:700; }}
    .sev-INFO {{ color:#93c5fd; font-weight:600; }}
    .banner {{
      background:#172554; border-left:4px solid #60a5fa; padding:10px 14px; border-radius:6px;
    }}
    .warn-box {{
      background:#27272a; border-left:4px solid #f59e0b;
      padding:10px 14px; border-radius:6px; margin-top:10px;
    }}
    .note {{ color:var(--muted); font-size:0.9rem; }}
    .table-wrap {{ overflow-x:auto; }}
    table {{ width:100%; border-collapse:collapse; font-size:0.88rem; }}
    th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }}
    th {{ color:var(--muted); font-weight:600; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:0.82rem; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>TrainReady Preflight Report</h1>
        <div class="note">
          Schema v{_esc(report.schema_version)} |
          TrainReady {_esc(report.trainready_version)} |
          Profile: {_esc(report.profile)} |
          Scope: {_esc(report.scope)}
        </div>
      </div>
      <span class="badge {status_class}">Status: {_esc(report.status)}</span>
    </header>

    <section class="card">
      {dataset_only_banner}
      <div class="warn-box">
        <strong>No model training performed</strong> |
        <strong>Unassessed is not zero</strong><br />
        packing={_esc(report.config.packing)}, padding={_esc(report.config.padding)},
        training_performed={_esc(report.training_performed)},
        semantic_supervision_verified={_esc(report.semantic_supervision_verified)},
        assistant_answer_preservation_verified={_esc(report.assistant_answer_preservation_verified)}.
      </div>
      <p class="note">{summary_counts_html}</p>
      <p class="note">Authoritative machine report: <code>report.json</code>.</p>
    </section>

    <section class="card">
      <h2>Check Coverage</h2>
      <table>
        <thead><tr><th>Check Family</th><th>Coverage</th></tr></thead>
        <tbody>{cov_rows}</tbody>
      </table>
    </section>

    <section class="card">
      <h2>Dataset Statistics</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Split</th><th>Rows</th><th>Valid</th><th>Invalid</th><th>Blank Lines</th>
              <th>Formats</th><th>Turns (min/mean/max)</th>
              <th>Content Chars (total, min/mean/max)</th>
              <th>Exact Dupes</th><th>Repeated Prompts</th>
            </tr>
          </thead>
          <tbody>{"".join(split_rows)}</tbody>
        </table>
      </div>
    </section>

    {near_section}
    {model_section}
    {_render_comparison_table(train_cells, "Comparison (Train Split)")}
    {_render_comparison_table(eval_cells, "Comparison (Eval Split)")}
    {rec_section}
    {lim_section}

    <section class="card">
      <h2>Issues ({total_issues:,} total; {report.issues.examples_omitted:,} omitted)</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Severity</th><th>Code</th><th>Check</th><th>Row</th>
              <th>Related</th><th>Model</th><th>Max Len</th><th>Detail</th>
            </tr>
          </thead>
          <tbody>{issue_body}</tbody>
        </table>
      </div>
    </section>
  </div>
</body>
</html>
"""
