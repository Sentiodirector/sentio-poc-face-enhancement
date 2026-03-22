"""
report_generator.py  ← standalone module, imported by solution.py
Sentio Mind · Low-Resolution CCTV Face Enhancement

Generates a self-contained A/B HTML report for face enhancement results.
No CDN — all styles and images are embedded inline.
"""

from pathlib import Path


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _badge(label: str, ok: bool) -> str:
    color = "#22c55e" if ok else "#ef4444"
    return (
        f'<span style="background:{color};color:#fff;padding:2px 8px;'
        f'border-radius:99px;font-size:11px;font-weight:600">{label}</span>'
    )


def _delta(before: float, after: float) -> str:
    diff = after - before
    sign = "+" if diff >= 0 else ""
    color = "#22c55e" if diff >= 0 else "#ef4444"
    return f'<span style="color:{color};font-weight:600">{sign}{diff:.1f}</span>'


def _row(r: dict) -> str:
    match_before_badge = _badge("✓ Match" if r["match_before"] else "✗ No Match", r["match_before"])
    match_after_badge  = _badge("✓ Match" if r["match_after"]  else "✗ No Match", r["match_after"])
    identity_cell = (
        f'<span style="font-size:11px;color:#94a3b8">ID: {r["matched_identity"]}</span>'
        if r["matched_identity"] else ""
    )
    ssim_color = "#22c55e" if r["ssim_improvement"] >= 0.7 else "#f59e0b"

    return f"""
    <tr>
      <td style="padding:12px 10px;border-bottom:1px solid #1e293b;color:#94a3b8;font-size:12px;vertical-align:middle">
        {r['filename']}
        <div style="margin-top:4px;color:#475569;font-size:11px">
          {r['original_size_px'][1]}×{r['original_size_px'][0]}px
          → {r['enhanced_size_px'][1]}×{r['enhanced_size_px'][0]}px
        </div>
      </td>

      <td style="padding:12px 10px;border-bottom:1px solid #1e293b;text-align:center;vertical-align:middle">
        <img src="data:image/jpeg;base64,{r['raw_b64']}"
             style="width:100px;height:100px;object-fit:cover;border-radius:8px;border:2px solid #334155" />
      </td>

      <td style="padding:12px 10px;border-bottom:1px solid #1e293b;text-align:center;vertical-align:middle">
        <img src="data:image/jpeg;base64,{r['enhanced_b64']}"
             style="width:100px;height:100px;object-fit:cover;border-radius:8px;border:2px solid #6366f1" />
      </td>

      <td style="padding:12px 10px;border-bottom:1px solid #1e293b;text-align:center;vertical-align:middle;font-size:13px">
        <div style="color:#94a3b8">{r['sharpness_before']:.1f}</div>
        <div style="color:#e2e8f0;margin:2px 0">↓</div>
        <div style="color:#e2e8f0;font-weight:600">{r['sharpness_after']:.1f}</div>
        <div style="margin-top:4px">{_delta(r['sharpness_before'], r['sharpness_after'])}</div>
      </td>

      <td style="padding:12px 10px;border-bottom:1px solid #1e293b;text-align:center;vertical-align:middle;font-size:13px">
        <span style="color:{ssim_color};font-weight:700">{r['ssim_improvement']:.4f}</span>
      </td>

      <td style="padding:12px 10px;border-bottom:1px solid #1e293b;text-align:center;vertical-align:middle">
        <div>{match_before_badge}</div>
        <div style="margin-top:6px">{match_after_badge}</div>
        <div style="margin-top:4px">{identity_cell}</div>
      </td>
    </tr>"""


# ---------------------------------------------------------------------------
# PUBLIC API
# ---------------------------------------------------------------------------

def generate_ab_report(results: list, output_path: Path) -> None:
    """
    Write a self-contained HTML A/B comparison report.

    Parameters
    ----------
    results     : list of per-face dicts produced by the main pipeline.
                  Each dict must contain the keys used in solution.py results.append(…).
    output_path : destination .html file path.
    """
    if not results:
        output_path.write_text("<html><body><p>No results to display.</p></body></html>")
        return

    n = len(results)
    acc_before = round(sum(r["match_before"] for r in results) / n * 100, 1)
    acc_after  = round(sum(r["match_after"]  for r in results) / n * 100, 1)
    avg_sharp_b = sum(r["sharpness_before"] for r in results) / n
    avg_sharp_a = sum(r["sharpness_after"]  for r in results) / n

    rows_html = "\n".join(_row(r) for r in results)

    def _stat(label, value, sub=""):
        return f"""
        <div style="background:#1e293b;border-radius:12px;padding:20px 28px;min-width:160px;flex:1">
          <div style="color:#94a3b8;font-size:12px;text-transform:uppercase;letter-spacing:.08em">{label}</div>
          <div style="color:#e2e8f0;font-size:28px;font-weight:700;margin-top:6px">{value}</div>
          {f'<div style="color:#64748b;font-size:12px;margin-top:4px">{sub}</div>' if sub else ""}
        </div>"""

    acc_delta   = round(acc_after  - acc_before,  1)
    sharp_delta = round(avg_sharp_a - avg_sharp_b, 2)
    acc_color   = "#22c55e" if acc_delta >= 0 else "#ef4444"
    sh_color    = "#22c55e" if sharp_delta >= 0 else "#ef4444"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sentio Mind · Face Enhancement Report</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0f172a;
      color: #e2e8f0;
      min-height: 100vh;
      padding: 40px 24px;
    }}
    h1 {{ font-size: 22px; font-weight: 700; letter-spacing: -.01em; }}
    h2 {{ font-size: 14px; font-weight: 600; text-transform: uppercase;
          letter-spacing: .08em; color: #64748b; margin-bottom: 16px; }}
    table {{ width: 100%; border-collapse: collapse; }}
    thead th {{
      background: #1e293b;
      padding: 12px 10px;
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: .07em;
      color: #64748b;
      text-align: center;
    }}
    thead th:first-child {{ text-align: left; }}
    tbody tr:hover {{ background: rgba(99,102,241,.06); }}
  </style>
</head>
<body>

<div style="max-width:1100px;margin:0 auto">

  <!-- Header -->
  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:32px;flex-wrap:wrap;gap:12px">
    <div>
      <h1>Sentio Mind · Face Enhancement Report</h1>
      <p style="color:#64748b;font-size:13px;margin-top:4px">
        Pipeline: Denoise → CLAHE → Multi-step Upscale → Zone Sharpen
      </p>
    </div>
    <div style="background:#1e293b;padding:8px 16px;border-radius:8px;font-size:12px;color:#94a3b8">
      {n} face{"s" if n != 1 else ""} processed
    </div>
  </div>

  <!-- Summary stats -->
  <h2>Summary</h2>
  <div style="display:flex;gap:14px;flex-wrap:wrap;margin-bottom:40px">
    {_stat("Recognition Before", f"{acc_before}%")}
    {_stat("Recognition After",  f"{acc_after}%",
           f'<span style="color:{acc_color}">{"+" if acc_delta>=0 else ""}{acc_delta}%</span> improvement')}
    {_stat("Avg Sharpness Before", f"{avg_sharp_b:.1f}")}
    {_stat("Avg Sharpness After",  f"{avg_sharp_a:.1f}",
           f'<span style="color:{sh_color}">{"+" if sharp_delta>=0 else ""}{sharp_delta}</span> gain')}
  </div>

  <!-- Per-face grid -->
  <h2>Per-face results</h2>
  <div style="overflow-x:auto;border-radius:12px;border:1px solid #1e293b">
    <table>
      <thead>
        <tr>
          <th style="text-align:left">File / Size</th>
          <th>Original</th>
          <th>Enhanced</th>
          <th>Sharpness</th>
          <th>SSIM</th>
          <th>Identity Match</th>
        </tr>
      </thead>
      <tbody>
        {rows_html}
      </tbody>
    </table>
  </div>

  <p style="margin-top:24px;color:#334155;font-size:11px;text-align:center">
    Generated by Sentio Mind enhancement pipeline · All images embedded as base64
  </p>

</div>
</body>
</html>"""

    output_path.write_text(html, encoding="utf-8")
    print(f"  Report written → {output_path}")