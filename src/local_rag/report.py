"""Warm editorial HTML & inline SVG audit report for LM Studio Financial RAG Analyst."""

from __future__ import annotations

from html import escape
from pathlib import Path

from .engine import RAGAnswer


def render_rag_report_html(res: RAGAnswer, output_path: str | Path | None = None) -> str:
    """Render a standalone warm editorial RAG Q&A Citation Audit HTML report."""
    max_s = max([h.bm25_score for h in res.hits] + [1.0])
    svg_h = 44 + max(1, len(res.hits)) * 34 + 12
    bars = []
    for idx, h in enumerate(res.hits):
        y = 36 + idx * 34
        w = max(8.0, (h.bm25_score / max_s) * 480.0)
        bars.append(
            f'<text x="12" y="{y + 16}" font-size="11" font-weight="700" fill="#431407">{escape(h.chunk.chunk_id)}</text>'
            f'<rect x="255" y="{y + 3}" width="{w:.1f}" height="18" rx="5" fill="#c2410c" opacity="0.88"/>'
            f'<text x="{263 + w:.1f}" y="{y + 16}" font-size="11" fill="#7c2d12">BM25 {h.bm25_score:.2f}</text>'
        )
    svg = (
        f'<svg viewBox="0 0 860 {svg_h}" style="width:100%;height:auto;display:block;'
        f'background:#fffdf9;border:1px solid #f0dfd0;border-radius:12px;">'
        f'<text x="12" y="21" font-size="13" font-weight="700" fill="#7c2d12">Retrieved Evidence Relevance (Okapi BM25 Score)</text>'
        + "".join(bars)
        + "</svg>"
    )

    badge = (
        "<span style='padding:3px 10px;border-radius:999px;font-size:11px;font-weight:700;background:#dcfce7;color:#166534'>LM Studio Local AI Active</span>"
        if res.used_lm_studio
        else "<span style='padding:3px 10px;border-radius:999px;font-size:11px;font-weight:700;background:#fef3c7;color:#92400e'>Grounded Extractive Fallback</span>"
    )
    chunk_cards = "\n".join(
        f"<div style='padding:12px 14px;background:#fff7ed;border:1px solid #fed7aa;border-radius:10px;margin-bottom:10px'>"
        f"<div style='font-size:12px;font-weight:700;color:#9a3412;margin-bottom:4px'>[{escape(h.chunk.chunk_id)}] · BM25={h.bm25_score:.2f}</div>"
        f"<div style='font-size:13px;line-height:1.55;color:#3d2b1f'>{escape(h.chunk.text)}</div></div>"
        for h in res.hits
    )

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LM Studio Local Financial RAG Citation Report</title>
<style>
body{{margin:0;padding:28px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
background:linear-gradient(155deg,#fdfaf5 0%,#fff4e6 55%,#fae8d0 100%);color:#3d2b1f}}
.wrap{{max-width:960px;margin:0 auto}}.card{{background:#fffcf8;border:1px solid #efd8c2;border-radius:16px;
padding:20px 22px;margin-bottom:18px;box-shadow:0 8px 24px rgba(124,45,18,.06)}}
h1{{margin:0 0 6px;color:#7c2d12;font-size:25px}}.sub{{color:#785a46;font-size:14px;margin:0 0 12px}}
</style></head><body><div class="wrap">
<div class="card">
  <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
    <h1>LM Studio Local Financial &amp; Actuarial RAG Analyst</h1>{badge}
  </div>
  <p class="sub"><b>Query:</b> {escape(res.query)}</p>
  <div style="white-space:pre-wrap;line-height:1.65;font-size:14px;background:#fff7ed;border:1px solid #fed7aa;border-radius:12px;padding:14px 16px">{escape(res.answer)}</div>
</div>
<div class="card">{svg}</div>
<div class="card">
  <h2 style="margin:0 0 10px;font-size:16px;color:#7c2d12">Grounded Source Excerpts ({len(res.hits)} chunks)</h2>
  {chunk_cards}
</div></div></body></html>"""

    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html, encoding="utf-8")
    return html
