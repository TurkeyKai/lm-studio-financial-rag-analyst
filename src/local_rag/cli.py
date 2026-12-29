"""CLI entrypoint for LM Studio Local Financial RAG Analyst."""

from __future__ import annotations

import argparse
from typing import Sequence

from .engine import (
    DEFAULT_LM_STUDIO_URL,
    BM25Retriever,
    ask_local_rag,
    build_sample_financial_corpus,
    load_corpus_directory,
)
from .report import render_rag_report_html


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="local-fin-rag",
        description="Zero-dependency Local BM25 Financial/Actuarial RAG + LM Studio Analyst.",
    )
    parser.add_argument("--docs-dir", default=None, help="Directory of local .txt/.md financial filings or actuarial reports")
    parser.add_argument("--query", default="What is the LICAT solvency ratio and interest rate sensitivity?", help="Analyst question")
    parser.add_argument("--top-k", type=int, default=3, help="Number of cited chunks to retrieve")
    parser.add_argument("--lm-studio", action="store_true", help="Call local LM Studio server for generative synthesis")
    parser.add_argument("--lm-studio-url", default=DEFAULT_LM_STUDIO_URL, help="LM Studio base URL")
    parser.add_argument("--model", default="local-model", help="Loaded LM Studio model ID")
    parser.add_argument("--report", default=None, help="Output path for warm editorial HTML citation report")
    args = parser.parse_args(argv)

    chunks = load_corpus_directory(args.docs_dir) if args.docs_dir else build_sample_financial_corpus()
    retriever = BM25Retriever(chunks)
    res = ask_local_rag(
        args.query,
        retriever,
        top_k=args.top_k,
        use_lm_studio=args.lm_studio,
        lm_studio_url=args.lm_studio_url,
        model=args.model,
    )
    print(f"=== Local Financial RAG ({len(chunks)} indexed chunks, live_lm_studio={res.used_lm_studio}) ===")
    print(res.answer)
    if args.report:
        render_rag_report_html(res, args.report)
        print(f"Saved HTML report to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
