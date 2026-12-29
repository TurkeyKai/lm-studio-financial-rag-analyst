"""Unit tests for LM Studio Local Financial RAG Analyst."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import urllib.error

from local_rag import (
    BM25Retriever,
    ask_local_rag,
    build_sample_financial_corpus,
    chunk_document,
    load_corpus_directory,
    render_rag_report_html,
)


class TestLocalFinancialRAG(unittest.TestCase):
    def test_chunk_document_overlapping_windows(self) -> None:
        text = " ".join(f"word{i}" for i in range(150))
        chunks = chunk_document("10K.txt", text, max_words=60, overlap_words=10)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].chunk_id, "10K.txt#C1")

    def test_bm25_ranks_licat_solvency_chunk_first(self) -> None:
        ret = BM25Retriever(build_sample_financial_corpus())
        hits = ret.search("OSFI LICAT solvency ratio excess capital", top_k=2)
        self.assertGreater(len(hits), 0)
        self.assertIn("Manulife", hits[0].chunk.source)
        self.assertGreater(hits[0].bm25_score, 0.0)

    def test_bm25_ranks_ifrs17_csm_chunk_first(self) -> None:
        ret = BM25Retriever(build_sample_financial_corpus())
        hits = ret.search("IFRS 17 Contractual Service Margin mortality shock", top_k=2)
        self.assertIn("IFRS17", hits[0].chunk.source)

    def test_load_corpus_directory_reads_local_txt_and_md_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "memo.md").write_text("Solvency II SCR capital ratio reached 215%.", encoding="utf-8")
            (Path(tmp) / "notes.txt").write_text("GMWB equity delta hedge covers 90% of risk.", encoding="utf-8")
            chunks = load_corpus_directory(tmp)
            self.assertEqual(len(chunks), 2)
            hits = BM25Retriever(chunks).search("Solvency SCR 215%")
            self.assertEqual(hits[0].chunk.source, "memo.md")

    def test_lm_studio_live_mock_and_offline_fallback(self) -> None:
        ret = BM25Retriever(build_sample_financial_corpus())
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            off = ask_local_rag("LICAT ratio", ret, use_lm_studio=True)
        self.assertFalse(off.used_lm_studio)
        self.assertIn("137%", off.answer)

        class _Resp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): return None

        payload = json.dumps({"choices": [{"message": {"content": "LICAT is 137% [Manulife_2026_Risk_Excerpt.md#C1]."}}]}).encode()
        with patch("urllib.request.urlopen", return_value=_Resp(payload)):
            live = ask_local_rag("LICAT ratio", ret, use_lm_studio=True, model="qwen2.5-7b-instruct")
        self.assertTrue(live.used_lm_studio)
        self.assertIn("137%", live.answer)

    def test_warm_svg_rag_citation_report_generation(self) -> None:
        ret = BM25Retriever(build_sample_financial_corpus())
        res = ask_local_rag("What is the 10-day 99% Market VaR limit?", ret)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rag.html"
            html = render_rag_report_html(res, out)
            self.assertTrue(out.exists())
            self.assertIn("<svg", html)
            self.assertIn("BM25", html)


if __name__ == "__main__":
    unittest.main()
