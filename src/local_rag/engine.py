"""Zero-dependency BM25 chunk retriever & LM Studio grounded financial/actuarial RAG engine."""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_LM_STUDIO_URL = "http://localhost:1234/v1"
_TOKEN_RE = re.compile(r"[a-zA-Z0-9%\.]+")


@dataclass(frozen=True)
class DocumentChunk:
    """Indexed paragraph/section chunk from a financial filing or actuarial report."""

    chunk_id: str
    source: str
    text: str


@dataclass(frozen=True)
class RetrievedHit:
    """BM25-ranked evidence chunk returned for a query."""

    chunk: DocumentChunk
    bm25_score: float


@dataclass(frozen=True)
class RAGAnswer:
    """Grounded Q&A result with retrieved citations and LM Studio / extractive answer."""

    query: str
    hits: list[RetrievedHit]
    answer: str
    used_lm_studio: bool
    model: str


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def chunk_document(source: str, text: str, max_words: int = 85, overlap_words: int = 15) -> list[DocumentChunk]:
    """Split raw filing/report text into overlapping citation-indexed chunks."""
    words = text.split()
    if not words:
        return []
    chunks: list[DocumentChunk] = []
    step = max(1, max_words - overlap_words)
    idx = 0
    cid = 1
    while idx < len(words):
        seg = " ".join(words[idx : idx + max_words])
        chunks.append(DocumentChunk(chunk_id=f"{source}#C{cid}", source=source, text=seg))
        cid += 1
        if idx + max_words >= len(words):
            break
        idx += step
    return chunks


class BM25Retriever:
    """Pure-Python Okapi BM25 retriever (zero numpy/faiss/chromadb dependencies)."""

    def __init__(self, chunks: Sequence[DocumentChunk], k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("chunks must not be empty.")
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._doc_tokens = [tokenize(c.text) for c in self.chunks]
        self._doc_tfs = [Counter(toks) for toks in self._doc_tokens]
        self._doc_lens = [len(toks) for toks in self._doc_tokens]
        self._avgdl = sum(self._doc_lens) / max(1, len(self._doc_lens))

        df: Counter[str] = Counter()
        for tf in self._doc_tfs:
            for term in tf:
                df[term] += 1
        n_docs = len(self.chunks)
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 3) -> list[RetrievedHit]:
        q_terms = tokenize(query)
        scored: list[RetrievedHit] = []
        for idx, chunk in enumerate(self.chunks):
            tf_map = self._doc_tfs[idx]
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_terms:
                if term not in tf_map:
                    continue
                f = tf_map[term]
                idf = self._idf.get(term, 0.0)
                num = f * (self.k1 + 1.0)
                den = f + self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-9)))
                score += idf * (num / den)
            if score > 0.0:
                scored.append(RetrievedHit(chunk=chunk, bm25_score=round(score, 4)))
        scored.sort(key=lambda h: -h.bm25_score)
        return scored[:top_k]


def load_corpus_directory(directory: str | Path) -> list[DocumentChunk]:
    """Read all .txt and .md filings/reports in a local folder into indexed chunks."""
    chunks: list[DocumentChunk] = []
    p = Path(directory)
    for fp in sorted(p.glob("*")):
        if fp.suffix.lower() in (".txt", ".md") and fp.is_file():
            chunks.extend(chunk_document(fp.name, fp.read_text(encoding="utf-8")))
    if not chunks:
        raise ValueError(f"No .txt or .md files found in {directory}.")
    return chunks


def build_sample_financial_corpus() -> list[DocumentChunk]:
    """Built-in realistic Canadian Life Insurer & Quant Desk excerpt corpus for offline demo."""
    docs = {
        "Manulife_2026_Risk_Excerpt.md": (
            "Capital and Solvency Highlights: As of Q4, the insurer maintained a strong OSFI LICAT total ratio "
            "of 137%, well above the 90% supervisory target, representing $23.4 billion of excess capital above "
            "regulatory minimums. Interest rate sensitivity analysis shows a parallel +50 bps rise in risk-free "
            "yields improves core net income by $180 million, whereas a -50 bps drop reduces surplus by $210 million "
            "due to long-duration life guarantee liabilities and IFRS 17 Contractual Service Margin (CSM) remeasurement."
        ),
        "IFRS17_Actuarial_Memo.md": (
            "IFRS 17 Reserve and CSM Rollforward: The Contractual Service Margin (CSM) balance reached $21.8 billion, "
            "driven by $1.9 billion in new business CSM across Asia and Canadian group benefits. Risk Adjustment (RA) "
            "for non-financial mortality and lapse risk is calibrated at the 85th percentile confidence level. "
            "A 2% adverse mortality shock increases fulfillment cash flows by $340 million, partially absorbed by CSM."
        ),
        "Quant_Risk_Committee_Minutes.md": (
            "Portfolio Hedging and VaR Limit Review: Equity market delta hedging covers 88% of variable annuity "
            "guaranteed minimum withdrawal benefit (GMWB) exposure using S&P 500 and S&P/TSX 60 index futures. "
            "Standalone 10-day 99% Market VaR stood at $145 million, comfortably below the Board limit of $220 million."
        ),
    }
    chunks: list[DocumentChunk] = []
    for name, body in docs.items():
        chunks.extend(chunk_document(name, body, max_words=60, overlap_words=10))
    return chunks


def ask_local_rag(
    query: str,
    retriever: BM25Retriever,
    top_k: int = 3,
    use_lm_studio: bool = False,
    lm_studio_url: str = DEFAULT_LM_STUDIO_URL,
    model: str = "local-model",
    timeout: float = 25.0,
) -> RAGAnswer:
    """Retrieve top-K grounded citations and synthesize answer via LM Studio (or extractive fallback)."""
    hits = retriever.search(query, top_k=top_k)
    if not hits:
        return RAGAnswer(
            query=query,
            hits=[],
            answer="No matching evidence found in the local corpus for this query.",
            used_lm_studio=False,
            model=model,
        )

    context = "\n\n".join(f"[{h.chunk.chunk_id}] {h.chunk.text}" for h in hits)
    if use_lm_studio:
        body = json.dumps({
            "model": model,
            "temperature": 0.1,
            "max_tokens": 320,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a strict Actuarial & Financial Filing RAG Analyst. Answer ONLY from the provided chunks and cite exact [chunk_id] tags. Add a 1-sentence Chinese summary.",
                },
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{lm_studio_url.rstrip('/')}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer lm-studio"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ans = data["choices"][0]["message"]["content"].strip()
            if ans:
                return RAGAnswer(query=query, hits=hits, answer=ans, used_lm_studio=True, model=model)
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError):
            pass

    # Deterministic grounded extractive summary fallback
    cited = " | ".join(f"[{h.chunk.chunk_id}] (BM25={h.bm25_score:.2f})" for h in hits)
    extractive = (
        f"[Grounded Extractive Fallback — start LM Studio at {lm_studio_url} for full generative synthesis]\n"
        f"Top cited sources: {cited}\n"
        f"Primary excerpt [{hits[0].chunk.chunk_id}]: {hits[0].chunk.text}"
    )
    return RAGAnswer(query=query, hits=hits, answer=extractive, used_lm_studio=False, model=model)
