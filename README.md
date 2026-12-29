# LM Studio Local Financial Filing & Actuarial Report RAG Analyst

[![CI](https://github.com/TurkeyKai/lm-studio-financial-rag-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/TurkeyKai/lm-studio-financial-rag-analyst/actions/workflows/ci.yml)
[![LM Studio Local](https://img.shields.io/badge/LM%20Studio-localhost%3A1234-c2410c.svg)](src/local_rag/engine.py)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero%20(BM25%20Stdlib)-15803d.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

> **100% Private Local RAG for 10-K Filings, Earnings Transcripts & IFRS 17 Actuarial Reports (English + 中文详解)**  
> Zero vector database, zero cloud API keys, zero `pip install`: combines a pure-Python **Okapi BM25 overlapping-chunk retriever** with your local **LM Studio (`http://localhost:1234/v1`)** model to answer questions strictly from local `.txt`/`.md` financial & actuarial documents with exact `[source#C#]` citations and warm editorial HTML audit reports.  
> 零向量库、零第三方依赖、数据 100% 本地私密：纯 Python 实现 **Okapi BM25 文本分块检索器**，直连你 Mac 上的 **LM Studio 本地大模型**，针对财报 10-K、电话会纪要、IFRS 17 精算报告进行**防幻觉带精确引用编号 `[source#C#]` 的本地 RAG 问答**，并生成暖色调引用审计报告。

---

## 1. Step-by-Step LM Studio Setup on Mac/PC | 本地 LM Studio 搭建步骤

1. **Step 1 — Start LM Studio Local Server**:  
   Open **LM Studio** → load `Qwen2.5-7B-Instruct`, `DeepSeek-R1-Distill`, or `Llama-3.1-8B` → open **Developer / Local Server** → click **Start Server** (`http://localhost:1234/v1`).
2. **Step 2 — Ask Questions Over Built-in Insurer / IFRS 17 Corpus (内置精算/财报语料演示)**:
   ```bash
   PYTHONPATH=src python3 -m local_rag \
     --query "What is the OSFI LICAT ratio and how does a -50 bps rate drop impact surplus?" \
     --lm-studio --report docs/sample_rag_report.html
   ```
3. **Step 3 — Point to Your Own Folder of Local Filings / Course Notes (挂载你自己的财报/笔记文件夹)**:
   ```bash
   PYTHONPATH=src python3 -m local_rag \
     --docs-dir /path/to/my_10k_and_actuarial_notes \
     --query "Summarize mortality shock impact on CSM" \
     --lm-studio --model local-model --report docs/my_rag_audit.html
   ```

---

## 2. How Zero-Dependency Local RAG Works | 原理拆解
1. **Overlapping Chunking (`chunk_document`)**: Splits long documents into 85-word chunks with 15-word overlap so sentences spanning boundaries aren't cut in half.
2. **Okapi BM25 Ranking (`BM25Retriever`)**: Scores every chunk by exact term frequency saturation ($k_1 = 1.5$), document length normalization ($b = 0.75$), and inverse document frequency (IDF) — exceptionally strong for exact financial numbers, tickers, and regulatory acronyms (`LICAT`, `IFRS 17`, `CSM`, `VaR`).
3. **Grounded Prompting + Offline Fallback**: Instructs LM Studio (`temperature = 0.1`) to cite exact `[chunk_id]` tags and refuse unsupported guesses; falls back to grounded extractive citations when offline.

---

## 3. Run Unit Tests (`6/6`)
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
