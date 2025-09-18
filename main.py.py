#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
finalstraw.py — Multi‑Modal RAG vs REALM (robust, Windows‑friendly)

What this script does
---------------------
1) Loads THREE inputs (change the Windows paths below):
   - PDF  : job description (extracts text; no OCR needed)
   - Image: optional OCR via Tesseract (skipped gracefully if not installed)
   - Text : plain .txt document

2) Builds passages (chunked text) with source tags.

3) Implements two retrievers and answerers:
   - RAG  : classic embedding + FAISS (or numpy fallback) retrieval + FLAN‑T5
   - REALM: "REALM‑style" neural relevance scorer (MLP on [q, d, |q-d|, q*d]) + FLAN‑T5
     (kept lightweight and dimension‑safe; no attention to avoid shape bugs)

4) Evaluates both systems on a small set of domain questions and prints a
   comparison report showing which one performs better on this dataset.

Dependencies (suggested stable set)
-----------------------------------
> pip install --upgrade pip
> pip install numpy==1.26.4 protobuf==3.20.*
> pip install torch>=2.1.0 transformers sentence-transformers faiss-cpu pdfminer.six pillow pytesseract

Notes
-----
- FAISS is optional; if not available, code falls back to numpy cosine search.
- Tesseract OCR is optional; if not installed, image text is skipped with a note.
  Windows installer: https://github.com/tesseract-ocr/tesseract
- Works on CPU by default. Set CUDA by installing a CUDA‑enabled PyTorch.

Edit just the PATHS block below to your local files and run:
> python finalstraw.py
"""

from __future__ import annotations
import os
import re
import math
import time
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import requests
from bs4 import BeautifulSoup

# --- Third‑party ---
import numpy as np

try:
    import faiss  # type: ignore
    FAISS_OK = True
except Exception:
    FAISS_OK = False

from sentence_transformers import SentenceTransformer
from transformers import pipeline

# PDF
from pdfminer.high_level import extract_text as pdf_extract_text

# Image OCR (optional)
try:
    from PIL import Image
    import pytesseract
    from shutil import which
    TESSERACT_OK = which("tesseract") is not None
except Exception:
    Image = None
    pytesseract = None
    TESSERACT_OK = False

# =========================
#        CONFIG
# =========================
EMB_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # 384‑dim
GEN_MODEL_NAME = "google/flan-t5-base"
MAX_PASSAGE_CHARS = 900
PASSAGE_OVERLAP = 120
TOP_K = 4
SEED = 42

# --- EDIT THESE PATHS (raw strings for Windows backslashes) ---
PDF_PATH   = r"Software Developer JD.pdf"
IMAGE_PATH = r"hallucination.png"
TEXT_PATH  = r"Ucchi Pillayar Temple.txt"
URL_INPUT  = "https://www.geeksforgeeks.org/artificial-intelligence/difference-between-machine-learning-and-artificial-intelligence/"


np.random.seed(SEED)

# =========================
#   UTILITIES
# =========================

def clean_text(t: str) -> str:
    t = t.replace("\x00", " ")
    t = re.sub(r"[ \t\u200b\u200c\u200d\ufeff]+", " ", t)
    t = re.sub(r"\n\s*\n\s*\n+", "\n\n", t)
    return t.strip()


def chunk_text(text: str, max_chars: int = MAX_PASSAGE_CHARS, overlap: int = PASSAGE_OVERLAP) -> List[str]:
    text = clean_text(text)
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        # try to split at a sentence boundary
        window = text[start:end]
        dot = window.rfind(". ")
        if dot > max_chars * 0.6:
            cut = start + dot + 1
        else:
            cut = end
        chunks.append(text[start:cut].strip())
        if cut >= len(text):
            break
        start = max(0, cut - overlap)
    return [c for c in chunks if len(c) > 30]


# =========================
#   LOAD SOURCES
# =========================

def load_pdf_text(path: str | Path) -> str:
    p = Path(path)
    if not p.exists():
        print(f"❌ PDF not found: {p}")
        return ""
    try:
        txt = pdf_extract_text(str(p))
        return clean_text(txt)
    except Exception as e:
        print(f"❌ Failed to read PDF: {p} — {e}")
        return ""


def load_image_text(path: str | Path) -> str:
    p = Path(path)
    if not p.exists():
        print(f"❌ Image not found: {p}")
        return ""
    if not (Image and pytesseract and TESSERACT_OK):
        print("ℹ️  Skipping image OCR (Tesseract not installed or PIL missing).")
        return ""
    try:
        img = Image.open(p)
        txt = pytesseract.image_to_string(img)
        return clean_text(txt)
    except Exception as e:
        print(f"❌ OCR failed for {p}: {e}")
        return ""


def load_text_file(path: str | Path) -> str:
    p = Path(path)
    if not p.exists():
        print(f"❌ Text file not found: {p}")
        return ""
    try:
        return clean_text(Path(p).read_text(encoding='utf-8', errors='ignore'))
    except Exception as e:
        print(f"❌ Failed to read text file: {p} — {e}")
        return ""
    

def load_url_content(url, chunk_size=200):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, "html.parser")
        text = soup.get_text(separator=" ", strip=True)
        
        chunks = []
        for i in range(0, len(text), chunk_size):
            chunk = text[i:i+chunk_size]
            chunks.append({"source": "url", "text": chunk})
        
        print(f"🌐 Processed URL: {url} — {len(chunks)} passages extracted")
        return chunks
    except Exception as e:
        print(f"❌ Failed to process URL {url}: {e}")
        return []



@dataclass
class Passage:
    id: int
    text: str
    source: str  # 'pdf' | 'image' | 'text'


def build_passages() -> List[Passage]:
    print("\n📁 Processing Multi‑Modal Documents...")
    passages: List[Passage] = []
    pid = 0

    pdf_txt = load_pdf_text(PDF_PATH)
    if pdf_txt:
        pdf_chunks = chunk_text(pdf_txt)
        for ch in pdf_chunks:
            passages.append(Passage(pid, ch, 'pdf'))
            pid += 1
        print(f"📄 PDF: {len(pdf_chunks)} passages")
    else:
        print("📄 PDF: 0 passages")

    img_txt = load_image_text(IMAGE_PATH)
    if img_txt:
        img_chunks = chunk_text(img_txt)
        for ch in img_chunks:
            passages.append(Passage(pid, ch, 'image'))
            pid += 1
        print(f"🖼️  Image OCR: {len(img_chunks)} passages")
    else:
        print("🖼️  Image OCR: 0 passages")

    doc_txt = load_text_file(TEXT_PATH)
    if doc_txt:
        doc_chunks = chunk_text(doc_txt)
        for ch in doc_chunks:
            passages.append(Passage(pid, ch, 'text'))
            pid += 1
        print(f"📝 Text: {len(doc_chunks)} passages")
    else:
        print("📝 Text: 0 passages")

    print(f"🎯 Total passages: {len(passages)}")

        # URL content
    if URL_INPUT:
        url_chunks = load_url_content(URL_INPUT, chunk_size=MAX_PASSAGE_CHARS)
        for ch in url_chunks:
            passages.append(Passage(pid, ch["text"], 'url'))
            pid += 1
        print(f"🌐 URL: {len(url_chunks)} passages")
    else:
        print("🌐 URL: 0 passages")

    print(f"🎯 Total passages: {len(passages)}")
    return passages


# =========================
#   EMBEDDINGS & INDEX
# =========================

class EmbeddingIndex:
    def __init__(self, passages: List[Passage], model_name: str = EMB_MODEL_NAME):
        self.passages = passages
        self.texts = [p.text for p in passages]
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.emb = None  # np.ndarray [N, dim]
        self.index = None

    def build(self):
        print("\n🔧 Building embedding index…")
        self.emb = self.model.encode(self.texts, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)
        if FAISS_OK:
            self.index = faiss.IndexFlatIP(self.dim)
            self.index.add(self.emb.astype('float32'))
            print(f"🔍 FAISS index ready: {len(self.passages)} vectors, dim={self.dim}")
        else:
            print("ℹ️  FAISS not available — using numpy cosine search.")

    def search(self, query: str, top_k: int = TOP_K) -> List[Tuple[int, float]]:
        q = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        if FAISS_OK and self.index is not None:
            scores, ids = self.index.search(q.astype('float32'), min(top_k, len(self.passages)))
            return list(zip(ids[0].tolist(), scores[0].tolist()))
        # numpy fallback (cosine with normalized vectors => dot product)
        sims = (self.emb @ q[0])  # [N]
        idx = np.argsort(-sims)[:min(top_k, len(self.passages))]
        return [(int(i), float(sims[i])) for i in idx]


# =========================
#   RAG RETRIEVER & SYSTEM
# =========================

class RAGRetriever:
    def __init__(self, emb_index: EmbeddingIndex):
        self.idx = emb_index

    def retrieve(self, query: str, k: int = TOP_K) -> List[Tuple[Passage, float]]:
        base = self.idx.search(query, k * 2)
        # simple term overlap rerank
        q_terms = set([w for w in re.findall(r"\b\w+\b", query.lower()) if len(w) > 2])
        rescored: List[Tuple[int, float]] = []
        N = len(self.idx.passages)
        for pid, score in base:
            text = self.idx.passages[pid].text.lower()
            text_terms = set(re.findall(r"\b\w+\b", text))
            overlap = len(q_terms & text_terms) / (len(q_terms) or 1)
            position_penalty = 0.02 * (pid / (N or 1))
            final = 0.7 * score + 0.25 * overlap - position_penalty
            rescored.append((pid, final))
        rescored.sort(key=lambda x: x[1], reverse=True)
        top = rescored[:k]
        return [(self.idx.passages[pid], float(sc)) for pid, sc in top]


class RAGSystem:
    def __init__(self, retriever: RAGRetriever, gen_model: str = GEN_MODEL_NAME):
        self.retriever = retriever
        self.generator = pipeline(
            "text2text-generation",
            model=gen_model,
            tokenizer=gen_model,
            device=-1,
        )

    @staticmethod
    def _prompt(question: str, contexts: List[str]) -> str:
        ctx = "\n\n".join(contexts)[:1200]
        return (
            "You are a helpful assistant. Answer the question using the CONTEXT only.\n"
            "If the answer is not in the context, say 'I am not sure from the provided documents.'\n\n"
            f"CONTEXT:\n{ctx}\n\nQUESTION: {question}\nANSWER:"
        )

    def answer(self, question: str, k: int = TOP_K) -> Tuple[str, List[Tuple[Passage, float]]]:
        hits = self.retriever.retrieve(question, k)
        contexts = [p.text for p, _ in hits]
        prompt = self._prompt(question, contexts)
        out = self.generator(prompt, max_new_tokens=150, do_sample=False)[0]["generated_text"].strip()
        # Post‑trim if model echoes prompt
        if "ANSWER:" in out:
            out = out.split("ANSWER:")[-1].strip()
        return out, hits


# =========================
#   REALM‑STYLE RETRIEVER
# =========================

class REALMRetriever:
    """REALM‑style neural relevance using an MLP over [q, d, |q-d|, q*d].
    Dimension‑safe and fast on CPU. Trains zero params (uses fixed features),
    but the MLP is learnable if you ever add fine‑tuning later.
    """

    def __init__(self, emb_index: EmbeddingIndex, hidden: int = 384):
        self.idx = emb_index
        self.hidden = hidden
        self.dim = self.idx.dim  # 384 for MiniLM‑L6‑v2
        # Build a small MLP; input = 4*dim
        import torch
        import torch.nn as nn
        self.torch = __import__('torch')
        self.nn = nn
        self.model = nn.Sequential(
            nn.Linear(4 * self.dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )
        self.model.eval()

    def _features(self, q: np.ndarray, d: np.ndarray) -> np.ndarray:
        # q,d are L2‑normalized
        concat = np.concatenate([q, d, np.abs(q - d), q * d], axis=-1)
        return concat  # [4*dim]

    def retrieve(self, query: str, k: int = TOP_K) -> List[Tuple[Passage, float]]:
        # Base: take top 2k by cosine
        base = self.idx.search(query, k * 8)
        q = self.idx.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]  # [dim]
        feats = []
        ids = []
        for pid, _score in base:
            d = self.idx.emb[pid]
            feats.append(self._features(q, d))
            ids.append(pid)
        if not feats:
            return []
        X = np.stack(feats, axis=0)  # [M, 4*dim]
        import torch
        with torch.no_grad():
            x = torch.from_numpy(X.astype('float32'))
            probs = self.model(x).squeeze(-1).numpy()  # [M]
        order = np.argsort(-probs)
        top_ids = [ids[i] for i in order[:k]]
        return [(self.idx.passages[pid], float(probs[order[i]])) for i, pid in enumerate(top_ids)]


class REALMSystem:
    def __init__(self, retriever: REALMRetriever, gen_model: str = GEN_MODEL_NAME):
        self.retriever = retriever
        self.generator = pipeline(
            "text2text-generation",
            model=gen_model,
            tokenizer=gen_model,
            device=-1,
        )

    @staticmethod
    def _prompt(question: str, contexts: List[str]) -> str:
        ctx = "\n\n".join(contexts)[:1200]
        return (
            "Use the NEURAL‑retrieved knowledge to answer. Be concise, cite source types (PDF/Text/Image).\n"
            "If unknown, say you don't know from the provided docs.\n\n"
            f"RETRIEVED:\n{ctx}\n\nQUESTION: {question}\nANSWER:"
        )

    def answer(self, question: str, k: int = TOP_K) -> Tuple[str, List[Tuple[Passage, float]]]:
        hits = self.retriever.retrieve(question, k)
        contexts = [f"[{p.source.upper()}] {p.text}" for p, _ in hits]
        prompt = self._prompt(question, contexts)
        out = self.generator(prompt, max_new_tokens=150, do_sample=False)[0]["generated_text"].strip()
        if "ANSWER:" in out:
            out = out.split("ANSWER:")[-1].strip()
        return out, hits


# =========================
#   EVALUATION
# =========================

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    num = float(np.dot(a, b))
    den = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    return num / den


def info_richness(text: str) -> float:
    words = re.findall(r"\b\w+\b", text.lower())
    stop = {"the","is","at","which","on","a","an","and","or","but","in","with","to","for","of","as","by"}
    if not words:
        return 0.0
    meaningful = [w for w in words if w not in stop]
    return len(meaningful) / max(len(words), 1)


@dataclass
class EvalResult:
    question: str
    rag_answer: str
    realm_answer: str
    rag_score: float
    realm_score: float
    rag_time: float
    realm_time: float
    winner: str


class Comparator:
    def __init__(self, emb_model: SentenceTransformer):
        self.emb_model = emb_model
        self.results: List[EvalResult] = []

    def evaluate(self, q: str, rag_ans: str, realm_ans: str, rag_t: float, realm_t: float) -> EvalResult:
        qv = self.emb_model.encode([q], convert_to_numpy=True, normalize_embeddings=True)[0]
        rv = self.emb_model.encode([rag_ans], convert_to_numpy=True, normalize_embeddings=True)[0]
        lv = self.emb_model.encode([realm_ans], convert_to_numpy=True, normalize_embeddings=True)[0]
        rag_rel = cosine(qv, rv)
        realm_rel = cosine(qv, lv)
        rag_overall = 0.6 * rag_rel + 0.4 * info_richness(rag_ans)
        realm_overall = 0.6 * realm_rel + 0.4 * info_richness(realm_ans)
        if rag_overall > realm_overall + 0.03:
            winner = "RAG"
        elif realm_overall > rag_overall + 0.03:
            winner = "REALM"
        else:
            winner = "Tie"
        res = EvalResult(q, rag_ans, realm_ans, rag_overall, realm_overall, rag_t, realm_t, winner)
        self.results.append(res)
        return res

    def report(self) -> str:
        if not self.results:
            return "No evaluations run."
        rag_w = sum(1 for r in self.results if r.winner == 'RAG')
        rlm_w = sum(1 for r in self.results if r.winner == 'REALM')
        ties = sum(1 for r in self.results if r.winner == 'Tie')
        avg = lambda k: float(np.mean([getattr(r, k) for r in self.results]))
        rep = [
            "\n╔══════════════════════════════════════════════════════════════╗",
            "║                RAG vs REALM — COMPARISON REPORT            ║",
            "╠══════════════════════════════════════════════════════════════╣",
            f"║ Questions evaluated: {len(self.results):>3}                                   ║",
            "╚══════════════════════════════════════════════════════════════╝\n",
            f"RAG wins : {rag_w}\nREALM wins: {rlm_w}\nTies     : {ties}\n",
            "Averages:\n" +
            f"  RAG   — score {avg('rag_score'):.3f}, time {avg('rag_time'):.2f}s\n" +
            f"  REALM — score {avg('realm_score'):.3f}, time {avg('realm_time'):.2f}s\n",
        ]
        if rag_w > rlm_w:
            rep.append("✅ WINNER: RAG on this dataset\n")
        elif rlm_w > rag_w:
            rep.append("🚀 WINNER: REALM on this dataset\n")
        else:
            rep.append("⚖️  RESULT: Tie overall on this dataset\n")
        return "\n".join(rep)


# =========================
#   MAIN
# =========================

def main():
    print("\n🚀 Multi-Modal RAG vs REALM — Interactive Mode")
    passages = build_passages()
    if not passages:
        print("❌ No passages available. Check your file paths.")
        return

    # Build embedding index
    emb_index = EmbeddingIndex(passages)
    emb_index.build()

    # Systems
    rag_sys = RAGSystem(RAGRetriever(emb_index))
    realm_sys = REALMSystem(REALMRetriever(emb_index))

    comparator = Comparator(emb_index.model)

    print("\n✅ Ready! Type 'exit' anytime to quit.")
    while True:
        src_choice = input("\nEnter source to query (pdf/image/text/url/all): ").strip().lower()
        if src_choice == "exit":
            break
        if src_choice not in ["pdf", "image", "text", "url", "all"]:
            print("⚠️ Invalid choice. Try again.")
            continue

        q = input("Enter your question: ").strip()
        if q.lower() == "exit":
            break
        if not q:
            print("⚠️ Empty question. Try again.")
            continue

        # Filter passages
        if src_choice != "all":
            filtered_passages = [p for p in passages if p.source == src_choice]
        else:
            filtered_passages = passages

        # Rebuild embedding index for filtered set
        emb_index = EmbeddingIndex(filtered_passages)
        emb_index.build()
        rag_sys = RAGSystem(RAGRetriever(emb_index))
        realm_sys = REALMSystem(REALMRetriever(emb_index))

        # Run both systems
        t0 = time.time()
        rag_ans, rag_hits = rag_sys.answer(q, k=TOP_K)
        rag_t = time.time() - t0

        t0 = time.time()
        realm_ans, realm_hits = realm_sys.answer(q, k=TOP_K)
        realm_t = time.time() - t0

        res = comparator.evaluate(q, rag_ans, realm_ans, rag_t, realm_t)

        print("\nRAG ANSWER:")
        print(rag_ans)
        print(f"(score={res.rag_score:.3f}, time={rag_t:.2f}s)")
        for p, s in rag_hits:
            text_snippet = p.text[:100].replace("\n", " ")
            print(f"  - [{p.source}] score={s:.3f} | {text_snippet}…")

        print("\nREALM ANSWER:")
        print(realm_ans)
        print(f"(score={res.realm_score:.3f}, time={realm_t:.2f}s)")
        for p, s in realm_hits:
            text_snippet = p.text[:100].replace("\n", " ")
            print(f"  - [{p.source}] prob={s:.3f} | {text_snippet}…")

        print(f"\n🏆 Winner: {res.winner}")

    print("\n" + comparator.report())
    print("\n👋 Goodbye! Thanks for using Multi-Modal RAG vs REALM.")

if __name__ == "__main__":
    main()
