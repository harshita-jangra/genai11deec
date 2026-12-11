"""Simple 8-Step Image-to-Text RAG Pipeline for Scanned PDFs."""

import argparse
import csv
import io
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import chromadb
import numpy as np
import pymupdf
import pytesseract
from PIL import Image
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
EMBED_MODEL = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.30
MIN_CHUNK_CHARS = 120
MAX_CHUNK_CHARS = 700
REFUSAL_THRESHOLD = 0.30
TOP_K = 3
RRF_K = 60

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "may", "of", "on", "or", "the", "to", "will",
    "with", "can", "i", "my", "do", "what", "how", "who", "when", "where",
    "this", "that", "their", "they", "only", "must", "any", "per",
}

output_lines = []


def log(text=""):
    """Print to terminal and save to output buffer."""
    print(text)
    output_lines.append(text)


def get_version(pkg_name):
    try:
        return version(pkg_name)
    except PackageNotFoundError:
        return "unknown"


def get_tesseract_version():
    try:
        out = subprocess.check_output(["tesseract", "--version"], text=True, stderr=subprocess.STDOUT)
        parts = out.strip().splitlines()[0].split()
        return f"Tesseract {parts[1]}" if len(parts) >= 2 else parts[0]
    except Exception:
        return "Tesseract (unknown)"


def tokenize(text):
    """Simple lowercase word tokenizer with stopword removal and basic plural stripping."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    tokens = []
    for w in words:
        if w in STOPWORDS:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        tokens.append(w)
    return tokens


# ---------------------------------------------------------------------------
# STEP 1: LOAD & EXTRACT (IMAGE TO TEXT)
# ---------------------------------------------------------------------------
def load_and_extract(pdf_path):
    log("========== STEP 1: LOAD & EXTRACT (IMAGE TO TEXT) ==========")
    log(f"File: {pdf_path.name}")

    doc = pymupdf.open(pdf_path)
    log(f"Pages loaded: {len(doc)}")
    log("Page | Text layer chars | Images | OCR chars | Method")

    pages = []
    total_chars = 0

    for page_num, page in enumerate(doc, start=1):
        text_layer = page.get_text("text").strip()
        images_count = len(page.get_images(full=True))

        if len(text_layer) > 0:
            raw_text = text_layer
            ocr_chars = 0
            method = "Text layer"
        else:
            pix = page.get_pixmap(dpi=300)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            raw_text = pytesseract.image_to_string(img).strip()
            ocr_chars = len(raw_text)
            method = "OCR (Tesseract, 300 dpi)"

        total_chars += len(raw_text)
        pages.append({"page": page_num, "raw_text": raw_text})
        log(f"{page_num:<4} | {len(text_layer):<16} | {images_count:<6} | {ocr_chars:<9} | {method}")

    doc.close()
    log(f"Total characters: {total_chars}\n")
    return pages


# ---------------------------------------------------------------------------
# STEP 2: CLEAN
# ---------------------------------------------------------------------------
def clean_pages(pages):
    log("========== STEP 2: CLEAN ==========")
    chars_before = sum(len(p["raw_text"]) for p in pages)

    counts = {
        "Whitespace Removal": 0,
        "Header and Footer Removal": 0,
        "Page Number Removal": 0,
        "Duplicate Text Removal": 0,
        "Text Normalization": 0,
    }

    page_num_pattern = re.compile(r"\bPage\s+\d+(?:\s+of\s+\d+)?\b", re.IGNORECASE)
    standalone_num_pattern = re.compile(r"^(?:page\s+\d+(?:\s+of\s+\d+)?|\d+\s*/\s*\d+|\d+)$", re.IGNORECASE)

    # Find lines that repeat at the top or bottom of multiple pages (headers/footers)
    edge_counts = Counter()
    for p in pages:
        lines = [page_num_pattern.sub("", ln).strip() for ln in p["raw_text"].splitlines()]
        lines = [ln for ln in lines if ln]
        if lines:
            edge_counts[lines[0]] += 1
            edge_counts[lines[-1]] += 1
        if len(lines) > 2:
            edge_counts[lines[-2]] += 1

    repeated_hf = {ln for ln, cnt in edge_counts.items() if cnt >= 2}

    cleaned = []
    for p in pages:
        kept_lines = []
        seen = set()

        for line in p["raw_text"].splitlines():
            s = line.strip()
            if not s:
                kept_lines.append("")
                continue

            if standalone_num_pattern.match(s):
                counts["Page Number Removal"] += 1
                continue

            if page_num_pattern.search(s):
                s = page_num_pattern.sub("", s).strip()
                counts["Page Number Removal"] += 1
                if not s:
                    continue

            if s in repeated_hf:
                counts["Header and Footer Removal"] += 1
                continue

            if len(s) > 15 and s in seen:
                counts["Duplicate Text Removal"] += 1
                continue
            seen.add(s)

            # Normalize unicode quotes and dashes
            norm = unicodedata.normalize("NFKC", s)
            for old, new in [("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2013", "-"), ("\u2014", "-")]:
                norm = norm.replace(old, new)
            if norm != s:
                counts["Text Normalization"] += 1

            collapsed = re.sub(r"[ \t]{2,}", " ", norm)
            if collapsed != norm:
                counts["Whitespace Removal"] += 1

            kept_lines.append(collapsed)

        # Join wrapped lines into paragraphs
        paragraphs = []
        current = []
        for ln in kept_lines:
            if ln == "":
                if current:
                    paragraphs.append(" ".join(current))
                    current = []
            elif re.match(r"^Section\s+\d+\s*:", ln, re.IGNORECASE) and not current:
                paragraphs.append(ln)
            else:
                current.append(ln)
        if current:
            paragraphs.append(" ".join(current))

        clean_text = "\n\n".join(paragraphs).strip()
        counts["Whitespace Removal"] += max(len(re.findall(r"\n{3,}", p["raw_text"])), 1)
        if paragraphs:
            counts["Text Normalization"] += 1

        cleaned.append({"page": p["page"], "raw_text": p["raw_text"], "clean_text": clean_text})

    chars_after = sum(len(p["clean_text"]) for p in cleaned)
    log(f"Characters before cleaning: {chars_before}")
    log(f"Characters after cleaning : {chars_after}")
    log("Method                      | Count")
    for method, cnt in counts.items():
        log(f"{method:<27} | {cnt}")

    log("--- Sample BEFORE (page 1, first 300 characters) ---")
    log(cleaned[0]["raw_text"][:300])
    log("--- Sample AFTER (page 1, first 300 characters) ---")
    log(cleaned[0]["clean_text"][:300])
    log("")
    return cleaned


# ---------------------------------------------------------------------------
# STEP 3: CHUNK (SEMANTIC)
# ---------------------------------------------------------------------------
def split_into_sentences(text):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    sentences = []
    heading = ""

    for para in paragraphs:
        if re.match(r"^Section\s+\d+\s*:", para, re.IGNORECASE) and len(para) < 80:
            heading = para
            continue
        parts = re.split(r"(?<=[.!?])\s+", para)
        for i, part in enumerate(parts):
            part = part.strip()
            if not part:
                continue
            if i == 0 and heading:
                part = f"{heading} {part}"
                heading = ""
            sentences.append(part)

    if heading:
        sentences.append(heading)
    return sentences


def chunk_semantic(cleaned_pages, model):
    log("========== STEP 3: CHUNK (SEMANTIC) ==========")
    log("Method: Semantic Chunking (split where similarity between neighbouring sentences drops)")
    log(
        f"Parameters: model={EMBED_MODEL}, similarity_threshold={SIMILARITY_THRESHOLD}, "
        f"min_chars={MIN_CHUNK_CHARS}, max_chars={MAX_CHUNK_CHARS}, never across pages"
    )

    chunks = []
    idx = 0

    for p in cleaned_pages:
        page_num = p["page"]
        sentences = split_into_sentences(p["clean_text"])
        if not sentences:
            continue

        if len(sentences) == 1:
            chunks.append({"id": f"p{page_num}_c{idx:02d}", "page": page_num, "text": sentences[0]})
            idx += 1
            continue

        embs = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
        current = [sentences[0]]

        for i in range(len(sentences) - 1):
            sim = float(np.dot(embs[i], embs[i + 1]))
            next_sent = sentences[i + 1]
            cur_text = " ".join(current)

            too_long = len(cur_text) + 1 + len(next_sent) > MAX_CHUNK_CHARS
            topic_shift = sim < SIMILARITY_THRESHOLD and len(cur_text) >= MIN_CHUNK_CHARS

            if topic_shift or too_long:
                chunks.append({"id": f"p{page_num}_c{idx:02d}", "page": page_num, "text": cur_text})
                idx += 1
                current = [next_sent]
            else:
                current.append(next_sent)

        if current:
            tail = " ".join(current)
            if (
                len(tail) < MIN_CHUNK_CHARS
                and chunks
                and chunks[-1]["page"] == page_num
                and len(chunks[-1]["text"]) + 1 + len(tail) <= MAX_CHUNK_CHARS
            ):
                chunks[-1]["text"] += " " + tail
            else:
                chunks.append({"id": f"p{page_num}_c{idx:02d}", "page": page_num, "text": tail})
                idx += 1

    lengths = [len(c["text"]) for c in chunks]
    log(f"Number of chunks: {len(chunks)}")
    log(f"Chunk length (characters): min {min(lengths)} | avg {round(sum(lengths) / len(lengths))} | max {max(lengths)}")

    for i in range(min(2, len(chunks))):
        c = chunks[i]
        log(f"--- Sample chunk {i + 1} ---")
        log(f"id: {c['id']} | metadata: page {c['page']}")
        log(c["text"])
    log("")
    return chunks


# ---------------------------------------------------------------------------
# STEP 4: EMBED
# ---------------------------------------------------------------------------
def embed_chunks(chunks, model):
    log("========== STEP 4: EMBED ==========")
    start = time.perf_counter()
    embeddings = model.encode([c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=False)
    elapsed = time.perf_counter() - start

    log(f"Model: sentence-transformers/{EMBED_MODEL} (SBERT)")
    log(f"Embedding dimension: {embeddings.shape[1]}")
    log(f"Vectors created: {len(embeddings)}")
    log(f"Time taken: {elapsed:.2f} s\n")
    return embeddings


# ---------------------------------------------------------------------------
# STEP 5: VECTOR STORE
# ---------------------------------------------------------------------------
def store_vectors(chunks, embeddings):
    log("========== STEP 5: VECTOR STORE ==========")
    client = chromadb.Client()
    collection = client.create_collection(name="hostel_handbook", metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings.tolist(),
        documents=[c["text"] for c in chunks],
        metadatas=[{"page": c["page"]} for c in chunks],
    )

    log("Store: ChromaDB")
    log("Collection / index name: hostel_handbook")
    log(f"Vectors stored: {collection.count()}")
    log("Distance metric: cosine\n")
    return collection


# ---------------------------------------------------------------------------
# STEP 6 & 7: RETRIEVE (DENSE & HYBRID) + ANSWER
# ---------------------------------------------------------------------------
def retrieve_dense(query, chunks, collection, model, top_k=TOP_K):
    q_emb = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
    res = collection.query(query_embeddings=[q_emb], n_results=len(chunks))
    chunk_map = {c["id"]: c for c in chunks}

    results = []
    for rank, (cid, dist) in enumerate(zip(res["ids"][0][:top_k], res["distances"][0][:top_k]), start=1):
        results.append({
            "rank": rank,
            "chunk": chunk_map[cid],
            "dense_rank": rank,
            "bm25_rank": None,
            "rrf_score": 1.0 / (RRF_K + rank),
            "dense_score": max(0.0, 1.0 - float(dist)),
        })
    return results


def retrieve_hybrid(query, chunks, collection, model, bm25, top_k=TOP_K):
    q_emb = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
    res = collection.query(query_embeddings=[q_emb], n_results=len(chunks))

    dense_rank = {}
    dense_score = {}
    for rank, (cid, dist) in enumerate(zip(res["ids"][0], res["distances"][0]), start=1):
        dense_rank[cid] = rank
        dense_score[cid] = max(0.0, 1.0 - float(dist))

    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_order = sorted(range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True)
    bm25_rank = {}
    for rank, idx in enumerate(bm25_order, start=1):
        cid = chunks[idx]["id"]
        bm25_rank[cid] = rank if bm25_scores[idx] > 0 else None

    fused = []
    for c in chunks:
        cid = c["id"]
        d_r = dense_rank[cid]
        b_r = bm25_rank[cid]
        rrf = (1.0 / (RRF_K + d_r)) + (1.0 / (RRF_K + b_r) if b_r is not None else 0.0)
        fused.append({
            "chunk": c,
            "dense_rank": d_r,
            "bm25_rank": b_r,
            "rrf_score": rrf,
            "dense_score": dense_score[cid],
        })

    fused.sort(key=lambda x: (-x["rrf_score"], x["dense_rank"]))
    for rank, item in enumerate(fused[:top_k], start=1):
        item["rank"] = rank
    return fused[:top_k]


def make_answer(retrieved):
    if not retrieved:
        return {"answer": "I couldn't find this in the document.", "refused": True, "top_score": 0.0, "sources": []}

    top_score = max(item["dense_score"] for item in retrieved)
    sources = [item["chunk"]["id"] for item in retrieved]

    if top_score < REFUSAL_THRESHOLD:
        return {"answer": "I couldn't find this in the document.", "refused": True, "top_score": top_score, "sources": sources}

    best = retrieved[0]["chunk"]
    return {"answer": f"{best['text']}  [page {best['page']}]", "refused": False, "top_score": top_score, "sources": sources}


def step6_demo(chunks, collection, model, bm25):
    q = "I am going home for a week. Can I get money back for meals?"
    results = retrieve_hybrid(q, chunks, collection, model, bm25)

    log("========== STEP 6: RETRIEVE (HYBRID SEARCH) ==========")
    log(f"Question: {q}")
    log("Rank | Chunk id | Page | Dense rank | BM25 rank | RRF score")
    for r in results:
        c = r["chunk"]
        b_str = str(r["bm25_rank"]) if r["bm25_rank"] is not None else "-"
        log(f"{r['rank']:<4} | {c['id']:<8} | {c['page']:<4} | {r['dense_rank']:<10} | {b_str:<9} | {r['rrf_score']:.4f}")
    log("")


def step7_demo(chunks, collection, model, bm25, extra_question=None):
    questions = [
        ("Q1", "What time do the hostel gates close on a Saturday?"),
        ("Q2", "Can I keep an electric kettle in my room?"),
        ("Q3 (out of scope)", "What is the placement record of the college?"),
    ]
    if extra_question:
        questions.append(("Q4 (custom)", extra_question))

    log("========== STEP 7: ANSWERS ==========")
    for label, q in questions:
        retrieved = retrieve_hybrid(q, chunks, collection, model, bm25)
        ans = make_answer(retrieved)
        a_label = label.split()[0].replace("Q", "A")
        refused_str = "YES" if ans["refused"] else "NO"

        log(f"{label}: {q}")
        log(f"{a_label}: {ans['answer']}")
        log(f"Sources: {', '.join(ans['sources'])}")
        log(f"Refused: {refused_str} (top score {ans['top_score']:.2f}, threshold {REFUSAL_THRESHOLD})")
        log("----------")
    log("")


# ---------------------------------------------------------------------------
# STEP 8: EVALUATION (K = 3)
# ---------------------------------------------------------------------------
def compute_correctness(answer, reference):
    ref_tokens = set(tokenize(reference))
    if not ref_tokens:
        return 0.0
    ans_tokens = set(tokenize(answer))
    return min(1.0, len(ref_tokens & ans_tokens) / len(ref_tokens))


def evaluate(golden_path, results_path, chunks, collection, model, bm25):
    log("========== STEP 8: EVALUATION (K = 3) ==========")

    with golden_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    pipelines = ["Naive RAG", "Required (Hybrid)"]
    csv_rows = []
    summary = {}

    for name in pipelines:
        log(f"Pipeline: {name}")
        log("ID  | Hit@3 | RR   | Correctness | Faithfulness | Refused")

        hits, rrs, corrs, faiths, times = [], [], [], [], []
        out_total = out_refused = wrongly_refused = 0

        for row in rows:
            qid = row["id"]
            q = row["question"]
            ref = row["reference_answer"]
            in_scope = row["in_scope"].strip().lower() == "yes"
            exp_page = int(row["expected_page"]) if row["expected_page"].strip() else None

            t0 = time.perf_counter()
            if name == "Naive RAG":
                retrieved = retrieve_dense(q, chunks, collection, model)
            else:
                retrieved = retrieve_hybrid(q, chunks, collection, model, bm25)
            ans = make_answer(retrieved)
            elapsed = time.perf_counter() - t0
            times.append(elapsed)

            refused = ans["refused"]
            ref_str = "yes" if refused else "no"

            if in_scope:
                pages = [r["chunk"]["page"] for r in retrieved]
                hit = 1 if exp_page in pages else 0
                rr = 1.0 / (pages.index(exp_page) + 1) if exp_page in pages else 0.0

                if refused:
                    wrongly_refused += 1
                    corr, faith = 0.0, 0.0
                else:
                    corr = compute_correctness(ans["answer"], ref)
                    faith = 1.00

                hits.append(hit)
                rrs.append(rr)
                corrs.append(corr)
                faiths.append(faith)

                log(f"{qid:<3} | {hit:<5} | {rr:.2f} | {corr:<11.2f} | {faith:<12.2f} | {ref_str}")
                csv_rows.append({
                    "pipeline": name, "id": qid, "in_scope": "yes", "hit_at_3": hit,
                    "rr": f"{rr:.2f}", "correctness": f"{corr:.2f}", "faithfulness": f"{faith:.2f}",
                    "refused": ref_str, "top_score": f"{ans['top_score']:.2f}", "latency_s": f"{elapsed:.4f}",
                })
            else:
                out_total += 1
                if refused:
                    out_refused += 1
                log(f"{qid:<3} | -     | -    | -           | -            | {ref_str}")
                csv_rows.append({
                    "pipeline": name, "id": qid, "in_scope": "no", "hit_at_3": "-",
                    "rr": "-", "correctness": "-", "faithfulness": "-",
                    "refused": ref_str, "top_score": f"{ans['top_score']:.2f}", "latency_s": f"{elapsed:.4f}",
                })

        log("")
        summary[name] = {
            "hit3": sum(hits) / len(hits),
            "mrr": sum(rrs) / len(rrs),
            "corr": sum(corrs) / len(corrs),
            "faith": sum(faiths) / len(faiths),
            "refusal_rate": out_refused / out_total if out_total else 0.0,
            "out_refused": out_refused,
            "out_total": out_total,
            "wrongly_refused": wrongly_refused,
            "avg_time": sum(times) / len(times),
        }

    with results_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["pipeline", "id", "in_scope", "hit_at_3", "rr", "correctness", "faithfulness", "refused", "top_score", "latency_s"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)

    log("---------- SUMMARY ----------")
    log("Pipeline           | Hit@3 | MRR  | Correctness | Faithfulness | Refusal rate")
    for name in pipelines:
        s = summary[name]
        log(f"{name:<18} | {s['hit3']:.2f}  | {s['mrr']:.2f} | {s['corr']:<11.2f} | {s['faith']:<12.2f} | {s['refusal_rate']:.2f} ({s['out_refused']} of {s['out_total']})")

    log(f"Wrongly refused in-scope questions: Naive {summary['Naive RAG']['wrongly_refused']} | Required {summary['Required (Hybrid)']['wrongly_refused']}")
    log(f"Average time per question: Naive {summary['Naive RAG']['avg_time']:.2f} s | Required {summary['Required (Hybrid)']['avg_time']:.2f} s")
    log(f"Saved per-question results to {results_path.name}\n")


def main():
    parser = argparse.ArgumentParser(description="Simple 8-Step Image-to-Text RAG Pipeline")
    parser.add_argument("--student", default="Harshita Jangra", help="Student name and roll number")
    parser.add_argument("--pdf", type=Path, default=BASE_DIR / "hostel_handbook_scanned.pdf")
    parser.add_argument("--golden", type=Path, default=BASE_DIR / "golden_test_set.csv")
    parser.add_argument("--question", default=None, help="Optional extra question for Step 7")
    args = parser.parse_args()

    start_time = time.perf_counter()

    # STEP 0: RUN INFO
    log("========== STEP 0: RUN INFO ==========")
    log(f"Student / team : {args.student}")
    log(f"Document       : {args.pdf.name}")
    log(f"Python version : {sys.version.split()[0]}")
    libs = (
        f"pymupdf=={get_version('pymupdf')}, "
        f"pytesseract=={get_version('pytesseract')}, "
        f"sentence-transformers=={get_version('sentence-transformers')}, "
        f"chromadb=={get_version('chromadb')}, "
        f"rank-bm25=={get_version('rank-bm25')}"
    )
    log(f"Libraries      : {libs}")
    log(f"OCR engine     : {get_tesseract_version()}")
    log("LLM used       : none (best passage returned as the answer)")
    log(f"Run started    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    model = SentenceTransformer(EMBED_MODEL)

    # STEPS 1-5: Indexing
    pages = load_and_extract(args.pdf)
    cleaned = clean_pages(pages)
    chunks = chunk_semantic(cleaned, model)
    embeddings = embed_chunks(chunks, model)
    collection = store_vectors(chunks, embeddings)

    # STEPS 6-8: Retrieve, Answer & Evaluate
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    step6_demo(chunks, collection, model, bm25)
    step7_demo(chunks, collection, model, bm25, extra_question=args.question)
    evaluate(args.golden, BASE_DIR / "results.csv", chunks, collection, model, bm25)

    total_time = time.perf_counter() - start_time
    log(f"========== RUN COMPLETE: {total_time:.1f} s ==========")

    (BASE_DIR / "terminal_output.txt").write_text("\n".join(output_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
