# RAG Assignment — Image-to-Text Pipeline

A simple 8-step Retrieval-Augmented Generation (RAG) pipeline for scanned PDFs where text is inside images (no text layer).

## Pipeline Steps
1. **Load & Extract (Image -> Text)**: Renders each page of `hostel_handbook_scanned.pdf` at 300 DPI using PyMuPDF and extracts text with Tesseract OCR.
2. **Clean**: Removes repeated headers/footers, page numbers, duplicate lines, extra whitespace, and normalizes Unicode characters.
3. **Chunk (Semantic)**: Splits each page into sentences and groups them using `all-MiniLM-L6-v2` cosine similarity (`similarity_threshold=0.3`, `min_chars=120`, `max_chars=700`, never crossing pages).
4. **Embed**: Encodes chunks into 384-dimensional vectors with `sentence-transformers/all-MiniLM-L6-v2`.
5. **Vector Store**: Stores chunk embeddings and page metadata in ChromaDB (`hostel_handbook`, cosine distance).
6. **Retrieve (Hybrid Search)**: Combines ChromaDB dense search and BM25 keyword search using Reciprocal Rank Fusion (RRF, `K=3`).
7. **Answers & Refusal**: Returns the top passage with `[page X]` citation, or refuses (`I couldn't find this in the document.`) when the top similarity score is below `0.30`.
8. **Evaluation (K = 3)**: Compares Naive RAG (dense-only) vs. Required (Hybrid) on `golden_test_set.csv` and saves per-question metrics to `results.csv`.

## Setup & Run

```bash
pip install -r requirements.txt
python3 create_pdf.py
python3 rag_pipeline.py --student "Your Name (Roll No)"
```
