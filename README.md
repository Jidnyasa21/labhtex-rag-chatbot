# Textile Desk · LabhTeX Project 2

A document-based retrieval-augmented generation (RAG) chatbot for four synthetic textile quality-control procedures. The procedures are demonstration data, **not LabhTeX policy**. The chatbot returns excerpts with their document sources, or says when it lacks enough information.

## Run in Colab
1. Open https://colab.research.google.com and choose **File → Upload notebook**.
2. Select **LabhTeX_RAG_Colab.ipynb** and use **Runtime → Run all**. A Python 3 **CPU** runtime works, with no key or separate file upload. The first run needs internet and downloads about 1.6 GB of weights.
3. Under **Working demo**, click an example or enter your own question. Switch the retrieval mode to see baseline versus improved. The notebook displays recorded tests and screenshots; rerun the evaluation cell for fresh CSV and JSON.
4. If the browser blocks the inline UI, run the **Fallback chat widget** cell. Keep the runtime connected while using the chat.

## Run locally
Use Python 3.11 or 3.12 and a virtual environment. Install CPU PyTorch using the official PyTorch installer for your platform; then:
```sh
python -m pip install -r requirements.txt
python app.py     # http://127.0.0.1:7860
python evaluate.py
```
For your own PDFs, UTF-8 TXT or Markdown files, run `python app.py --data path/to/docs`. Use text PDFs or OCR scanned PDFs first. Restart after modifying the corpus. The application listens on loopback and creates no public tunnel.

## Architecture and tradeoffs
![Architecture diagram](architecture.svg)

| Component | Choice | Why |
|---|---|---|
| Ingestion | Python and pypdf | Preserves filename and page/heading; handles TXT/MD and text PDFs without an external service. |
| Embeddings | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Compact, local English encoder; gives 384-dimensional vectors for paraphrase-aware matching. |
| Vector index | FAISS IndexFlatIP | Exact similarity search on normalized vectors without a separate service. Qdrant would offer persistence and richer metadata filtering at scale. |
| Answerability | [RoBERTa SQuAD 2](https://huggingface.co/deepset/roberta-base-squad2) | Scores whether the retrieved chunk contains an answer span or whether the question is unanswerable. |
| LLM | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Local and small enough for CPU; generates an extractive response from vetted evidence without an API key. A larger model may handle subtler questions at higher cost. |
| Framework / UI | Custom Python + browser HTML/CSS/JS | Keeps retrieval and grounding logic visible. The same chat UI runs locally and in Colab. |

RAG looks up evidence at question time rather than relying on information learned during training. Each document page/heading is split into overlapping 100-word windows when needed, small enough to embed and retrieve independently. The same model embeds the question. FAISS finds nearby chunks by cosine similarity. A RoBERTa QA model scores the best span against a no-answer prediction for each retrieved chunk. If the best score clears the margin, a small Qwen LLM reads the corresponding sentence and proposes a concise quotation. The program accepts it only if it is verbatim and still contains the vetted span, otherwise it shows the original sentence. A question with an unsupported part is declined, not partially answered. This **extractive** policy favors verifiable quotations over fluent paraphrases. It prevents fabricated quotes, not erroneous evidence selection.

## Package map
- `rag.py`: ingestion, indexing, retrieval, grounding; `app.py` and `index.html`: working chatbot.
- `evaluate.py` and `cases.json`: fixed answer/source rubric for 10 queries.
- `results/` and `IMPROVEMENT_REPORT.md`: recorded before/after results, failure analysis.
- `screenshots/`: browser screenshots from live responses. `architecture.svg`: architecture diagram.
- `data/`: four synthetic QA documents; model weights are not included or pushed to GitHub.

**Limitations:** Small English-only corpus and hand-authored cases; the results are not production estimates. The improvement handles explicit coordinated questions, not implicit reasoning or pronoun resolution. Each chat turn is independent. Scanned PDFs need OCR; complex table layouts are not handled by the custom ingest.
