# FlowIntel

A Retrieval-Augmented Generation (RAG) agent that helps a new accounts-payable reviewer at a freight brokerage work through carrier invoices. It reads PDFs and scans, builds a knowledge base, and answers questions in plain English. When a question asks for a trend or comparison, it also draws a chart and explains it.

> *"How much did we pay Acme Trucking? Show me the trend."*
> → the agent queries the invoice database, plots weekly spend, explains the peaks, and cites the invoices behind them.

The whole pipeline is one Jupyter notebook, from downloading the documents to the chat UI. It was built for a Generative AI course assignment (Job 4, *"Review submitted documents. List information gaps."*, applied to freight-invoice review).

> **The notebook includes its full outputs**: the demo questions, the agent's answers, tool traces, charts and evaluation tables. They come from a run on 500 real carrier invoices that were **anonymised before anything was stored or shown** (section 6b). Carriers appear as `Carrier 001…`, factoring companies as `Factor 01…`, and IDs as `D0001` / `INV-10001` / `LOAD-50001`. People, addresses, phones, e-mails and account numbers are redacted. Amounts, dates, charge types and pickup/delivery cities are real.

---

## What it can do

| Ask… | The agent… |
|---|---|
| "How much did we pay *carrier X*? Show me the trend." | Runs SQL, draws a weekly line chart and explains the peaks and lows |
| "Which 10 carriers did we pay the most?" | Ranks carriers, charts them and gives each one's share of spend |
| "I'm reviewing invoice 12345. What's missing?" | Audits the invoice for information gaps, possible duplicates and unusual charges, and drafts what to ask the carrier for |
| "Find invoices with detention or lumper charges." | Combines search over the invoice text with SQL statistics |
| "What are the most common information gaps?" | Breaks the gaps down across all invoices, with a chart |

Every answer cites the `doc_id`s it relies on, and the chat UI shows which tools the agent called.

## How it works

```mermaid
flowchart LR
    subgraph Offline["Build the knowledge base (once)"]
        A[CSV of document URLs] --> B[Download & cache<br/>PDF / images]
        B --> C[Text extraction<br/>PyMuPDF → Tesseract OCR]
        C --> D[Claude structured extraction<br/>Pydantic schema → JSON]
        D --> E0[Clean, merge vendor names,<br/>gap & duplicate rules]
        E0 --> E[Anonymise<br/>pseudonyms + Claude redaction]
    end
    E --> F[(SQLite<br/>invoices · line_items)]
    E --> G[(ChromaDB + BM25<br/>contextual chunks)]
    subgraph Online["Answer a question"]
        U[Reviewer] -->|question| H[Claude agent loop]
        H --> T[Tools: run_sql · make_chart ·<br/>search_documents · get_document · audit_invoice]
        T --> F
        T --> G
        H -->|answer + chart| U
    end
```

**Main design choice: send each kind of question to the component that handles it reliably.**

* **Numbers** (totals, counts, trends) are computed with **SQL** over fields Claude has extracted. The model never adds up amounts from retrieved text.
* **Checks** (missing fields, totals that don't match the line items, duplicates, unusual amounts) are **rules in code**. The LLM only explains their results.
* **Questions about wording** use **hybrid retrieval**: dense embeddings combined with BM25 via Reciprocal Rank Fusion, over chunks that each carry a short header about their invoice.
* **The LLM** (Claude) reads the documents, plans which tools to call, writes the explanation and drafts the reviewer's follow-up questions.

More detail, including prompts, the schema, tool contracts and the RAG techniques, is in [`docs/DESIGN.md`](docs/DESIGN.md).

## Repository layout

```
FlowIntel/
├── flowintel.ipynb                # the full pipeline (12 sections) with anonymised outputs
├── requirements.txt
├── .env.example                   # copy to .env and add your API key
├── data/
│   └── README.md                  # expected input format (data is NOT included)
└── docs/
    └── DESIGN.md                  # architecture, prompts, KB schema, evaluation
```

Everything the notebook generates (downloaded files, the SQLite database, the vector index, charts) is written under `data/` and `charts/`, and both are git-ignored.

## Quick start

**Prerequisites:** Python 3.11+, [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) (`brew install tesseract` on macOS, `apt install tesseract-ocr` on Ubuntu) and an [Anthropic API key](https://console.anthropic.com/).

```bash
git clone <your-repo-url> FlowIntel
cd FlowIntel

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # then put your key in .env
# put your document list at data/documents.csv  (format: data/README.md)

jupyter notebook flowintel.ipynb
```

Run the cells top to bottom. Section 12 starts a Gradio chat app inside the notebook (also at `http://127.0.0.1:7860`).

To ask questions from code instead:

```python
agent = InvoiceAgent()
show(agent.ask("Which carriers charge detention most often?"))
```

## Notebook sections

| # | Section | Notes |
|---|---|---|
| 1 | Setup & configuration | Loads `.env`; the model is `claude-opus-5-5` |
| 2 | Load the document list | Reads `data/documents.csv` |
| 3 | Fetch documents | Parallel downloads, cached in `data/raw/` |
| 4 | Text extraction | PDF text layer → OCR at 300 dpi → CSV text as a fallback |
| 5 | Structured extraction | Claude + Pydantic schema; cached per document in `data/extracted/` |
| 6 | Cleaning & checks | Vendor-name merging, gap & duplicate rules |
| 6b | **Privacy: anonymise** | Consistent pseudonyms + Claude redaction of free text + a regex safety net → SQLite (switch with `ANONYMISE`) |
| 7 | Unstructured KB | Chunks with headers, MiniLM embeddings (ChromaDB), BM25, RRF |
| 8 | Agent tools | `run_sql`, `make_chart`, `search_documents`, `get_document`, `audit_invoice` |
| 9 | The agent | System prompt + tool-use loop with citations |
| 10 | Demo queries | One query of each type |
| 11 | Evaluation | Extraction grounding, retrieval hit@k/MRR, numeric accuracy, latency & cost |
| 12 | Chat UI | Gradio |

## Evaluation (500 real carrier invoices)

| Check | Original text (private run) | Anonymised copy (outputs in the notebook) |
|---|---|---|
| Extracted totals / invoice numbers / load numbers found verbatim in the source text | 98% / 99% / 100% | 98% / 98% / 56%¹ |
| Invoice total equals the sum of its line items (±$1) | 91% (the rest are flagged as gaps) | 91% |
| Numeric answers, 8 golden questions checked against pandas (±$1) | **8 / 8** (v1 got 6 / 8, see below) | **8 / 8** |
| Retrieval hit@5, 40 synthetic questions: dense / BM25 / hybrid | 0.85 / 0.88 / 0.88 | 0.58 / 0.88 / 0.83² |
| Retrieval MRR: dense / BM25 / hybrid | 0.72 / 0.85 / 0.80 | 0.42 / 0.81 / 0.63² |
| Latency per question | ~3 s for simple lookups, 10–20 s for multi-step chart or audit questions | same |
| Cost (Claude Opus 5.5 list prices) | ~$8 one-off to extract 500 invoices; $0.005–0.08 per question | plus ~$8 one-off to redact 500 documents |

¹ The redactor also masks load numbers that appear only as reference or PO numbers.
² With carrier names and addresses replaced by placeholders, dense embeddings have much less to work with. BM25 is almost unaffected.

**An iteration the evaluation caught:** in v1 the agent sometimes counted non-invoice documents as spend. The fix was a `carrier_invoices` SQL view plus one routing rule, and v2 got all 8 golden answers right. Hybrid retrieval clearly beats dense-only retrieval but not BM25 alone at hit@1, because invoice questions are full of exact names and cities. A re-ranker is the obvious next step.

## Limitations

* **OCR and source errors** (misread numbers, carrier typos) carry through. They are flagged as gaps, not corrected.
* **The knowledge base holds invoices only**: there are no rate confirmations, PODs or payment records. "Paid" therefore means "invoiced", and the agent cannot check charges against agreed rates.
* **Model errors:** wording varies between runs and small mistakes can happen. Numbers come from SQL and are shown in tables so they can be checked.
* **Prototype only:** it runs in a single-user notebook, keeps BM25 in memory and rebuilds the index on each run. There is no authentication or audit log.
* **Privacy:** invoice text is sent to a third-party LLM API, and that includes the redaction step, which runs before anonymisation is complete. Use appropriate data agreements, and never commit real documents. Anonymisation lowers the risk but does not remove it: amounts, dates and cities stay, and LLM redaction can miss something, which is why the regex safety net and the leak scan exist.
* **The agent recommends; a human approves.** It has no write access and must not approve payments or change payee or bank details.

## Data & privacy

* **No raw data is included:** no invoices, document URLs, extracted data or API keys. The `.gitignore` excludes `data/*`, `charts/`, `.env` and `*.csv` so that real data cannot be committed by accident.
* **The notebook outputs come from the anonymised copy only** (section 6b). Before publishing, every output was scanned automatically against all real carrier, factoring and brokerage names, document IDs, invoice and load numbers, e-mails, phone numbers and URLs from the private dataset, with zero matches. The charts were checked by eye.
* **What stays real:** dollar amounts, dates, charge types and pickup/delivery cities. These are what the analysis needs.
* See [`data/README.md`](data/README.md) to run the notebook on your own documents.

## License

No license has been chosen yet. Add one (for example MIT) before others reuse the code.
