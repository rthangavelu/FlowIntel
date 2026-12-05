# Input data

**No data is included in this repository.** The original documents were real business invoices and are kept private.

## Expected input

Put a CSV file at `data/documents.csv` with these three columns:

| Column | Required | Description |
|---|---|---|
| `ID` | yes | A unique document id (any string without `/`), used as `doc_id` throughout |
| `Document URL` | yes | A URL that returns the document directly: a PDF, or a JPEG/PNG/TIFF image |
| `Text` | no | Pre-extracted text, used only when PDF/OCR extraction returns much less text. Can be empty |

Example (fictional):

```csv
"ID","Document URL","Text"
"doc0001","https://example.com/invoices/doc0001.pdf","invoice #1001 acme trucking ... total $1,250.00"
"doc0002","https://example.com/invoices/doc0002.jpg",""
```

Documents can be carrier invoices, rate confirmations, BOLs or PODs. Claude classifies each one (`doc_type`), and only `carrier_invoice` rows count towards spend.

## What the notebook writes here (git-ignored)

| Path | Contents |
|---|---|
| `raw/` | Downloaded PDFs and images (`<ID>.pdf`, `<ID>.jpg`, …) |
| `extracted/` | One JSON file per document from Claude's structured extraction. This acts as a cache, so re-runs cost nothing |
| `redacted/` | One anonymised text per document from the redaction step (section 6b). Also a cache |
| `kb.sqlite` | Structured knowledge base: tables `invoices`, `line_items` and `documents`, plus the view `carrier_invoices` |
| `chroma/` | Vector index of contextual chunks |
| `retrieval_eval_anon.json` | The cached synthetic questions used for the retrieval evaluation (`retrieval_eval.json` when `ANONYMISE = False`) |
| `manual_check.csv` | 30 random invoices for human spot-checking of extraction |

All of these can contain sensitive business data (carrier names, amounts, bank and remittance details). Keep them out of version control. The repository's `.gitignore` already excludes them.
