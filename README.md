# Bloomberg News Intelligence Pipeline

Automated pipeline that fetches Bloomberg articles via the mobile API, generates per-section PDFs, and produces comprehensive narrative briefings using a local LLM.

## Architecture

```
config.yaml           ← Bloomberg API, LLM models, output paths
main.py               ← Pipeline orchestrator (CLI entry point)
bloomberg_scraper.py   ← Bloomberg mobile API fetch + PDF generation
llm_processor.py       ← Per-section narrative summarization (small LLM)
report_generator.py    ← Consolidated report generation (large LLM)
utils.py               ← Shared utilities (config, logging, I/O)
```

## Setup

```bash
pip install -r requirements.txt
playwright install chromium
```

Requires **LM Studio** running locally with:
- `gemma-4-e4b-it-qat` (section summarization model)
- `google/gemma-4-26b-a4b-qat` (consolidated report model — optional)

API must be accessible at `http://127.0.0.1:1234/v1`

## Usage

```bash
# Full pipeline: fetch Bloomberg → summarize sections → consolidated report
python main.py

# Fetch Bloomberg only (no LLM processing)
python main.py --dry-run

# Skip Bloomberg fetch (use cached data)
python main.py --skip-fetch

# Skip summarization (use cached summaries, regenerate report only)
python main.py --skip-summarize

# Skip the consolidated report (only per-section summaries)
python main.py --no-report
```

### Testing individual modules

```bash
python utils.py               # Test config loading, date parsing, JSON I/O
python bloomberg_scraper.py    # Test Bloomberg fetch + PDF generation
python llm_processor.py        # Test LLM summarization (requires LM Studio)
python report_generator.py     # Test report generation (requires LM Studio)
```

## Pipeline Flow

```
Bloomberg Mobile API → Navigation index → Per-section article fetch
    ↓
For each section:
    ├── PDF generated → output/pdfs/Bloomberg_{Section}_{date}.pdf
    ├── Raw text extracted
    └── Sent to gemma-4-e4b-it-qat (narrative summarization)
            ↓
        Section summary → output/summaries/summary_{Section}_{date}.md
    ↓
(Optional) gemma-4-26b-a4b-qat → Consolidated report
    ↓
output/report_YYYY-MM-DD.md
```

## Output

- `output/pdfs/` — Per-section Bloomberg PDFs (press-style layout)
- `output/summaries/` — Per-section narrative briefings (markdown)
- `output/report_YYYY-MM-DD.md` — Consolidated intelligence report (optional)
- `data/bloomberg_sections.json` — Cached raw section data
- `data/section_summaries.json` — Cached LLM summaries

## Configuration

All parameters are in `config.yaml`:
- Bloomberg API settings (base URL, user agent, article age filter)
- LLM models, temperatures, max tokens
- Output directories
