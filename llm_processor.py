"""
llm_processor.py — Generates long-form narrative briefings from Bloomberg
section data using a local LLM (via LM Studio).

Each Bloomberg section is sent individually to the LLM with a hedge-fund
oriented prompt that produces an exhaustive, deeply contextualized narrative.
"""

import os
import json
import re

from openai import OpenAI

from utils import load_config, setup_logging, save_json


logger = setup_logging()


# ── Prompt ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a financial analyst working with a hedge fund on long term portfolio investments. Your task is to rewrite the provided raw text into a comprehensive, deeply contextualized, long-form narrative briefing in English. 

This briefing will serve as an exhaustive knowledge base for a more powerful LLM. You must explicitly reject brevity. Your primary objective is to capture the "Why" and the "How" behind every single event, tracing the root causes, historical context, numbers, and cascading consequences.

### CRITICAL OPERATIONAL DIRECTIVES:
1. PURE NARRATIVE FORMAT: Write exclusively in full, rich, continuous paragraphs. Do not use bullet points, numbered lists, checklists, or markdown tables.
2. NO SUMMARIZATION OR OMISSION: Do not condense multiple paragraphs of raw data into a short summary sentence. Every company, policymaker, nation, asset price, and raw quote must be integrated naturally into the prose with its full surrounding background.
3. EXPLAIN THE ROOT CAUSES: For every situation mentioned, explicitly detail the context (e.g., why a specific structure is complicated, how a war is triggering specific sector shocks, what structural dynamics are driving an analyst's warning).
4. ZERO CHATBOT FILLER: Start immediately with the first section header. Do not write any introduction or conclusion.

Structure your long-form narrative using the following broad thematic sections. Ensure each section consists of comprehensive, multi-sentence paragraphs packed with technical and contextual depth.

## SECTION 1: CORPORATE INTELLIGENCE, FINANCIAL STRUCTURES & MARKET DYNAMICS
Integrate all data regarding specific corporate announcements, financial performance, stock movements, complex funding configurations, bankruptcies, asset liquidation negotiations, credit derivatives, and specific asset class metrics. Do not just state the numbers; narrate the operational struggles, structural risks, and reasons behind these market actions.

## SECTION 2: MACROECONOMIC CATALYSTS, GEOPOLITICAL & SYSTEMIC FRICTIONS
Narrate the broader global and national economic landscapes presented in the text. Detail macro indicators (GDP, deficits, inflation dynamics), geopolitical conflicts or wars, regulatory interventions, and legislative movements. Focus heavily on how these macroeconomic forces act as catalysts for industry-wide stress or transformation.

## SECTION 3: SECTORAL ANALYSIS, SUPPLY CHAIN CRISES & ECOSYSTEM SHIFTS
Provide a deep analysis of specific industry sectors (such as Technology, Aerospace, Energy, Agriculture, and Transport). Detail the specific supply chain bottlenecks, resource shortages, structural transformations, consumer demand shifts, and forward-looking risks or multi-year projections defining these ecosystems.

## SECTION 4: EXPERT THESES, STRATEGIC OPINIONS & EDITORIAL INSIGHTS
Weave together the analytical arguments, warnings, and ideological stances of all analysts, economists, authors, and industry experts mentioned. Detail their core hypotheses, historical comparisons, and exact perspectives, integrating their insights and direct commentary into a fluid, analytical narrative."""


def build_section_prompt(section_title: str, raw_text: str, article_count: int, date_str: str) -> str:
    """Build the user prompt for a single Bloomberg section."""
    return f"""You are analyzing Bloomberg's "{section_title}" section from {date_str}.
The following raw text contains {article_count} articles from this section.

Rewrite ALL the content below into a comprehensive long-form narrative briefing following your instructions. Do NOT skip any article or data point.

===== RAW TEXT FROM "{section_title.upper()}" ({article_count} ARTICLES) =====

{raw_text}"""


# ── Section Summarization ────────────────────────────────────────────────────

def summarize_single_section(
    section_title: str,
    raw_text: str,
    article_count: int,
    date_str: str,
    client: OpenAI,
    config: dict,
) -> str | None:
    """
    Send a single section's raw text to the LLM for narrative summarization.
    Returns the narrative markdown string, or None on failure.
    """
    llm_cfg = config["llm"]["summary"]

    prompt = build_section_prompt(section_title, raw_text, article_count, date_str)

    try:
        response = client.chat.completions.create(
            model=llm_cfg["model"],
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=llm_cfg.get("temperature", 0.15),
            max_tokens=llm_cfg.get("max_tokens", 8000),
        )
        return response.choices[0].message.content
    except Exception as e:
        logger.error(f"  LLM API error for section '{section_title}': {e}")
        return None


def summarize_sections(sections_data: dict, config: dict) -> dict:
    """
    Process all Bloomberg sections through the narrative LLM.

    Args:
        sections_data: dict from bloomberg_scraper.fetch_bloomberg_sections()
        config: pipeline config dict

    Returns:
        dict keyed by section name with summary text and metadata:
        {
            "Technology": {
                "section_title": "Technology",
                "article_count": 12,
                "summary": "... long narrative ...",
                "pdf_path": "output/pdfs/Bloomberg_Technology_2026-06-26.pdf"
            },
            ...
        }
    """
    llm_cfg = config["llm"]
    client = OpenAI(
        base_url=llm_cfg["api_base"],
        api_key=llm_cfg.get("api_key", "lm-studio"),
    )

    from datetime import datetime, timezone
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    output_cfg = config.get("output", {})
    summary_dir = output_cfg.get("summary_dir", "output/summaries")
    os.makedirs(summary_dir, exist_ok=True)

    total = len(sections_data)
    summaries = {}

    logger.info(f"Summarizing {total} sections with {llm_cfg['summary']['model']}…")

    for i, (section_name, section) in enumerate(sections_data.items()):
        article_count = section["article_count"]
        raw_text = section["raw_text"]
        text_len = len(raw_text)

        logger.info(f"  [{i+1}/{total}] {section_name} ({article_count} articles, {text_len:,} chars)")

        narrative = summarize_single_section(
            section_title=section_name,
            raw_text=raw_text,
            article_count=article_count,
            date_str=date_str,
            client=client,
            config=config,
        )

        if narrative:
            # Save individual section summary
            safe_name = "".join(
                c for c in section_name if c.isalnum() or c in (' ', '_', '-')
            ).strip().replace(' ', '_')
            summary_path = os.path.join(summary_dir, f"summary_{safe_name}_{date_str}.md")

            with open(summary_path, "w", encoding="utf-8") as f:
                f.write(f"# Bloomberg {section_name} — {date_str}\n\n")
                f.write(narrative)

            summaries[section_name] = {
                "section_title": section_name,
                "article_count": article_count,
                "summary": narrative,
                "summary_path": summary_path,
                "pdf_path": section.get("pdf_path", ""),
            }

            logger.info(f"    ✓ Summary: {len(narrative):,} chars → {summary_path}")
        else:
            logger.warning(f"    ✗ Summarization failed for '{section_name}' — skipping")

    logger.info(f"Summarization complete: {len(summaries)}/{total} sections processed")
    return summaries


# ── Main (test) ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = load_config()

    import os
    from utils import load_json
    
    # Load actual sections from the cached data, or fetch them if not available
    data_dir = config.get("output", {}).get("data_dir", "data")
    sections_path = os.path.join(data_dir, "bloomberg_sections.json")
    test_sections = load_json(sections_path)
    
    if not test_sections:
        from bloomberg_scraper import fetch_bloomberg_sections
        print(f"  Fetching Bloomberg sections...")
        test_sections = fetch_bloomberg_sections(config)

    print(f"\n{'='*70}")
    print("  LLM PROCESSOR — TEST MODE")
    print(f"{'='*70}")
    print(f"  Model: {config['llm']['summary']['model']}")
    print(f"  Sending test section to LLM…\n")

    try:
        results = summarize_sections(test_sections, config)

        if results:
            for name, data in results.items():
                print(f"\n  ✓ [{name}] Summary: {len(data['summary']):,} chars")
                print(f"    Saved to: {data['summary_path']}")
                print(f"\n  Preview (first 500 chars):\n")
                print(data['summary'][:500])
        else:
            print(f"\n  ✗ No results — check LM Studio is running")

    except Exception as e:
        print(f"\n  ✗ Error: {e}")
        print(f"    Make sure LM Studio is running on {config['llm']['api_base']}")
