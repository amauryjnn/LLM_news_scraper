"""
report_generator.py — Uses the large LLM (gemma-4-26b-a4b-qat) to produce
a consolidated final report from per-section narrative summaries.

This is an optional final step that merges all section briefings into one
cohesive intelligence document.
"""

import os
from datetime import datetime, timezone

from openai import OpenAI

from utils import load_config, setup_logging


logger = setup_logging()


REPORT_SYSTEM_PROMPT = """You are the Chief Macro Strategist of a top-tier global investment bank. 
You are writing the daily intelligence briefing that will be read by portfolio managers, 
traders, and senior executives.

You are given multiple pre-analyzed section briefings from Bloomberg. Your task is to 
consolidate them into ONE unified, comprehensive intelligence document.

CRITICAL REQUIREMENTS:
- This report MUST be EXTREMELY LONG, DETAILED, and PRECISE. Think 5000+ words minimum.
- Preserve ALL the substance from the section briefings. Do NOT summarize away details.
- Cross-reference signals across sections (e.g., how a geopolitical event in one section 
  impacts a sector in another).
- Identify OPPORTUNITIES (bullish catalysts) and RISKS (bearish signals) with explicit reasoning.
- Write in professional English. Be direct, precise, surgical. No filler, no vague statements.
- Use rich, continuous paragraphs — this is a narrative document, not a slide deck.
- Start directly with the content. No introduction paragraph about "today's report"."""


def build_report_prompt(summaries: dict, config: dict) -> str:
    """Build the mega-prompt for the consolidated report."""
    sections_text = []
    total_sections = len(summaries)
    total_articles = 0

    for name, data in summaries.items():
        count = data.get("article_count", 0)
        total_articles += count
        summary = data.get("summary", "")
        sections_text.append(
            f"\n{'='*60}\n"
            f"SECTION: {name.upper()} ({count} articles)\n"
            f"{'='*60}\n\n"
            f"{summary}"
        )

    full_digest = "\n".join(sections_text)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    return f"""Write the DAILY FINANCIAL INTELLIGENCE REPORT for {today}.

You have {total_sections} pre-analyzed Bloomberg section briefings covering {total_articles} total articles.

Consolidate ALL section briefings below into a single, unified narrative intelligence document.
Structure with clear thematic sections. Cross-reference insights across sections where relevant.
Every piece of information in the source briefings must appear in the final report.

{'='*60}
SOURCE BRIEFINGS ({total_sections} SECTIONS, {total_articles} ARTICLES)
{'='*60}
{full_digest}"""


def generate_report(summaries: dict, config: dict) -> str:
    """
    Generate the consolidated report from section summaries.
    Returns the report as a Markdown string.
    """
    llm_cfg = config["llm"]
    report_cfg = llm_cfg["report"]

    client = OpenAI(
        base_url=llm_cfg["api_base"],
        api_key=llm_cfg.get("api_key", "lm-studio"),
    )

    prompt = build_report_prompt(summaries, config)
    prompt_length = len(prompt)

    logger.info(f"Generating consolidated report with {report_cfg['model']}…")
    logger.info(f"  Prompt length: {prompt_length:,} characters")
    logger.info(f"  Sections: {len(summaries)}")
    logger.info(f"  Max tokens: {report_cfg.get('max_tokens', 32000)}")

    try:
        response = client.chat.completions.create(
            model=report_cfg["model"],
            messages=[
                {"role": "system", "content": REPORT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=report_cfg.get("temperature", 0.3),
            max_tokens=report_cfg.get("max_tokens", 32000),
        )
        report_text = response.choices[0].message.content
    except Exception as e:
        logger.error(f"Report generation failed: {e}")
        return f"# Report Generation Failed\n\nError: {e}"

    logger.info(f"  Report generated: {len(report_text):,} characters")
    return report_text


def save_report(report_text: str, config: dict) -> str:
    """Save the report to a Markdown file. Returns the file path."""
    output_dir = config.get("output", {}).get("report_dir", "output")
    os.makedirs(output_dir, exist_ok=True)

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    filename = f"report_{today}.md"
    filepath = os.path.join(output_dir, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(report_text)

    logger.info(f"  Report saved to: {filepath}")
    return filepath


# ── Main (test) ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = load_config()

    # Synthetic test summaries
    test_summaries = {
        "Markets": {
            "section_title": "Markets",
            "article_count": 2,
            "summary": (
                "## SECTION 1: CORPORATE INTELLIGENCE, FINANCIAL STRUCTURES & MARKET DYNAMICS\n\n"
                "The S&P 500 surged 1.2 per cent on Wednesday in a broad-based rally driven by "
                "the Federal Reserve's clearest signal yet that a rate cut could come as soon as "
                "September 2026. The two-year Treasury yield, which is particularly sensitive to "
                "monetary policy expectations, dropped 8 basis points to settle at 4.35 per cent, "
                "reflecting the bond market's rapid repricing of the Fed's rate trajectory."
            ),
        },
        "Commodities": {
            "section_title": "Commodities",
            "article_count": 1,
            "summary": (
                "## SECTION 3: SECTORAL ANALYSIS, SUPPLY CHAIN CRISES & ECOSYSTEM SHIFTS\n\n"
                "Brent crude oil advanced 2.3 per cent to $83.50 per barrel as OPEC+ signaled "
                "a potential extension of production cuts through the first quarter of 2027. "
                "Saudi Energy Minister Prince Abdulaziz bin Salman issued a stark warning against "
                "'complacency' on supply discipline among member states."
            ),
        },
    }

    print(f"\n{'='*70}")
    print("  REPORT GENERATOR — TEST MODE")
    print(f"{'='*70}")
    print(f"  Model: {config['llm']['report']['model']}")

    prompt = build_report_prompt(test_summaries, config)
    print(f"\n  Prompt length: {len(prompt):,} characters")

    print(f"\n  Sending to LLM for report generation…")
    try:
        report = generate_report(test_summaries, config)
        filepath = save_report(report, config)
        print(f"\n  ✓ Report generated ({len(report):,} chars)")
        print(f"  ✓ Saved to: {filepath}")
        print(f"\n  Report preview (first 800 chars):\n")
        print(report[:800])
    except Exception as e:
        print(f"\n  ✗ Error: {e}")
        print(f"    Make sure LM Studio is running with {config['llm']['report']['model']}")
