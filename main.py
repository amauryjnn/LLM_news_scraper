"""
main.py — Orchestrator for the Bloomberg News Intelligence Pipeline.

Pipeline:
  1. Load config
  2. Fetch Bloomberg sections → PDFs + raw text per section
  3. Summarize each section with LLM (narrative hedge-fund briefing)
  4. (Optional) Generate consolidated final report
  5. Save everything to output/

Usage:
  python main.py                 # Full pipeline
  python main.py --dry-run       # Fetch Bloomberg only (no LLM)
  python main.py --skip-fetch    # Use cached section data
  python main.py --skip-summarize # Use cached summaries, regenerate report only
"""

import argparse
import os
import sys
from datetime import datetime, timezone

from utils import load_config, setup_logging, ensure_dirs, save_json, load_json
from bloomberg_scraper import fetch_bloomberg_sections
from llm_processor import summarize_sections
from report_generator import generate_report, save_report


logger = setup_logging()


def run_pipeline(args):
    """Execute the full pipeline."""
    start_time = datetime.now(timezone.utc)

    # ── 1. Config ────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  BLOOMBERG NEWS INTELLIGENCE PIPELINE")
    logger.info("=" * 60)

    config = load_config()
    ensure_dirs(config)
    data_dir = config["output"]["data_dir"]

    # ── 2. Bloomberg Fetch ───────────────────────────────────────────────
    if args.skip_fetch:
        logger.info("\n▶ STEP 1: Skipping fetch (--skip-fetch). Loading cache…")
        sections_data = load_json(os.path.join(data_dir, "bloomberg_sections.json"))
        if not sections_data:
            logger.error("No cached Bloomberg data found. Run without --skip-fetch first.")
            return
        logger.info(f"  Loaded {len(sections_data)} cached sections")
    else:
        logger.info("\n▶ STEP 1: Fetching Bloomberg sections…")
        sections_data = fetch_bloomberg_sections(config)

        if not sections_data:
            logger.error("No Bloomberg sections could be fetched. Exiting.")
            return

        save_json(sections_data, os.path.join(data_dir, "bloomberg_sections.json"))
        total_articles = sum(s["article_count"] for s in sections_data.values())
        logger.info(f"  Saved {len(sections_data)} sections ({total_articles} total articles)")

    if args.dry_run:
        logger.info("\n▶ DRY RUN — Stopping before LLM processing.")
        _print_summary(sections_data, {}, start_time)
        return

    # ── 3. LLM Summarization ─────────────────────────────────────────────
    if args.skip_summarize:
        logger.info("\n▶ STEP 2: Skipping summarization (--skip-summarize). Loading cache…")
        summaries = load_json(os.path.join(data_dir, "section_summaries.json"))
        if not summaries:
            logger.error("No cached summaries found. Run without --skip-summarize first.")
            return
        logger.info(f"  Loaded {len(summaries)} cached section summaries")
    else:
        logger.info(f"\n▶ STEP 2: Summarizing {len(sections_data)} sections with LLM…")
        summaries = summarize_sections(sections_data, config)

        if not summaries:
            logger.error("No sections were successfully summarized. Exiting.")
            return

        save_json(summaries, os.path.join(data_dir, "section_summaries.json"))
        logger.info(f"  Saved {len(summaries)} section summaries")

    # ── 4. Consolidated Report (Optional) ────────────────────────────────
    if not args.no_report:
        logger.info(f"\n▶ STEP 3: Generating consolidated report with {config['llm']['report']['model']}…")
        report = generate_report(summaries, config)
        filepath = save_report(report, config)
    else:
        logger.info("\n▶ STEP 3: Skipping consolidated report (--no-report).")
        filepath = None

    # ── 5. Summary ───────────────────────────────────────────────────────
    _print_summary(sections_data, summaries, start_time, filepath)


def _print_summary(sections_data, summaries, start_time, report_path=None):
    """Print execution summary."""
    elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()

    total_articles = sum(s.get("article_count", 0) for s in sections_data.values())
    total_summary_chars = sum(
        len(s.get("summary", "")) for s in summaries.values()
    ) if summaries else 0

    logger.info("\n" + "=" * 60)
    logger.info("  PIPELINE SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Bloomberg sections:     {len(sections_data)}")
    logger.info(f"  Total articles fetched: {total_articles}")
    logger.info(f"  Sections summarized:    {len(summaries)}")
    logger.info(f"  Total summary output:   {total_summary_chars:,} chars")
    if report_path:
        logger.info(f"  Report saved to:        {report_path}")
    logger.info(f"  Total time:             {elapsed:.1f}s")
    logger.info("=" * 60)

    if sections_data:
        logger.info("\n  Articles by section:")
        for name, data in sections_data.items():
            count = data.get("article_count", 0)
            status = "✓" if name in summaries else "—"
            logger.info(f"    {status} {name:30s} → {count} articles")


def main():
    parser = argparse.ArgumentParser(description="Bloomberg News Intelligence Pipeline")
    parser.add_argument("--dry-run", action="store_true",
                        help="Fetch Bloomberg data only — no LLM processing")
    parser.add_argument("--skip-fetch", action="store_true",
                        help="Use cached Bloomberg sections (skip API fetch)")
    parser.add_argument("--skip-summarize", action="store_true",
                        help="Use cached summaries (skip LLM summarization)")
    parser.add_argument("--no-report", action="store_true",
                        help="Skip consolidated report generation")
    args = parser.parse_args()

    run_pipeline(args)


if __name__ == "__main__":
    main()
