"""
utils.py — Shared utilities for the FT News Intelligence Pipeline.
Handles config loading, logging, date parsing, text cleaning, and JSON I/O.
"""

import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import yaml


# ── Logging ──────────────────────────────────────────────────────────────────

def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return the project-wide logger."""
    logger = logging.getLogger("ft_pipeline")
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


# ── Config ───────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    """Load and return the YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def ensure_dirs(config: dict) -> None:
    """Create output and data directories if they don't exist."""
    for key in ("report_dir", "data_dir", "pdf_dir", "summary_dir"):
        d = config.get("output", {}).get(key)
        if d:
            os.makedirs(d, exist_ok=True)


# ── Date helpers ─────────────────────────────────────────────────────────────

def parse_rss_date(date_str: str) -> datetime:
    """Parse an RSS pubDate string into a timezone-aware datetime (UTC)."""
    try:
        return parsedate_to_datetime(date_str)
    except Exception:
        # Fallback: try ISO format
        return datetime.fromisoformat(date_str.replace("Z", "+00:00"))


def is_within_days(pub_date: datetime, days: int) -> bool:
    """Return True if pub_date is within the last `days` days from now (UTC)."""
    now = datetime.now(timezone.utc)
    delta = now - pub_date
    return delta.days < days


# ── Text cleaning ────────────────────────────────────────────────────────────

def sanitize_text(raw_html: str) -> str:
    """Remove HTML tags and normalise whitespace. Keeps the text content."""
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", raw_html)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def truncate(text: str, max_chars: int = 300) -> str:
    """Truncate text for display purposes."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "…"


# ── JSON I/O ─────────────────────────────────────────────────────────────────

def save_json(data, filepath: str) -> None:
    """Save data to a JSON file with pretty-printing."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def load_json(filepath: str):
    """Load data from a JSON file. Returns None if the file doesn't exist."""
    if not os.path.exists(filepath):
        return None
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


# ── Main (test) ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Test 1: Logging
    logger = setup_logging("DEBUG")
    logger.info("Logger initialized OK")

    # Test 2: Config loading
    try:
        cfg = load_config()
        logger.info(f"Config loaded — {len(cfg.get('rss_feeds', {}))} RSS feeds configured")
        logger.info(f"  Extraction model: {cfg['llm']['extraction']['model']}")
        logger.info(f"  Report model:     {cfg['llm']['report']['model']}")
    except FileNotFoundError as e:
        logger.error(str(e))

    # Test 3: Date parsing
    test_date = "Thu, 25 Jun 2026 13:29:49 GMT"
    parsed = parse_rss_date(test_date)
    logger.info(f"Parsed date: '{test_date}' → {parsed}")
    logger.info(f"  Within 7 days? {is_within_days(parsed, 7)}")

    # Test 4: Text cleaning
    raw = "<p>This is <b>bold</b> text with   extra   spaces.</p>"
    clean = sanitize_text(raw)
    logger.info(f"Sanitized: '{raw}' → '{clean}'")

    # Test 5: JSON round-trip
    ensure_dirs(cfg)
    test_data = {"test": True, "articles": [1, 2, 3]}
    test_path = os.path.join(cfg["output"]["data_dir"], "_test.json")
    save_json(test_data, test_path)
    loaded = load_json(test_path)
    assert loaded == test_data, "JSON round-trip failed!"
    os.remove(test_path)
    logger.info("JSON round-trip OK")

    logger.info("All utils tests passed ✓")
