"""
rss_fetcher.py — Fetches and parses Financial Times RSS feeds.
Filters articles published within the configured lookback window.
Deduplicates by GUID across multiple sector feeds.
"""

from datetime import datetime, timezone

import feedparser

from utils import load_config, setup_logging, parse_rss_date, is_within_days


logger = setup_logging()


def fetch_all_feeds(config: dict) -> list[dict]:
    """
    Fetch all configured RSS feeds, filter by date, and deduplicate.

    Returns a list of article dicts:
        {title, url, description, pub_date, sector, guid}
    """
    feeds = config.get("rss_feeds", {})
    days = config.get("filtering", {}).get("days_lookback", 7)
    seen_guids = set()
    articles = []

    logger.info(f"Fetching {len(feeds)} RSS feeds (lookback: {days} days)…")

    for sector, url in feeds.items():
        logger.info(f"  [{sector}] → {url}")
        try:
            feed = feedparser.parse(url)
        except Exception as e:
            logger.error(f"  [{sector}] Failed to parse feed: {e}")
            continue

        count_before = len(articles)
        for entry in feed.entries:
            guid = entry.get("id") or entry.get("guid") or entry.get("link", "")

            # Deduplicate
            if guid in seen_guids:
                continue
            seen_guids.add(guid)

            # Parse publication date
            date_str = entry.get("published") or entry.get("updated", "")
            if not date_str:
                continue
            try:
                pub_date = parse_rss_date(date_str)
            except Exception:
                logger.warning(f"  [{sector}] Skipping entry with unparseable date: {date_str}")
                continue

            # Filter by lookback window
            if not is_within_days(pub_date, days):
                continue

            articles.append({
                "title": entry.get("title", "Untitled"),
                "url": entry.get("link", ""),
                "description": entry.get("summary", ""),
                "pub_date": pub_date.isoformat(),
                "sector": sector,
                "guid": guid,
            })

        added = len(articles) - count_before
        logger.info(f"  [{sector}] → {added} articles within window")

    logger.info(f"Total: {len(articles)} unique articles from the past {days} days")
    return articles


# ── Main (test) ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = load_config()
    articles = fetch_all_feeds(config)

    print(f"\n{'='*70}")
    print(f"  FETCHED {len(articles)} ARTICLES")
    print(f"{'='*70}")

    # Show first 5 articles
    for i, art in enumerate(articles[:5]):
        print(f"\n  [{i+1}] {art['title']}")
        print(f"      Sector:  {art['sector']}")
        print(f"      Date:    {art['pub_date']}")
        print(f"      URL:     {art['url']}")
        print(f"      Desc:    {art['description'][:120]}…")

    # Stats by sector
    from collections import Counter
    sector_counts = Counter(a["sector"] for a in articles)
    print(f"\n  Articles by sector:")
    for sector, count in sector_counts.most_common():
        print(f"    {sector:20s} → {count}")
