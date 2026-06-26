"""
bloomberg_scraper.py — Fetches Bloomberg articles via the mobile API,
generates per-section PDFs, and extracts raw text for LLM processing.

Can be used standalone (generates PDFs only) or imported as a module
by main.py to feed the full pipeline.
"""

import os
import json
import time
import requests
from datetime import datetime, timedelta
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

from utils import setup_logging


logger = setup_logging()


# ── HTML Cleaning ────────────────────────────────────────────────────────────

def clean_html_soup(soup):
    """Clean article HTML (reproduces Calibre's preprocess_html)."""
    for h3 in soup.findAll(['h2', 'h3']):
        h3.name = 'h4'
    for icon in soup.findAll('img', attrs={'class': 'video-player__play-icon'}):
        icon.decompose()
    for div in soup.findAll('div', attrs={'class': 'chart'}):
        nos = div.find('noscript')
        if nos:
            nos.name = 'span'
    for img in soup.findAll('img', attrs={'data-native-src': True}):
        if 'videos' not in img['data-native-src']:
            img['src'] = img['data-native-src']
        else:
            img['src'] = ''
    for img in soup.findAll('img', attrs={'src': lambda x: x and x.endswith(('-1x-1.jpg', '-1x-1.png'))}):
        img['src'] = img['src'].replace('-1x-1', '750x-1')
    return soup


# ── Article Fetching ─────────────────────────────────────────────────────────

def fetch_article_content(api_url, headers):
    """
    Fetch the full content of a single article from the Bloomberg mobile API.
    Returns a tuple: (html_block, plain_text) or (None, None) on failure.
    """
    base_url = api_url.rsplit('/wssmobile/', 1)[0]
    if not base_url:
        base_url = 'https://cdn-mobapi.bloomberg.com'

    try:
        res = requests.get(api_url, headers=headers, timeout=10)
        if res.status_code != 200:
            return None, None
        data = res.json()

        # Build article elements
        title = f'<h1 class="article-title">{data.get("title", "")}</h1>'
        cat = f'<div class="cat">{data["primaryCategory"]}</div>' if data.get('primaryCategory') else ""

        subhead = ""
        if data.get('abstract'):
            subhead = '<div class="subhead"><ul><li>' + '</li><li>'.join(list(data['abstract'])) + '</li></ul></div>'
        elif data.get('summary'):
            subhead = f'<div class="subhead"><p>{data["summary"]}</p></div>'

        auth = ""
        if data.get('byline'):
            dt = datetime.fromtimestamp(data['updatedAt'] + time.timezone)
            auth = f'<p class="auth">By {data["byline"]} | Updated {dt.strftime("%Y-%m-%d %H:%M")}</p>'

        # Fetch article body
        body = ""
        if data.get('type') == 'interactive':
            body += '<p><em>(Interactive article designed for browser)</em></p>'

        story_id = api_url.split('/')[-1]
        body_url = f"{base_url}/wssmobile/v1/bw/news/stories/{story_id}"
        body_res = requests.get(body_url, headers=headers, timeout=10)

        if body_res.status_code == 200:
            body += body_res.json().get('html', '')

        # Lead image
        lede = ""
        if data.get('ledeImage'):
            x = data['ledeImage']
            img_url = x.get('imageURLs', {}).get('default', '')
            if img_url and img_url.rsplit('/', 1)[0] not in body:
                lede = f'<br><img src="{img_url}"><div class="img-caption">{x.get("caption", "")} <i>{x.get("credit", "")}</i></div>\n'

        # Full HTML block
        html_block = f"<div class='article-block'>{cat}{title}{auth}{subhead}{lede}<div class='article-body'>{body}</div></div>"

        # Clean HTML
        soup = BeautifulSoup(html_block, 'html.parser')
        soup = clean_html_soup(soup)

        # Extract plain text for LLM
        plain_text = soup.get_text(separator='\n', strip=True)

        return str(soup), plain_text

    except Exception as e:
        logger.warning(f"      [!] Error downloading article: {e}")
        return None, None


# ── PDF CSS ──────────────────────────────────────────────────────────────────

PDF_CSS = """
@page {
    size: A4;
    margin: 20mm 15mm;
    @bottom-right {
        content: counter(page);
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        font-size: 9pt;
        color: #777;
    }
    @bottom-left {
        content: "Bloomberg Daily News";
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        font-size: 9pt;
        color: #777;
    }
}
body { font-family: 'Georgia', serif; color: #111; line-height: 1.6; font-size: 11pt; }
.main-header { border-bottom: 3px double #000; padding-bottom: 15px; margin-bottom: 40px; text-align: center; }
.main-header h1 { font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 28pt; font-weight: 900; margin: 0; text-transform: uppercase; letter-spacing: -1px; }
.main-header p { font-family: Arial, sans-serif; margin: 5px 0 0 0; color: #555; font-size: 10pt; text-transform: uppercase; letter-spacing: 1px; }

.section-title { font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 16pt; color: #000; border-bottom: 2px solid #000; padding-bottom: 3px; margin-top: 50px; margin-bottom: 25px; text-transform: uppercase; page-break-after: avoid; font-weight: bold; }

.article-block { margin-bottom: 50px; page-break-inside: avoid; border-bottom: 1px dashed #ddd; padding-bottom: 30px; }
.cat { font-family: Arial, sans-serif; font-size: 8pt; color: #ff4500; font-weight: bold; text-transform: uppercase; margin-bottom: 4px; }
h1.article-title { font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 19pt; font-weight: bold; line-height: 1.2; margin: 0 0 8px 0; color: #000; }
.auth { font-family: Arial, sans-serif; font-size: 8.5pt; color: #666; margin-bottom: 15px; }

.subhead { font-style: italic; color: #222; background-color: #fcfcfc; padding: 12px 18px; border-left: 3px solid #ff4500; margin-bottom: 20px; font-size: 10.5pt; }
.subhead ul { margin: 0; padding-left: 15px; }

.article-body p { margin: 0 0 14px 0; text-align: justify; }
h4 { font-family: Arial, sans-serif; font-size: 12pt; margin: 25px 0 10px 0; font-weight: bold; }
img { max-width: 100%; height: auto; display: block; margin: 15px auto; }
.img-caption { font-family: Arial, sans-serif; font-size: 8.5pt; text-align: center; color: #666; margin-top: -10px; margin-bottom: 15px; }
"""


# ── Core Function ────────────────────────────────────────────────────────────

def fetch_bloomberg_sections(config: dict) -> dict:
    """
    Fetch all Bloomberg sections, generate PDFs, and extract raw text.

    Returns a dict keyed by section name:
        {
            "Technology": {
                "section_title": "Technology",
                "article_count": 12,
                "articles": [{"title": ..., "text": ...}, ...],
                "raw_text": "... concatenated plain text ...",
                "pdf_path": "output/pdfs/Bloomberg_Technology_2026-06-26.pdf"
            },
            ...
        }
    """
    bloomberg_cfg = config.get("bloomberg", {})
    output_cfg = config.get("output", {})

    base_url = bloomberg_cfg.get("base_url", "https://cdn-mobapi.bloomberg.com")
    user_agent = bloomberg_cfg.get("user_agent",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36")
    oldest_days = bloomberg_cfg.get("oldest_article_days", 1.0)

    headers = {'User-Agent': user_agent}
    pdf_dir = output_cfg.get("pdf_dir", "output/pdfs")
    os.makedirs(pdf_dir, exist_ok=True)

    logger.info("[*] Connecting to Bloomberg Mobile API...")
    nav_url = f"{base_url}/wssmobile/v1/navigation/bloomberg_app/search-v2"
    res = requests.get(nav_url, headers=headers)

    if res.status_code != 200:
        logger.error("[-] Unable to fetch Bloomberg navigation index.")
        return {}

    sec_data = res.json().get('searchNav', [])
    date_str = datetime.now().strftime('%d/%m/%Y')
    date_file = datetime.now().strftime('%Y-%m-%d')

    sections_data = {}

    logger.info("[*] Initializing Playwright for PDF generation...")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)

        for i in sec_data:
            for sects in i.get('items', []):
                section_title = sects['title']
                sec_slug = sects['links']['self']['href']

                art_res = requests.get(base_url + sec_slug, headers=headers)
                if art_res.status_code != 200:
                    continue

                section_html = ""
                section_articles = []
                section_texts = []
                articles_compiled_count = 0

                modules = art_res.json().get('modules', [])
                for arts in modules:
                    if arts.get('stories'):
                        for x in arts['stories']:
                            if x.get('type') in {'article', 'interactive'}:
                                # Date filter (last N days only)
                                dt = datetime.fromtimestamp(x['published'] + time.timezone)
                                if (datetime.now() - dt) > timedelta(days=oldest_days):
                                    continue

                                logger.info(f"[+] Downloading ({section_title}): {x['title']}")
                                story_url = f"{base_url}/wssmobile/v1/stories/{x['internalID']}"

                                article_html, article_text = fetch_article_content(story_url, headers)

                                if article_html and article_text:
                                    section_html += article_html
                                    section_articles.append({
                                        "title": x['title'],
                                        "text": article_text,
                                        "published": dt.isoformat(),
                                    })
                                    section_texts.append(
                                        f"--- {x['title']} ---\n{article_text}"
                                    )
                                    articles_compiled_count += 1

                # Generate PDF and store data if section has articles
                if articles_compiled_count > 0:
                    safe_title = "".join(
                        c for c in section_title if c.isalnum() or c in (' ', '_', '-')
                    ).strip().replace(' ', '_')
                    pdf_filename = f"Bloomberg_{safe_title}_{date_file}.pdf"
                    pdf_path = os.path.join(pdf_dir, pdf_filename)

                    html_content = f"<html><head><meta charset='utf-8'><style>{PDF_CSS}</style></head><body>"
                    html_content += f"<div class='main-header'><h1>Bloomberg</h1><p>Section: {section_title} — {date_str}</p></div>"
                    html_content += f"<div class='section-title'>{section_title}</div>"
                    html_content += section_html
                    html_content += "</body></html>"

                    logger.info(f"[*] Creating PDF for section '{section_title}' ({articles_compiled_count} articles)...")
                    page = browser.new_page()
                    page.set_content(html_content)
                    page.wait_for_timeout(1000)
                    page.pdf(
                        path=pdf_path,
                        format="A4",
                        print_background=True,
                        margin={"top": "20mm", "bottom": "20mm", "left": "15mm", "right": "15mm"}
                    )
                    page.close()
                    logger.info(f"[+] PDF saved: {pdf_path}")

                    # Store structured section data
                    sections_data[section_title] = {
                        "section_title": section_title,
                        "article_count": articles_compiled_count,
                        "articles": section_articles,
                        "raw_text": "\n\n".join(section_texts),
                        "pdf_path": pdf_path,
                    }

        browser.close()

    logger.info(f"[*] Done — {len(sections_data)} sections with articles fetched.")
    return sections_data


# ── Standalone Entry Point ───────────────────────────────────────────────────

if __name__ == "__main__":
    from utils import load_config
    config = load_config()
    sections = fetch_bloomberg_sections(config)

    print(f"\n{'='*60}")
    print(f"  BLOOMBERG SCRAPER — RESULTS")
    print(f"{'='*60}")
    for name, data in sections.items():
        print(f"\n  [{name}] → {data['article_count']} articles")
        print(f"    PDF:  {data['pdf_path']}")
        print(f"    Text: {len(data['raw_text']):,} characters")
