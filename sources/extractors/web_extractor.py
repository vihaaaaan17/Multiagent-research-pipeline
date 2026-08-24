"""
sources/extractors/web_extractor.py
---------------------------------------------------------------------
Web Extractor for Noesis Source Intelligence.
Fetches Web page content, strips boilerplate HTML, and extracts headings.
---------------------------------------------------------------------
"""

import re
import urllib.parse
from typing import Dict, Any, List
import requests
from bs4 import BeautifulSoup


def extract_web_content(url: str, timeout: int = 10, max_bytes: int = 5_000_000) -> Dict[str, Any]:
    """
    Fetch and extract clean text, title, and section headings from a Web URL.
    Returns dict:
      {
        "title": str,
        "text": str,
        "sections": [{"title": str, "level": int}],
        "canonical_url": str,
        "extraction_method": str
      }
    """
    parsed = urllib.parse.urlparse(url)
    if not parsed.scheme or parsed.scheme not in ["http", "https"]:
        raise ValueError(f"Invalid URL scheme '{parsed.scheme}'. Only http and https URLs are allowed.")

    # Prevent SSRF to localhost / private networks
    hostname = (parsed.hostname or "").lower()
    if hostname in ["localhost", "127.0.0.1", "::1", "0.0.0.0"] or hostname.startswith("192.168.") or hostname.startswith("10."):
        raise ValueError("Access denied: Private network or localhost URLs are not allowed.")

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
    }

    resp = requests.get(url, headers=headers, timeout=timeout, stream=True)
    resp.raise_for_status()

    # Check content length cap
    content_bytes = bytearray()
    for chunk in resp.iter_content(chunk_size=8192):
        content_bytes.extend(chunk)
        if len(content_bytes) > max_bytes:
            break

    html_text = content_bytes.decode(resp.encoding or "utf-8", errors="replace")
    soup = BeautifulSoup(html_text, "html.parser")

    # Remove script, style, nav, footer, header, form, ad elements
    for tag in soup(["script", "style", "nav", "footer", "header", "form", "iframe", "noscript", "svg"]):
        tag.decompose()

    page_title = soup.title.string.strip() if soup.title and soup.title.string else parsed.netloc

    # Extract headings
    sections: List[Dict[str, Any]] = []
    for h in soup.find_all(["h1", "h2", "h3", "h4"]):
        h_text = h.get_text().strip()
        if h_text and len(h_text) < 100:
            level = int(h.name[1])
            sections.append({"title": h_text, "level": level})

    # Extract main text
    main_node = soup.find("main") or soup.find("article") or soup.find("div", class_=re.compile(r"content|post|article|section", re.I)) or soup.body or soup
    paragraphs = [p.get_text().strip() for p in main_node.find_all(["p", "h1", "h2", "h3", "h4", "li", "span", "blockquote"])]
    clean_paragraphs = [p for p in paragraphs if p and len(p) > 10]
    full_text = "\n\n".join(clean_paragraphs)

    if not full_text or len(full_text) < 40:
        raw_lines = [line.strip() for line in main_node.get_text(separator="\n").splitlines() if line.strip()]
        full_text = "\n\n".join([line for line in raw_lines if len(line) > 10])

    if not full_text:
        full_text = f"Title: {page_title}\nURL: {url}\nContent: Extracted web document from {parsed.netloc}."

    return {
        "title": page_title,
        "text": full_text,
        "sections": sections,
        "canonical_url": resp.url,
        "extraction_method": "web_bs4_cleaner"
    }
