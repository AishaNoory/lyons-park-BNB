import os
import re
import time
import uuid
import logging
from urllib.parse import urljoin, urlparse, urldefrag
from concurrent.futures import ThreadPoolExecutor

import requests
from bs4 import BeautifulSoup
import html2text
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

# Configure logging FIRST - see earlier fix. Any logging call before this
# would silently lock in WARNING-only output for the whole script.
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
    logging.info("PyMuPDF is available - will extract links from PDFs")
except ImportError:
    PYMUPDF_AVAILABLE = False
    logging.warning("PyMuPDF not installed. Install with: pip install pymupdf")

# --- Configuration ---
# Each of these is treated as a single listing page, not a site to crawl -
# OTA/vacation-rental sites don't have "sub-pages" worth following from a
# listing, and letting the crawler wander the domain would pull in
# thousands of unrelated listings.
SEED_URLS = [
    "https://www.bedroomvillas.com/property/lyons-park-two-bedroom-apartment-two/HA-3213844530",
    "https://www.agoda.com/en-ie/lyons-park-apartments-h60242192/hotel/kampala-ug.html",
    "https://www.vacationcottage.com/property/lyons-park-apartments/EP-105243199",
    "https://www.bookabach.co.nz/holiday-accommodation/p3844530vb",
]

SAVE_DIR = r"/mnt/c/Users/user/Desktop/My_Projects/NARA/LyonsPark-BNB/Data"

DOCUMENT_EXTENSIONS = [
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".zip", ".rar"
]
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"]

# Minimum rendered pixel size for an image to be considered "real" content
# rather than an icon, logo, or 1x1 tracking pixel.
MIN_IMAGE_DIMENSION = 150

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

session = requests.Session()
session.headers.update(HEADERS)

html_converter = html2text.HTML2Text()
html_converter.ignore_links = False
html_converter.ignore_images = False
html_converter.body_width = 0


# --- Helpers ---
def normalize_url(url, keep_query=False):
    url = urldefrag(url)[0]
    if not keep_query:
        url = url.split("?")[0]
    return url


def safe_domain_folder(url):
    """One subfolder per source site, so the 4 listings don't collide/overwrite."""
    netloc = urlparse(url).netloc.replace("www.", "")
    return re.sub(r"[^a-zA-Z0-9._-]", "_", netloc)


def generate_filename_from_url(url, extension=".md"):
    parsed = urlparse(url)
    path = parsed.path.strip("/") or "index"
    filename = re.sub(r'[<>:"/\\|?*]', "_", path).replace("-", "_")
    filename = filename.split("?")[0].split("#")[0]
    if len(filename) > 100:
        filename = filename[:92] + "_" + uuid.uuid4().hex[:8]
    if not filename.endswith(extension):
        filename += extension
    return filename


def extract_metadata(soup, url):
    metadata = {"title": "", "description": "", "keywords": "", "url": url}
    title_tag = soup.find("title")
    if title_tag:
        metadata["title"] = title_tag.get_text().strip()
    meta_desc = soup.find("meta", attrs={"name": "description"})
    if meta_desc and meta_desc.get("content"):
        metadata["description"] = meta_desc.get("content").strip()
    meta_keywords = soup.find("meta", attrs={"name": "keywords"})
    if meta_keywords and meta_keywords.get("content"):
        metadata["keywords"] = meta_keywords.get("content").strip()
    return metadata


def html_to_markdown(html_content, url):
    soup = BeautifulSoup(html_content, "html.parser")
    for element in soup(["script", "style", "nav", "footer", "header"]):
        element.decompose()
    metadata = extract_metadata(soup, url)
    markdown_content = html_converter.handle(str(soup))
    escaped_title = metadata["title"].replace('"', '\\"')
    escaped_desc = metadata["description"].replace('"', '\\"')
    escaped_keywords = metadata["keywords"].replace('"', '\\"')
    frontmatter = f"""---
title: "{escaped_title}"
source: "{url}"
description: "{escaped_desc}"
keywords: "{escaped_keywords}"
date_crawled: "{time.strftime('%Y-%m-%d %H:%M:%S')}"
---

"""
    return frontmatter + markdown_content


def guess_extension(response):
    ct = response.headers.get("content-type", "").lower()
    if "pdf" in ct:
        return ".pdf"
    if "word" in ct or "msword" in ct:
        return ".docx"
    if "excel" in ct or "sheet" in ct:
        return ".xlsx"
    if "powerpoint" in ct or "presentation" in ct:
        return ".pptx"
    if "jpeg" in ct:
        return ".jpg"
    if "png" in ct:
        return ".png"
    if "webp" in ct:
        return ".webp"
    return ".bin"


def download_binary(url, directory, referer):
    os.makedirs(directory, exist_ok=True)
    try:
        # Referer matters - many CDNs 403 requests that don't look like
        # they came from the actual listing page (hotlink protection).
        headers = dict(HEADERS)
        headers["Referer"] = referer
        response = session.get(url, headers=headers, timeout=15)
        response.raise_for_status()

        filename = os.path.basename(urlparse(url).path)
        if not filename or "." not in filename:
            filename = f"file_{uuid.uuid4().hex[:10]}{guess_extension(response)}"

        filepath = os.path.join(directory, filename)
        with open(filepath, "wb") as f:
            f.write(response.content)
        logging.info(f"Downloaded: {url} -> {filepath}")
        return True
    except Exception as e:
        logging.error(f"Failed to download {url}: {e}")
        return False


def extract_links_from_pdf(filepath):
    if not PYMUPDF_AVAILABLE:
        return set()
    links = set()
    try:
        with fitz.open(filepath) as doc:
            for page in doc:
                for link in page.get_links():
                    uri = link.get("uri", "")
                    if isinstance(uri, str) and uri.startswith(("http://", "https://")):
                        links.add(normalize_url(uri))
        return links
    except Exception as e:
        logging.warning(f"Could not extract links from PDF {filepath}: {e}")
        return set()


# --- Rendering ---
def render_page(browser, url, scroll_passes=8, scroll_wait_ms=600):
    """
    Loads the page in a real browser, scrolls it to trigger lazy-loaded
    galleries, then returns (rendered_html, image_urls, document_urls).
    This is what plain requests/BeautifulSoup can't do - JS-injected
    content simply doesn't exist in the raw HTML they see.
    """
    page = browser.new_page(user_agent=HEADERS["User-Agent"])
    images = set()
    documents = set()

    try:
        page.goto(url, wait_until="domcontentloaded", timeout=30000)
        try:
            page.wait_for_load_state("networkidle", timeout=10000)
        except PlaywrightTimeoutError:
            # Some sites never go fully idle (polling scripts, ads, etc.)
            # - that's fine, we proceed with what's loaded so far.
            pass

        # Scroll incrementally so lazy-loaded images actually fire.
        for _ in range(scroll_passes):
            page.evaluate("window.scrollBy(0, window.innerHeight)")
            page.wait_for_timeout(scroll_wait_ms)

        # Pull real, meaningfully-sized images directly from the rendered
        # DOM (naturalWidth/naturalHeight), not from raw HTML - this
        # catches JS-injected gallery images and skips icons/tracking
        # pixels regardless of which domain/CDN they're served from.
        img_data = page.evaluate(
            """
            () => Array.from(document.images).map(img => ({
                src: img.currentSrc || img.src,
                w: img.naturalWidth,
                h: img.naturalHeight
            }))
            """
        )
        for item in img_data:
            src = item.get("src") or ""
            if not src.startswith(("http://", "https://")):
                continue
            if item.get("w", 0) >= MIN_IMAGE_DIMENSION and item.get("h", 0) >= MIN_IMAGE_DIMENSION:
                images.add(normalize_url(src, keep_query=True))

        html_content = page.content()
        soup = BeautifulSoup(html_content, "html.parser")
        for link in soup.find_all("a", href=True):
            href = normalize_url(urljoin(url, link["href"]))
            if any(href.lower().endswith(ext) for ext in DOCUMENT_EXTENSIONS):
                documents.add(href)

        return html_content, images, documents

    except PlaywrightTimeoutError:
        logging.error(f"Timed out loading {url}")
        return None, set(), set()
    except Exception as e:
        logging.error(f"Failed to render {url}: {e}")
        return None, set(), set()
    finally:
        page.close()


def process_seed(browser, url):
    logging.info(f"Rendering: {url}")
    html_content, images, documents = render_page(browser, url)

    if not html_content:
        logging.warning(f"Skipping {url} - no content retrieved (site may be blocking automated access)")
        return 0, 0, 0

    domain_folder = safe_domain_folder(url)
    markdown_dir = os.path.join(SAVE_DIR, "markdown", domain_folder)
    images_dir = os.path.join(SAVE_DIR, "images", domain_folder)
    documents_dir = os.path.join(SAVE_DIR, "documents", domain_folder)

    os.makedirs(markdown_dir, exist_ok=True)
    md_success = 0
    try:
        markdown_content = html_to_markdown(html_content, url)
        filepath = os.path.join(markdown_dir, generate_filename_from_url(url))
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(markdown_content)
        logging.info(f"Converted: {url} -> {filepath}")
        md_success = 1
    except Exception as e:
        logging.error(f"Failed to convert {url} to markdown: {e}")

    logging.info(f"Found {len(images)} image(s) and {len(documents)} document(s) on {url}")

    img_success = 0
    if images:
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = executor.map(lambda i: download_binary(i, images_dir, url), images)
            img_success = sum(1 for r in results if r)

    doc_success = 0
    if documents:
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = executor.map(lambda d: download_binary(d, documents_dir, url), documents)
            doc_success = sum(1 for r in results if r)

        # Any PDFs may themselves contain further useful links (floor
        # plans, brochures) - just log them, don't auto-download to
        # avoid an unbounded chain.
        for fname in os.listdir(documents_dir) if os.path.isdir(documents_dir) else []:
            if fname.lower().endswith(".pdf"):
                extra = extract_links_from_pdf(os.path.join(documents_dir, fname))
                if extra:
                    logging.info(f"  -> {len(extra)} additional link(s) found inside {fname}")

    return md_success, img_success, doc_success


def main():
    start_time = time.time()
    logging.info("Starting render-based crawl and download...")

    totals = {"pages": 0, "images": 0, "documents": 0}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            for url in SEED_URLS:
                md, img, doc = process_seed(browser, url)
                totals["pages"] += md
                totals["images"] += img
                totals["documents"] += doc
                time.sleep(2)  # small courtesy delay between different sites
        finally:
            browser.close()

    elapsed = time.time() - start_time
    logging.info(f"Done in {elapsed:.2f}s. Pages saved: {totals['pages']}/{len(SEED_URLS)} | "
                 f"Images: {totals['images']} | Documents: {totals['documents']}")


if __name__ == "__main__":
    main()