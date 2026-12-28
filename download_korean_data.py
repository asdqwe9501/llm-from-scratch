"""
Collects text from the "featured" and "good" article categories of Korean Wikipedia.
These are long, high-quality articles selected by Wikipedia editors.
They are much longer than random articles, so few API calls yield a lot of text.

Uses only urllib, no extra packages.
"""

import urllib.request
import urllib.parse
import json
import os
import time
import re

os.makedirs("data", exist_ok=True)

API     = "https://ko.wikipedia.org/w/api.php"
TARGET  = 4_500_000   # target size in bytes (including existing data)
HEADERS = {"User-Agent": "llm-edu-bot/1.0 (educational; contact: test@example.com)"}


def api_get(params, retry=3):
    url = f"{API}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers=HEADERS)
    for attempt in range(retry):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read())
        except Exception as e:
            if attempt < retry - 1:
                wait = (attempt + 1) * 5
                print(f"  retry {attempt+1} (waiting {wait}s)...")
                time.sleep(wait)
            else:
                raise


def get_featured_titles():
    """Return the list of article titles in the featured-article category."""
    titles = []
    cmcontinue = None
    while len(titles) < 200:
        params = {
            "action":    "query",
            "list":      "categorymembers",
            "cmtitle":   "분류:알찬_글",
            "cmtype":    "page",
            "cmlimit":   "50",
            "format":    "json",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        data = api_get(params)
        members = data["query"]["categorymembers"]
        titles.extend(m["title"] for m in members)
        if "continue" not in data:
            break
        cmcontinue = data["continue"]["cmcontinue"]
        time.sleep(2)
    return titles


def fetch_text(title):
    """Return the plain text of an article."""
    data = api_get({
        "action":          "query",
        "prop":            "extracts",
        "explaintext":     "true",
        "exsectionformat": "plain",
        "titles":          title,
        "format":          "json",
    })
    pages = data["query"]["pages"]
    page  = next(iter(pages.values()))
    return page.get("extract", "") or ""


def clean(text):
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'={2,}[^=]*={2,}', '', text)
    # Remove short parentheticals in Latin letters
    text = re.sub(r'\([A-Za-z0-9\s,.\-]{1,50}\)', '', text)
    return text.strip()


def long_paragraphs(text):
    """Set of long paragraphs (60+ characters), used to detect duplicates."""
    return {p for p in text.split("\n") if len(p) >= 60}


# ── Load existing data (append mode) ──────────────────
existing_text = ""
if os.path.exists("data/korean.txt"):
    with open("data/korean.txt", "r", encoding="utf-8") as f:
        existing_text = f.read()
    print(f"Loaded existing data: {len(existing_text):,} characters")

# ── Collect the article lists ─────────────────────────
def get_category_titles(category, limit=200):
    titles = []
    cmcontinue = None
    while len(titles) < limit:
        params = {"action": "query", "list": "categorymembers",
                  "cmtitle": category, "cmtype": "page",
                  "cmlimit": "50", "format": "json"}
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        try:
            data = api_get(params)
            titles.extend(m["title"] for m in data["query"]["categorymembers"])
            if "continue" not in data:
                break
            cmcontinue = data["continue"]["cmcontinue"]
            time.sleep(2)
        except Exception:
            break
    return titles

print("Collecting category lists...")
all_titles = []
for cat in ["분류:알찬_글", "분류:좋은_글"]:  # featured articles, good articles
    try:
        t = get_category_titles(cat, limit=300)
        print(f"  {cat}: {len(t)} articles")
        all_titles.extend(t)
        time.sleep(2)
    except Exception as e:
        print(f"  {cat} failed: {e}")

# Remove duplicates
all_titles = list(dict.fromkeys(all_titles))
print(f"  {len(all_titles)} total (after removing duplicates)")

collected = [existing_text] if existing_text else []
total     = len(existing_text.encode("utf-8"))
seen      = long_paragraphs(existing_text)

print(f"\nCollecting article text (target: {TARGET:,} bytes, current: {total:,} bytes)...")

for i, title in enumerate(all_titles):
    if total >= TARGET:
        break
    try:
        raw  = fetch_text(title)
        if len(raw) < 500:
            time.sleep(1)
            continue
        text = clean(raw)
        if len(text) < 300:
            time.sleep(1)
            continue
        # If at least half of the long paragraphs already exist, treat it as the same article and skip
        paragraphs = long_paragraphs(text)
        if paragraphs and len(paragraphs & seen) * 2 >= len(paragraphs):
            print(f"  [{i+1}/{len(all_titles)}] '{title}' duplicate, skipped")
            time.sleep(1)
            continue
        seen |= paragraphs
        collected.append(text)
        total += len(text.encode("utf-8"))
        print(f"  [{i+1}/{len(all_titles)}] '{title}' +{len(text):,} characters (total: {total:,} bytes)")
        time.sleep(2)
    except Exception as e:
        print(f"  [{i+1}] '{title}' failed: {e}")
        time.sleep(5)

full_text = "\n\n".join(collected)

with open("data/korean.txt", "w", encoding="utf-8") as f:
    f.write(full_text)

unique_chars = len(set(full_text))
print(f"\nDone!")
print(f"Saved {len(full_text):,} characters -> data/korean.txt")
print(f"Unique characters: {unique_chars}")
print(f"\nSample (first 300 characters):")
print(full_text[:300])
