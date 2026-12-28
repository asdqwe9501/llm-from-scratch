"""
한국어 위키피디아 "알찬 글" 카테고리에서 텍스트를 수집합니다.
알찬 글 = Wikipedia 편집자들이 선정한 고품질 긴 문서들.
랜덤 문서보다 훨씬 길어서 적은 API 호출로 많은 텍스트를 얻을 수 있음.

urllib만 사용, 추가 패키지 없음.
"""

import urllib.request
import urllib.parse
import json
import os
import time
import re

os.makedirs("data", exist_ok=True)

API     = "https://ko.wikipedia.org/w/api.php"
TARGET  = 4_500_000   # 목표 바이트 (기존 데이터 포함)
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
                print(f"  재시도 {attempt+1} ({wait}초 대기)...")
                time.sleep(wait)
            else:
                raise


def get_featured_titles():
    """알찬 글 카테고리에서 문서 제목 목록 반환."""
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
    """문서 본문 텍스트 반환."""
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
    # 짧은 영문 괄호 주석 제거
    text = re.sub(r'\([A-Za-z0-9\s,.\-]{1,50}\)', '', text)
    return text.strip()


def long_paragraphs(text):
    """중복 검사에 쓰는 긴 문단(60자 이상) 집합."""
    return {p for p in text.split("\n") if len(p) >= 60}


# ── 기존 데이터 로드 (추가 모드) ──────────────────────
existing_text = ""
if os.path.exists("data/korean.txt"):
    with open("data/korean.txt", "r", encoding="utf-8") as f:
        existing_text = f.read()
    print(f"기존 데이터 로드: {len(existing_text):,}자")

# ── 카테고리 목록 수집 ─────────────────────────────────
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

print("카테고리 목록 수집 중...")
all_titles = []
for cat in ["분류:알찬_글", "분류:좋은_글"]:
    try:
        t = get_category_titles(cat, limit=300)
        print(f"  {cat}: {len(t)}개")
        all_titles.extend(t)
        time.sleep(2)
    except Exception as e:
        print(f"  {cat} 실패: {e}")

# 중복 제거
all_titles = list(dict.fromkeys(all_titles))
print(f"  총 {len(all_titles)}개 (중복 제거 후)")

collected = [existing_text] if existing_text else []
total     = len(existing_text.encode("utf-8"))
seen      = long_paragraphs(existing_text)

print(f"\n본문 수집 시작 (목표: {TARGET:,} bytes, 현재: {total:,} bytes)...")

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
        # 긴 문단의 절반 이상이 이미 있으면 같은 문서로 보고 스킵
        paragraphs = long_paragraphs(text)
        if paragraphs and len(paragraphs & seen) * 2 >= len(paragraphs):
            print(f"  [{i+1}/{len(all_titles)}] '{title}' 중복, 건너뜀")
            time.sleep(1)
            continue
        seen |= paragraphs
        collected.append(text)
        total += len(text.encode("utf-8"))
        print(f"  [{i+1}/{len(all_titles)}] '{title}' +{len(text):,}자 (누적: {total:,} bytes)")
        time.sleep(2)
    except Exception as e:
        print(f"  [{i+1}] '{title}' 실패: {e}")
        time.sleep(5)

full_text = "\n\n".join(collected)

with open("data/korean.txt", "w", encoding="utf-8") as f:
    f.write(full_text)

unique_chars = len(set(full_text))
print(f"\n완료!")
print(f"총 {len(full_text):,}자 저장 -> data/korean.txt")
print(f"고유 문자 수: {unique_chars}")
print(f"\n샘플 (첫 300자):")
print(full_text[:300])
