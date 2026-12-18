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
TARGET  = 1_000_000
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


print("알찬 글 카테고리 목록 수집 중...")
try:
    featured = get_featured_titles()
    print(f"  알찬 글 {len(featured)}개 발견")
except Exception as e:
    # 카테고리 조회 실패 시 잘 알려진 큰 문서들로 대체
    print(f"  카테고리 조회 실패 ({e}), 알려진 문서 목록 사용")
    featured = [
        "대한민국", "서울특별시", "한국어", "한국의 역사", "조선",
        "고려", "신라", "백제", "고구려", "세종대왕", "이순신",
        "한국 전쟁", "일제강점기", "대한민국 임시정부",
        "김치", "한복", "한글", "태권도", "불교", "유교",
        "지구", "태양계", "인공지능", "컴퓨터", "인터넷",
        "물리학", "화학", "생물학", "수학", "철학",
        "제2차 세계 대전", "제1차 세계 대전", "냉전",
        "미국", "중국", "일본", "러시아", "유럽 연합",
        "축구", "야구", "올림픽", "월드컵",
        "베토벤", "모차르트", "레오나르도 다 빈치",
        "셰익스피어", "아인슈타인", "뉴턴",
        "소설", "영화", "음악", "미술",
    ]

collected = []
total     = 0

print(f"\n본문 수집 시작 (목표: {TARGET:,} bytes)...")

for i, title in enumerate(featured):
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
        collected.append(text)
        total += len(text.encode("utf-8"))
        print(f"  [{i+1}/{len(featured)}] '{title}' +{len(text):,}자 (누적: {total:,} bytes)")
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
