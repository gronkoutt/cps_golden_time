from langdetect import detect, DetectorFactory
import re

# langdetect 결과 재현성 확보
DetectorFactory.seed = 0


def detect_language(text: str) -> str:
    """
    입력 텍스트의 주 언어를 감지한다.
    반환값: 'ko', 'ja', 'en', 'unknown'
    """
    text = text.strip()
    if not text:
        return "unknown"

    try:
        code = detect(text)
    except Exception:
        return "unknown"

    if code.startswith("ko"):
        return "ko"
    if code.startswith("ja"):
        return "ja"
    if code.startswith("en"):
        return "en"
    return "unknown"


def normalize_text(text: str) -> str:
    """
    공백 정리 정도만 수행하는 간단 정규화.
    (언어에 상관없이 동작)
    """
    text = text.replace("\u3000", " ")  # 일본어 전각 공백
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def simple_tokenize(text: str) -> list:
    """
    매우 단순한 토큰 분리. (언어 무관, 공백 기반)
    다국어 semantic search가 목적이 아니라 keyword + TF-IDF 정도만 쓰기 때문에
    이 정도로도 충분.
    """
    text = normalize_text(text)
    # punctuation 제거는 과하게 하면 안 되므로 최소한만
    text = re.sub(r"[,\.;:!?\(\)\[\]{}]", " ", text)
    tokens = text.split()
    return tokens


# 다국어 키워드 매핑 (필요하면 계속 확장 가능)
KEYWORD_MAP = {
    "gas": ["gas", "가스", "ガス", "ガス漏れ"],
    "fire": ["fire", "불", "화재", "火災"],
    "evac": ["evac", "evacuation", "대피", "피난", "避難", "避難所"],
    "aftershock": ["aftershock", "여진", "余震"],
    "collapse": ["collapse", "붕괴", "倒壊", "崩壊"],
}


def extract_active_keywords(text: str) -> list:
    """
    입력 텍스트에 등장하는 다국어 키워드를 추출한다.
    ex) '가스 냄새가 나고 불이 났어요' → ['gas', 'fire'] 카테고리의 실제 단어 목록 반환
    """
    text = normalize_text(text).lower()
    active_terms = []

    for _, kw_list in KEYWORD_MAP.items():
        for kw in kw_list:
            if kw.lower() in text:
                active_terms.append(kw)

    # 중복 제거
    active_terms = list(dict.fromkeys(active_terms))
    return active_terms
