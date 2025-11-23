"""
policy_parser.py
v1.1: raw 텍스트 → 언어별 문장 리스트 JSON 변환

- 파일명으로 언어/레이어(P/C) 추론
  * jp_manual_*  -> lang = "ja"
  * kr_manual_*  -> lang = "ko"
  * us_manual_*  -> lang = "en"

- 일본어: 전각 마침표(。！？) 중심으로 분리
- 한/영: 줄 단위 + . ! ? 기반 분리
"""

from pathlib import Path
import json
import re
from typing import List, Dict


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "policies" / "raw"
STRUCTURED_DIR = ROOT / "data" / "policies" / "structured"


def detect_lang(name: str) -> str:
    if name.startswith("jp_"):
        return "ja"
    if name.startswith("kr_"):
        return "ko"
    if name.startswith("us_"):
        return "en"
    return "unknown"


def clean_text(text: str) -> str:
    # 페이지 번호, 중복 공백 등 최소 정리
    # (너무 공격적으로 지우면 안 되니까 아주 보수적으로)
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return text


def split_ja(text: str) -> List[str]:
    """
    일본어용 간단한 문장 분리:
    - 。 ！ ？ (전각) 기준
    - 문장 끝 기호는 그대로 유지
    """
    # 줄바꿈을 공백으로 합치되, 빈줄은 단락 구분으로 유지할 수도 있지만
    # 일단은 하나의 연속 텍스트로 본다.
    text = text.replace("\n", "")
    # 구분자 뒤에 특수 토큰 붙여서 split 후 복원
    for p in ["。", "！", "？"]:
        text = text.replace(p, p + "<SPLIT>")
    chunks = text.split("<SPLIT>")
    sentences = []
    for c in chunks:
        c = c.strip()
        if len(c) < 3:
            continue
        # 마지막 문장부호가 사라졌으면 하나 붙여주지 않음 (이미 포함되어 있으니까 위에서)
        sentences.append(c)
    return sentences


def split_ko_en(text: str) -> List[str]:
    """
    한국어/영어용 문장 분리:
    - 먼저 빈 줄 기준으로 큰 블록 나누고
    - 각 블록 내부에서 . ! ? 기준으로 분리
    """
    lines = text.split("\n")
    blocks: List[str] = []
    buf: List[str] = []

    for line in lines:
        line = line.strip()
        if not line:
            # 빈 줄 → 하나의 블록 종료
            if buf:
                blocks.append(" ".join(buf))
                buf = []
            continue
        buf.append(line)
    if buf:
        blocks.append(" ".join(buf))

    sentences: List[str] = []
    for blk in blocks:
        # 너무 짧은 블록은 제목/헤더인 경우가 많으니 스킵
        if len(blk) < 10:
            continue

        # 대문자+숫자 비율이 너무 높으면 헤더일 수 있으니 스킵 (영문 목차 등)
        letters = re.sub(r"[^A-Za-z]", "", blk)
        if letters and sum(1 for ch in letters if ch.isupper()) / len(letters) > 0.8:
            continue

        # . ! ? 기준 분리 (lookbehind 사용, 기호는 유지)
        parts = re.split(r"(?<=[\.!?])\s+", blk)
        for p in parts:
            s = p.strip()
            if len(s) < 5:
                continue
            sentences.append(s)

    return sentences


def simple_sentence_split(text: str, lang: str) -> List[str]:
    text = clean_text(text)

    if lang == "ja":
        return split_ja(text)
    elif lang in ("ko", "en"):
        return split_ko_en(text)
    else:
        # fallback: 아주 단순한 splitter
        parts = re.split(r"(?<=[\.!?。！？])\s+", text)
        return [p.strip() for p in parts if len(p.strip()) > 5]


def parse_file(file_path: Path) -> Dict:
    """
    raw 텍스트 파일을 읽고 문장 리스트로 변환
    """
    name = file_path.stem  # e.g., jp_manual_p
    layer = "P" if name.endswith("_p") else "C"
    lang = detect_lang(name)

    with open(file_path, "r", encoding="utf-8") as f:
        raw = f.read()

    sentences = simple_sentence_split(raw, lang)

    data: Dict = {
        "source": name,
        "layer": layer,
        "lang": lang,
        "rules": []
    }

    for idx, s in enumerate(sentences):
        rule_id = f"{name}_{idx:04d}"
        data["rules"].append({
            "id": rule_id,
            "text": s
        })

    return data


def run_parser() -> None:
    print("=== Policy Parser v1.1 (multilingual) ===")
    print("RAW DIR:", RAW_DIR)

    if not RAW_DIR.exists():
        print("[ERROR] Raw directory does not exist.")
        return

    STRUCTURED_DIR.mkdir(exist_ok=True)

    files = list(RAW_DIR.glob("*.txt"))
    if not files:
        print("[WARNING] No raw txt files found.")
        return

    for f in files:
        print(f"Parsing:", f.name)
        parsed = parse_file(f)
        out_path = STRUCTURED_DIR / f"{parsed['source']}.json"
        with open(out_path, "w", encoding="utf-8") as out:
            json.dump(parsed, out, ensure_ascii=False, indent=2)
        print("  → Saved:", out_path.name, f"(rules: {len(parsed['rules'])})")

    print("\nParsing finished.")


if __name__ == "__main__":
    run_parser()
