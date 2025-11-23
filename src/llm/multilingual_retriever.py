import os
import json
from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .language_utils import normalize_text, extract_active_keywords

# 정책 JSON 디렉토리 (프로젝트 루트 기준)
POLICY_DIR = os.path.join("data", "policies", "structured")

# 간단한 캐시 (레이어별 전체 룰 메모리 보관)
_POLICY_CACHE = {
    "P": None,
    "C": None,
}


def _load_policy_files(layer: str):
    """
    layer == 'P' → *_p.json
    layer == 'C' → *_c.json
    """
    results = []
    if not os.path.isdir(POLICY_DIR):
        print(f"[WARN] POLICY_DIR not found: {POLICY_DIR}")
        return results

    for fname in os.listdir(POLICY_DIR):
        if not fname.endswith(".json"):
            continue

        if layer == "P" and "_p" not in fname:
            continue
        if layer == "C" and "_c" not in fname:
            continue

        path = os.path.join(POLICY_DIR, fname)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                results.append((fname, data))
        except Exception as e:
            print(f"[WARN] Failed loading {fname}: {e}")

    return results


def _normalize_rules(fname: str, rules_raw: list):
    """
    JSON 구조가
      - [{ "id": "xx", "content": "..." }, ...]
      - ["문장1", "문장2", ...]
    둘 다 되는 것을 지원.
    """
    normalized = []
    for idx, rule in enumerate(rules_raw):

        # dict 형태
        if isinstance(rule, dict):
            rid = rule.get("id", f"{fname}_{idx}")
            content = rule.get("content", "")
            normalized.append(
                {
                    "id": rid,
                    "content": normalize_text(content),
                    "file": fname,
                }
            )
            continue

        # 문자열 형태
        if isinstance(rule, str):
            rid = f"{fname}_{idx}"
            normalized.append(
                {
                    "id": rid,
                    "content": normalize_text(rule),
                    "file": fname,
                }
            )
            continue

        # 그 외는 스킵
        continue

    return normalized


def _build_policy_cache(layer: str):
    """
    layer별 전체 정책 룰을 메모리에 로딩해서 캐시에 저장.
    """
    global _POLICY_CACHE

    loaded = _load_policy_files(layer)
    all_rules = []

    for fname, rules_raw in loaded:
        normalized = _normalize_rules(fname, rules_raw)
        all_rules.extend(normalized)

    _POLICY_CACHE[layer] = all_rules
    print(f"[Retriever] Loaded {len(all_rules)} rules for layer={layer}")


def get_all_rules(layer: str):
    """
    layer('P'/'C')에 해당하는 모든 룰을 반환.
    캐시에 없으면 로딩.
    """
    global _POLICY_CACHE
    if _POLICY_CACHE.get(layer) is None:
        _build_policy_cache(layer)
    return _POLICY_CACHE[layer] or []


def retrieve_relevant_rules(
    citizen_msg: str,
    state_desc: str,
    layer: str = "P",
    top_k: int = 8,
) -> List[Tuple[float, dict]]:
    """
    다국어 키워드 + TF-IDF 기반의 단순 Retrieval.
    반환: [(score, rule_dict), ...] 상위 top_k개
      - rule_dict: { "id": ..., "content": ..., "file": ... }
    """
    rules = get_all_rules(layer)
    if not rules:
        return []

    query_text = normalize_text(citizen_msg + " " + state_desc)
    active_terms = extract_active_keywords(query_text)

    # 1) 키워드 기반 점수
    keyword_scores = []
    for rule in rules:
        score = 0
        content_lower = rule["content"].lower()
        for t in active_terms:
            if t.lower() in content_lower:
                score += 1
        keyword_scores.append(score)

    # 키워드 매칭이 하나라도 있으면 → 그걸 우선으로 사용
    if any(s > 0 for s in keyword_scores):
        scored = [
            (keyword_scores[idx], rules[idx])
            for idx in range(len(rules))
            if keyword_scores[idx] > 0
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]

    # 2) 키워드 매칭이 전혀 없으면 → TF-IDF 기반 유사도 사용
    corpus = [r["content"] for r in rules]
    vectorizer = TfidfVectorizer(max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(corpus + [query_text])

    query_vec = tfidf_matrix[-1]  # 마지막이 query
    corpus_vecs = tfidf_matrix[:-1]

    cosine_similarities = linear_kernel(query_vec, corpus_vecs).flatten()
    ranked_indices = cosine_similarities.argsort()[::-1]

    results = []
    for idx in ranked_indices[:top_k]:
        score = float(cosine_similarities[idx])
        results.append((score, rules[idx]))

    return results
