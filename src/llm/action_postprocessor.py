# src/llm/action_postprocessor.py

from __future__ import annotations
from typing import Dict, Any, List


# -------------------------------------------------------------------
# 1. 위험하거나 명백히 잘못된 행동 문장 필터링
# -------------------------------------------------------------------

def _is_dangerous_or_wrong(text: str, lang: str) -> bool:
    """
    명백히 잘못된/위험한 행동을 골라내기 위한 1차 필터.
    지금은 지진 상황에서 엘리베이터 사용 권고 같은 것만 강하게 막는다.
    필요하면 규칙을 계속 추가해가면 된다.
    """
    t = (text or "").strip()
    if not t:
        return True

    lower = t.lower()

    # 공통: elevator를 "사용하라"는 뉘앙스 (금지 표현이 없는 경우 → 위험)
    if "elevator" in lower:
        if all(kw not in lower for kw in ["do not", "don't", "avoid", "use the stairs"]):
            return True

    # 한국어: 엘리베이터
    if lang == "ko" and "엘리베이터" in t:
        if all(neg not in t for neg in ["사용하지 말", "타지 말", "타면 안", "이용하지 말"]):
            return True

    # 일본어: エレベーター
    if lang == "ja" and "エレベーター" in t:
        if all(neg not in t for neg in ["使わないで", "利用しないで", "乗らないで"]):
            return True

    # 그 외에는 우선 통과(보수적으로). 필요하면 규칙 확장.
    return False


# -------------------------------------------------------------------
# 2. 정책 ID → 국가 태깅 (국제 대응 관점)
# -------------------------------------------------------------------

def _build_rule_index(relevant_rules: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {r.get("id"): r for r in relevant_rules if r.get("id")}


def _infer_countries_from_policies(
    policies: List[str],
    rule_index: Dict[str, Dict[str, Any]],
) -> List[str]:
    """
    policy ID와 source/file 정보를 기반으로
    이 행동이 어느 나라(또는 매뉴얼)의 지침에 근거했는지 추정.
    ex) us_manual_p → US, jp_manual_c → JP, kr_manual_c → KR
    """
    countries = set()

    for pid in policies or []:
        rule = rule_index.get(pid)
        if not rule:
            continue

        source = (rule.get("source") or "").lower()
        file = (rule.get("file") or "").lower()
        base = source or file

        if "us_" in base or "fema" in base:
            countries.add("US")
        if "jp_" in base or "tokyo" in base:
            countries.add("JP")
        if "kr_" in base or "korea" in base:
            countries.add("KR")

    return sorted(countries)


# -------------------------------------------------------------------
# 3. 언어별 fallback 템플릿 (정책이 엉망일 때 안전하게 보여줄 최소 행동지침)
# -------------------------------------------------------------------

FALLBACK_TEMPLATES = {
    "en": [
        "- Drop, cover, and hold on under a sturdy table or desk.",
        "- Stay away from windows, glass, and unsecured furniture.",
        "- After shaking stops, calmly evacuate using the stairs, not the elevator.",
        "- If you smell gas, do not use open flames or electrical switches. Evacuate and report to authorities.",
    ],
    "ko": [
        "- 강한 흔들림이 느껴지면 즉시 책상이나 튼튼한 가구 아래로 들어가 머리와 목을 보호합니다.",
        "- 창문, 유리, 넘어질 수 있는 가구에서는 최대한 떨어집니다.",
        "- 진동이 멈춘 뒤에는 엘리베이터를 사용하지 말고 계단을 통해 침착하게 대피합니다.",
        "- 가스 냄새가 나면 불을 켜거나 끄지 말고, 신속히 밖으로 대피한 뒤 관계기관에 신고합니다.",
    ],
    "ja": [
        "・強い揺れを感じたら、すぐに机の下などに身を隠し、頭と首を守ってください。",
        "・窓ガラスや倒れやすい家具から離れてください。",
        "・揺れが収まったら、エレベーターではなく階段を使って落ち着いて避難してください。",
        "・ガスの臭いがする場合は、火気や電気スイッチに触れず、屋外に避難してから関係機関に連絡してください。",
    ],
}


def _get_fallback_actions(lang: str) -> List[Dict[str, Any]]:
    """
    정책 검색/LLM 결과가 너무 엉망이거나 전부 필터링된 경우,
    최소한 이 정도는 보여주자는 fallback 행동지침.
    """
    lang_key = lang if lang in FALLBACK_TEMPLATES else "en"
    bullets = FALLBACK_TEMPLATES[lang_key]

    actions = []
    for text in bullets:
        actions.append(
            {
                "layer": None,
                "mode": None,
                "lang": lang_key,
                "text": text,
                "policies": [],
                "countries": [],
                "meta": {"fallback": True},
            }
        )
    return actions


# -------------------------------------------------------------------
# 4. 메인 함수: reasoner 결과(dict)를 받아서 refined 결과 생성
# -------------------------------------------------------------------

def refine_actions_output(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    GoldenReasoner가 반환한 원시 result(dict)를 입력으로 받아,
    - 위험/헛소리 action 제거
    - 국제 대응 국가 태깅
    - 필요 시 fallback 템플릿 삽입
    까지 끝낸 새로운 dict를 반환한다.

    원본 result는 건드리지 않고, 'refined_actions' / 'metrics' 만 추가한다.
    """
    # GoldenReasoner가 어떤 키를 쓰고 있을지 모르니, 여러 후보에서 언어 추정
    lang = result.get("lang") or result.get("citizen_lang") or "en"
    relevant_rules = result.get("relevant_rules") or []
    actions = result.get("actions") or []

    rule_index = _build_rule_index(relevant_rules)

    refined: List[Dict[str, Any]] = []

    for a in actions:
        text = (a.get("text") or "").strip()
        a_lang = a.get("lang") or lang

        if not text:
            continue

        # 위험하거나 너무 이상한 행동이면 버린다.
        if _is_dangerous_or_wrong(text, a_lang):
            continue

        # 정책 기반 국가 태깅
        policies = a.get("policies") or []
        countries = _infer_countries_from_policies(policies, rule_index)

        new_action = dict(a)
        new_action["lang"] = a_lang
        new_action["countries"] = countries
        new_action.setdefault("meta", {})
        new_action["meta"]["fallback"] = False

        refined.append(new_action)

    # 전부 날아갔으면 fallback 템플릿으로 채운다.
    if not refined:
        refined = _get_fallback_actions(lang)

    # 간단한 메트릭 (논문용 지표의 씨앗)
    total = len(refined)
    with_policy = sum(1 for a in refined if a.get("policies"))
    policy_grounding_ratio = with_policy / total if total > 0 else 0.0

    result_with_refine = dict(result)  # 원본 보존
    result_with_refine["refined_actions"] = refined
    result_with_refine["metrics"] = {
        "num_original_actions": len(actions),
        "num_refined_actions": len(refined),
        "num_with_policy_refs": with_policy,
        "policy_grounding_ratio": policy_grounding_ratio,
    }
    return result_with_refine
