# src/llm/test_reasoner.py

from __future__ import annotations

import json

from .golden_reasoner import generate_recommended_actions
from .action_postprocessor import refine_actions_output

# 여기서 LLM 사용 여부를 한 번에 컨트롤
USE_LOCAL_LLM = False  # True로 바꾸면 Qwen LLM도 같이 사용 (느림)


def print_actions_block(title: str, result: dict) -> None:
    """
    golden_reasoner.generate_recommended_actions + refine_actions_output 결과를
    사람이 보기 좋게 콘솔에 출력하는 헬퍼.
    """
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)

    print(f"[Layer={result.get('layer')}, Mode={result.get('mode')}, Lang={result.get('lang')}]")
    print(f"- State   : {result.get('state')}")
    print(f"- Citizen : {result.get('citizen')}")
    print()

    refined = result.get("refined_actions") or []
    metrics = result.get("metrics") or {}

    print("[Refined actions]")
    if not refined:
        print("  (no refined actions)")
    else:
        for i, a in enumerate(refined, 1):
            countries = a.get("countries") or []
            policies = a.get("policies") or []
            fallback = a.get("meta", {}).get("fallback", False)
            flag = " (FALLBACK)" if fallback else ""
            text = a.get("text") or ""
            print(f"{i}. {text}{flag}")
            if countries:
                print(f"   - countries: {', '.join(countries)}")
            if policies:
                print(f"   - policies : {', '.join(policies)}")

    print()
    print("[Metrics]")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print()


def main() -> None:
    """
    Golden-Time LLM Reasoner demo entrypoint.
    - Example 1: EN (P / response)
    - Example 2: JA (P / response)
    - Example 3: KO (C / prevention)
    순서로 실행.
    """

    print("=== Golden-Time CPS Golden-Time Reasoner Demo (retriever-core + postprocess) ===")

    # ------------------------------------------------------------------
    # Example 1: P-layer / Response (EN citizen)
    # ------------------------------------------------------------------
    print("\n--- [Example 1] P-layer / Response (EN citizen) ---\n")

    state_en = (
        "Strong shaking detected in the eastern residential district. "
        "Gas valve sensors show malfunction in multiple apartment buildings. "
        "Some ceiling debris is falling in older structures."
    )
    citizen_en = (
        "I smell gas on the 2nd floor and some ceiling debris is falling. "
        "People are confused and trying to go downstairs using the stairs."
    )

    raw_p_en = generate_recommended_actions(
        citizen_msg=citizen_en,
        state_desc=state_en,
        layer="P",          # 운영자/공공 레이어
        mode="response",    # 대응 모드
        top_k_rules=8,
        allowed_sources=None,
        use_local_llm=USE_LOCAL_LLM,
    )
    refined_p_en = refine_actions_output(raw_p_en)
    print_actions_block("Example 1: P-layer / Response (EN citizen)", refined_p_en)

    # ------------------------------------------------------------------
    # Example 2: P-layer / Response (JA citizen)
    # ------------------------------------------------------------------
    print("\n--- [Example 2] P-layer / Response (JA citizen) ---\n")

    state_ja = (
        "首都圏の沿岸部で強い揺れが観測されました。"
        "一部のガス供給設備と古い建物で天井材の落下が確認されています。"
    )
    citizen_ja = (
        "自宅マンションの2階でガスのような匂いがします。"
        "天井の一部が落ちてきていて、住民が階段で避難しようとしています。"
    )

    raw_p_ja = generate_recommended_actions(
        citizen_msg=citizen_ja,
        state_desc=state_ja,
        layer="P",
        mode="response",
        top_k_rules=8,
        allowed_sources=None,
        use_local_llm=USE_LOCAL_LLM,
    )
    refined_p_ja = refine_actions_output(raw_p_ja)
    print_actions_block("Example 2: P-layer / Response (JA citizen)", refined_p_ja)

    # ------------------------------------------------------------------
    # Example 3: C-layer / Prevention (KO citizen)
    # ------------------------------------------------------------------
    print("\n--- [Example 3] C-layer / Prevention (KO citizen) ---\n")

    state_ko = (
        "현재 지진은 발생하지 않았지만, 해당 지역은 지진 위험도가 높은 지역입니다. "
        "도시 내 가스, 전기, 철도 등 주요 생명선 인프라가 밀집해 있습니다."
    )
    citizen_ko = (
        "지진이 나면 우리 가족이 무엇을 준비해 두어야 하나요? "
        "집 근처에 가스 배관도 있어서 걱정됩니다."
    )

    raw_c_ko = generate_recommended_actions(
        citizen_msg=citizen_ko,
        state_desc=state_ko,
        layer="C",          # 시민/가정 레이어
        mode="prevention",  # 사전 대비
        top_k_rules=8,
        allowed_sources=None,
        use_local_llm=USE_LOCAL_LLM,
    )
    refined_c_ko = refine_actions_output(raw_c_ko)
    print_actions_block("Example 3: C-layer / Prevention (KO citizen)", refined_c_ko)


if __name__ == "__main__":
    main()
