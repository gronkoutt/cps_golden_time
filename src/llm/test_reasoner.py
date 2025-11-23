# src/llm/test_reasoner.py

from __future__ import annotations

import json

from .golden_reasoner import GoldenReasoner
from .action_postprocessor import refine_actions_output


def print_actions_block(title: str, result: dict) -> None:
    """
    GoldenReasoner + 후처리까지 거친 결과를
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
    - P layer / response (EN citizen)
    - C layer / prevention (KO citizen)
    두 가지 예제를 돌리고, 후처리 적용 결과를 함께 보여준다.
    """
    reasoner = GoldenReasoner()

    print("=== Golden-Time LLM Reasoner Demo (structured + postprocess) ===")

    # ------------------------------------------------------------------
    # Example 1: P-layer / Response (EN citizen)
    # ------------------------------------------------------------------
    print("\n--- [Example 1] P-layer / Response (EN citizen) ---\n")
    raw_p = reasoner.run_example_p_en()  # <- 네가 정의한 함수 이름에 맞게 조정 가능
    refined_p = refine_actions_output(raw_p)
    print_actions_block("Example 1: P-layer / Response (EN citizen)", refined_p)

    # ------------------------------------------------------------------
    # Example 2: C-layer / Prevention (KO citizen)
    # ------------------------------------------------------------------
    print("\n--- [Example 2] C-layer / Prevention (KO citizen) ---\n")
    raw_c = reasoner.run_example_c_ko()  # <- 마찬가지
    refined_c = refine_actions_output(raw_c)
    print_actions_block("Example 2: C-layer / Prevention (KO citizen)", refined_c)


if __name__ == "__main__":
    main()
