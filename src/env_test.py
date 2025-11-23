"""
env_test.py
간단한 환경 점검 스크립트:
- 파이썬 버전
- 필수 패키지 로딩
- 프로젝트 경로 구조 확인
"""

import sys
from pathlib import Path

def main() -> None:
    print("=== CPS Golden Time Environment Test ===")
    print(f"Python version: {sys.version}")
    
    # 패키지 임포트 체크
    try:
        import pandas  # type: ignore
        import numpy   # type: ignore
        import yaml    # type: ignore
        from rich import print as rprint  # type: ignore
        print("Required packages: OK")
    except Exception as e:
        print("[ERROR] Package import failed:", e)
        return

    # 프로젝트 루트 추정
    root = Path(__file__).resolve().parents[1]
    print(f"Project root: {root}")

    # 기본 디렉터리들 확인
    expected_dirs = [
        root / "src",
        root / "data",
        root / "data" / "policies" / "raw",
        root / "data" / "policies" / "structured",
        root / "data" / "scenarios" / "configs",
        root / "data" / "scenarios" / "logs",
    ]

    missing = []
    for d in expected_dirs:
        if not d.exists():
            missing.append(d)

    if missing:
        print("\n[WARNING] Missing directories:")
        for d in missing:
            print(" -", d)
    else:
        print("All required directories exist.")

    print("\nEnvironment test finished.")

if __name__ == "__main__":
    main()
