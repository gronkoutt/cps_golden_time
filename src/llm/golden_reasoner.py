import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from langdetect import detect
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

try:
    from fugashi import Tagger  # Japanese tokenizer
    _JA_TAGGER = Tagger()
except Exception:
    _JA_TAGGER = None

# ------------------------------------------------------------
# Paths & global cache
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR_CANDIDATES = [
    PROJECT_ROOT / "data" / "policies" / "structured",
    PROJECT_ROOT / "data" / "policies",
]

_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
_TOKENIZER = None
_MODEL = None
_DEVICE = "cpu"


def _ensure_policy_dir() -> Path:
    for p in POLICY_DIR_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(f"No policy directory found under: {POLICY_DIR_CANDIDATES}")


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_policies(layer: str) -> List[Dict[str, Any]]:
    """
    Load all policy rules for a given layer ("P" or "C").
    Returns a flat list of rule dicts:
    {
        "id": str,
        "file": str,
        "lang": str,
        "source": str,
        "layer": str,
        "text": str
    }
    """
    layer = layer.upper()
    base = _ensure_policy_dir()
    rules: List[Dict[str, Any]] = []

    for fname in os.listdir(base):
        if not fname.endswith(".json"):
            continue
        path = base / fname
        try:
            data = _load_json(path)
        except Exception:
            continue

        if data.get("layer", "").upper() != layer:
            continue

        source = data.get("source", os.path.splitext(fname)[0])
        lang = data.get("lang", "unknown")
        for r in data.get("rules", []):
            rid = r.get("id") or f"{source}_{len(rules):04d}"
            text = r.get("text", "").strip()
            if not text:
                continue
            rules.append(
                {
                    "id": rid,
                    "file": fname,
                    "lang": lang,
                    "source": source,
                    "layer": layer,
                    "text": text,
                }
            )
    return rules


# ------------------------------------------------------------
# Retrieval (simple lexical overlap, JP 지원)
# ------------------------------------------------------------

def _contains_cjk(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if (
            0x3040 <= code <= 0x30ff  # Hiragana/Katakana
            or 0x4e00 <= code <= 0x9fff  # CJK Unified Ideographs
        ):
            return True
    return False


def _tokenize_for_score(text: str) -> List[str]:
    """
    Very simple tokenization for scoring.
    - If the text has ASCII whitespace → split by spaces.
    - Else, if it looks like JP/CJK and fugashi is available → use MeCab.
    - Else, fall back to character-level tokens.
    """
    text = text.replace("\n", " ").strip()
    if not text:
        return []

    if " " in text:
        return [t.lower() for t in text.split() if t.strip()]

    if _JA_TAGGER is not None and _contains_cjk(text):
        return [w.surface.lower() for w in _JA_TAGGER(text) if w.surface.strip()]

    return [ch.lower() for ch in text if not ch.isspace()]


def _score_rule(query_tokens: List[str], rule_text: str) -> int:
    if not query_tokens:
        return 0
    rule_tokens = _tokenize_for_score(rule_text)
    qset = set(query_tokens)
    rset = set(rule_tokens)
    return len(qset & rset)


def _shorten_text(text: str, max_chars: int = 220) -> str:
    """
    정책 원문이 너무 길 때, 액션용으로 짧게 잘라주는 함수.
    - 개행 제거
    - 문장 경계(., ?, !, 。, ？, ！, ．) 기준으로 첫 문장을 우선 사용
    - 그래도 너무 길면 max_chars 기준으로 자르고 '...' 붙임
    """
    if not text:
        return text

    t = text.replace("\n", " ").strip()

    if len(t) <= max_chars:
        return t

    # 문장 경계 기호 기준으로 첫 문장 우선
    sentence_delims = ["。", "．", ".", "?", "？", "!", "！"]
    cut_pos = len(t)
    for d in sentence_delims:
        idx = t.find(d)
        if 0 < idx <= max_chars:
            cut_pos = min(cut_pos, idx + 1)  # 구두점 포함
    if cut_pos < len(t):
        t = t[:cut_pos].strip()

    # 그래도 너무 길면 강제 자르기
    if len(t) > max_chars:
        t = t[:max_chars].rstrip() + "..."

    return t


def retrieve_relevant_rules(
    citizen_msg: str,
    state_desc: str,
    layer: str,
    top_k: int = 8,
    allowed_sources: Optional[List[str]] = None,
    preferred_lang: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Returns top_k rules sorted by a simple token-overlap score.
    - preferred_lang: 시민 언어 코드 (예: 'en', 'ko', 'ja')를 받아
      동일 언어 정책에 가산점을 줌 + no-overlap fallback 시 동일 언어 우선.
    """
    rules = _load_policies(layer)
    if allowed_sources:
        allowed = set(allowed_sources)
        rules = [r for r in rules if r.get("source") in allowed]

    query = f"{citizen_msg}\n{state_desc}"
    q_tokens = _tokenize_for_score(query)

    base_lang = None
    if preferred_lang:
        base_lang = preferred_lang[:2]

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for r in rules:
        s = float(_score_rule(q_tokens, r["text"]))
        if s <= 0:
            continue

        # 시민 언어와 같은 언어 정책이면 가산점
        r_lang = str(r.get("lang", ""))
        if base_lang and r_lang.startswith(base_lang):
            s += 1.0

        scored.append((s, r))

    if not scored:
        # no lexical overlap → 시민 언어와 같은 정책이 있으면 그쪽을 우선
        target_rules = rules
        if base_lang:
            same_lang_rules = [r for r in rules if str(r.get("lang", "")).startswith(base_lang)]
            if same_lang_rules:
                target_rules = same_lang_rules

        return [
            {
                "id": r["id"],
                "file": r["file"],
                "lang": r["lang"],
                "source": r["source"],
                "layer": r["layer"],
                "score": 0.0,
                "text": r["text"],
            }
            for r in target_rules[:top_k]
        ]

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:top_k]
    results: List[Dict[str, Any]] = []
    for score, r in top:
        item = {
            "id": r["id"],
            "file": r["file"],
            "lang": r["lang"],
            "source": r["source"],
            "layer": r["layer"],
            "score": float(score),
            "text": r["text"],
        }
        results.append(item)
    return results


# ------------------------------------------------------------
# Local LLM loader
# ------------------------------------------------------------

def _load_local_model():
    global _TOKENIZER, _MODEL, _DEVICE
    if _MODEL is not None and _TOKENIZER is not None:
        return _TOKENIZER, _MODEL, _DEVICE

    print(f"[LLM Loader] Loading local model: {_MODEL_NAME}")
    _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    if _DEVICE == "cuda":
        print("[LLM Loader] Using CUDA")
    else:
        print("[LLM Loader] CUDA not available → using CPU")

    _TOKENIZER = AutoTokenizer.from_pretrained(_MODEL_NAME)
    _MODEL = AutoModelForCausalLM.from_pretrained(
        _MODEL_NAME,
        device_map="auto" if _DEVICE == "cuda" else None,
    )
    _MODEL.to(_DEVICE)
    return _TOKENIZER, _MODEL, _DEVICE


# ------------------------------------------------------------
# Prompt building & parsing
# ------------------------------------------------------------

def _lang_name(lang_code: str) -> str:
    if lang_code.startswith("ko"):
        return "Korean"
    if lang_code.startswith("ja"):
        return "Japanese"
    return "English"


def _build_prompt(
    citizen_msg: str,
    state_desc: str,
    relevant_rules: List[Dict[str, Any]],
    layer: str,
    mode: str,
    lang_code: str,
) -> str:
    """
    Build a single-language prompt. The model is asked to answer ONLY in the
    citizen language, with 3–5 bullet actions.
    """
    layer = layer.upper()
    mode = mode.lower()
    lang_name = _lang_name(lang_code)

    if layer == "P":
        layer_desc = "public authority and infrastructure operators (P-layer)"
    else:
        layer_desc = "citizens and households (C-layer)"

    if mode == "prevention":
        time_desc = "BEFORE an earthquake, as preparedness and risk reduction"
    else:
        time_desc = "DURING the first golden-time minutes right after a strong earthquake"

    # Format policy snippets (truncate for prompt)
    polylines = []
    for r in relevant_rules:
        t = r["text"].replace("\n", " ")
        t = _shorten_text(t, max_chars=220)
        polylines.append(f"- [{r['id']}] {t}")
    policies_block = "\n".join(polylines) if polylines else "(no policies found)"

    prompt = f"""
You are an earthquake disaster-response assistant operating in urban public-safety CPS.

Role:
- You support {layer_desc}.
- You are working {time_desc}.

Language constraints:
- You MUST answer ONLY in {lang_name}.
- If you use any language other than {lang_name}, your answer is INVALID.

Output format:
- Output between 3 and 5 bullet points.
- Each bullet describes ONE concrete and safe action.
- Start each bullet with a dash "-".
- Whenever possible, include related policy IDs in square brackets, e.g., [us_manual_p_0567].
- Do NOT write headings such as [EN], [KO], [JA] or explanations. Only bullets.

[Citizen Report]
{citizen_msg}

[CPS Sensor / System State]
{state_desc}

[Relevant Policy Excerpts]
{policies_block}

Now output ONLY the bullet lines.
Remember: use ONLY {lang_name} and do not add any extra explanation.
"""
    return prompt.strip()


# 아주 단순한 “위험 행동” 필터 (논문에서 safety-filter 예시로도 사용 가능)
_UNSAFE_PATTERNS = [
    "use the elevator",
    "use the lift",
    "take the elevator",
    "take the lift",
    "엘리베이터를 이용",
    "エレベーターを使",
]


def _parse_actions_from_output(
    raw_output: str,
    layer: str,
    mode: str,
    lang_code: str,
) -> List[Dict[str, Any]]:
    """
    Parse bullet-like lines into a structured list.
    Also extract any policy IDs that look like 'xx_manual_[pc]_dddd'.
    Apply:
      - language filter (line 언어가 citizen 언어와 다르면 버림)
      - simple unsafe pattern filter (엘리베이터 등)
    """
    from langdetect import detect as _detect

    actions: List[Dict[str, Any]] = []
    layer = layer.upper()
    mode = mode.lower()
    base_lang = lang_code[:2]

    for line in raw_output.splitlines():
        line = line.strip()
        if not line:
            continue
        if not line.startswith(("-", "•", "*")):
            continue

        # Remove bullet mark
        while line and line[0] in "-•* ":
            line = line[1:].lstrip()
        if not line:
            continue

        # Safety filter: elevator 금지
        lower_line = line.lower()
        if any(p in lower_line for p in _UNSAFE_PATTERNS):
            continue

        # Language filter (best-effort)
        try:
            detected = _detect(line)
        except Exception:
            detected = base_lang
        if detected[:2] != base_lang:
            # 다른 언어로 판단되면 버린다
            continue

        # Extract policy IDs
        words = line.replace("[", " [").split()
        policy_ids = []
        for w in words:
            w_clean = w.strip("[](),. ")
            if "_manual_" in w_clean and any(x in w_clean for x in ("_p_", "_c_")):
                policy_ids.append(w_clean)

        actions.append(
            {
                "layer": layer,
                "mode": mode,
                "lang": lang_code,
                "text": line,
                "policies": list(dict.fromkeys(policy_ids)),
            }
        )

    return actions


# ------------------------------------------------------------
# Public API
# ------------------------------------------------------------

def generate_recommended_actions(
    citizen_msg: str,
    state_desc: str,
    layer: str = "P",
    mode: str = "response",
    top_k_rules: int = 8,
    allowed_sources: Optional[List[str]] = None,
    use_local_llm: bool = True,
) -> Dict[str, Any]:
    """
    High-level API:
    - Detect citizen language
    - Retrieve relevant policies
    - (옵션) Local LLM으로 행동지침 생성
    - Parse actions into structured list

    use_local_llm=False 인 경우:
    - LLM을 전혀 호출하지 않고,
    - retrieval 결과를 바로 action 리스트로 변환한다 (빠르고, deterministic).
    """
    # Language detection (best-effort)
    try:
        lang = detect(citizen_msg)
    except Exception:
        lang = "en"

    print(f"[GoldenReasoner] Detected citizen language: {lang} | layer={layer}, mode={mode}")

    relevant = retrieve_relevant_rules(
        citizen_msg=citizen_msg,
        state_desc=state_desc,
        layer=layer,
        top_k=top_k_rules,
        allowed_sources=allowed_sources,
        preferred_lang=lang,
    )

    raw_actions_text = ""
    actions: List[Dict[str, Any]] = []

    # --------------------------------------------------------
    # 1) 빠른 경로: LLM 사용하지 않음 → retrieval 결과를 바로 action으로
    # --------------------------------------------------------
    if not use_local_llm:
        for r in relevant[: min(top_k_rules, 5)]:
            text = r.get("text", "").strip()
            if not text:
                continue
            short = _shorten_text(text, max_chars=220)
            actions.append(
                {
                    "layer": layer.upper(),
                    "mode": mode.lower(),
                    "lang": r.get("lang", lang),
                    "text": f"[{r['id']}] {short}",
                    "policies": [r["id"]],
                }
            )

        result: Dict[str, Any] = {
            "state": state_desc,
            "citizen": citizen_msg,
            "layer": layer,
            "mode": mode,
            "lang": lang,
            "relevant_rules": relevant,
            "raw_llm_output": raw_actions_text,
            "actions": actions,
        }
        return result

    # --------------------------------------------------------
    # 2) LLM 사용 경로 (느리지만 자연어 행동지침 생성)
    # --------------------------------------------------------
    tokenizer, model, device = _load_local_model()
    prompt = _build_prompt(
        citizen_msg=citizen_msg,
        state_desc=state_desc,
        relevant_rules=relevant,
        layer=layer,
        mode=mode,
        lang_code=lang,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=256,
        )

    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # 프롬프트 에코 제거: prompt 이후 부분만 추출
    if prompt in full_text:
        raw_actions_text = full_text.split(prompt, 1)[1].strip()
    else:
        raw_actions_text = full_text.strip()

    actions = _parse_actions_from_output(
        raw_output=raw_actions_text,
        layer=layer,
        mode=mode,
        lang_code=lang,
    )

    result: Dict[str, Any] = {
        "state": state_desc,
        "citizen": citizen_msg,
        "layer": layer,
        "mode": mode,
        "lang": lang,
        "relevant_rules": relevant,
        # 디버깅 및 논문용 분석을 위해 LLM 원본 출력도 포함
        "raw_llm_output": raw_actions_text,
        "actions": actions,
    }
    return result
