import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# 사용할 로컬 LLM 이름 (필요하면 다른 모델로 교체 가능)
_LOCAL_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

_tokenizer = None
_model = None


def load_local_llm():
    """
    Lazy-loading 방식으로 로컬 LLM(Qwen2.5-0.5B-Instruct)을 불러온다.
    CPU 환경에서도 동작하도록 device를 자동 설정한다.
    """
    global _tokenizer, _model

    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model

    print(f"[LLM Loader] Loading local model: {_LOCAL_MODEL_NAME}")

    # 토크나이저 로딩
    _tokenizer = AutoTokenizer.from_pretrained(_LOCAL_MODEL_NAME)

    # 디바이스 설정
    if torch.cuda.is_available():
        device_map = "auto"
        dtype = torch.float16
        print("[LLM Loader] CUDA detected → using float16 and device_map='auto'")
    else:
        device_map = {"": "cpu"}
        dtype = torch.float32
        print("[LLM Loader] CUDA not available → using CPU(float32)")

    # 모델 로딩
    _model = AutoModelForCausalLM.from_pretrained(
        _LOCAL_MODEL_NAME,
        torch_dtype=dtype,
        device_map=device_map,
    )

    return _tokenizer, _model


def generate_local_response(prompt: str, max_tokens: int = 256) -> str:
    """
    단일 프롬프트 문자열을 입력으로 받아 로컬 LLM으로부터 응답을 생성한다.
    """
    tokenizer, model = load_local_llm()

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text
