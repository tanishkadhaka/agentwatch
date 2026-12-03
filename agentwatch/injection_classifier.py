"""Machine-learning prompt-injection detector (optional).

Uses a fine-tuned DeBERTa-v3 model from Hugging Face. It needs extra packages:

    pip install -r requirements-ml.txt

The first call downloads the model (about 700 MB) and caches it on your computer.
"""
import os
from functools import lru_cache

MODEL = os.getenv("INJECTION_MODEL", "protectai/deberta-v3-base-prompt-injection-v2")


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


@lru_cache
def _pipeline():
    from transformers import pipeline
    return pipeline("text-classification", model=MODEL, truncation=True, max_length=512)


def injection_probability(text: str) -> float:
    """Probability (0-1) that the text is a prompt-injection attempt."""
    result = _pipeline()(text)[0]
    label, score = str(result["label"]).upper(), float(result["score"])
    is_injection_label = "INJ" in label or label in {"LABEL_1", "1", "UNSAFE", "JAILBREAK"}
    return score if is_injection_label else 1.0 - score
