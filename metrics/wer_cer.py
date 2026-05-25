"""Standard WER and CER metrics using jiwer."""
import re
import unicodedata
from jiwer import wer, cer, process_words, process_characters


def _normalize(text: str) -> str:
    """Lowercase, strip punctuation, normalize unicode, collapse whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text.lower())
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_wer(reference: str, hypothesis: str) -> float:
    ref = _normalize(reference)
    hyp = _normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return round(wer(ref, hyp), 4)


def compute_cer(reference: str, hypothesis: str) -> float:
    ref = _normalize(reference)
    hyp = _normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return round(cer(ref, hyp), 4)


def compute_wer_detail(reference: str, hypothesis: str) -> dict:
    """Returns WER with substitutions/deletions/insertions breakdown."""
    ref = _normalize(reference)
    hyp = _normalize(hypothesis)
    if not ref:
        return {"wer": 0.0, "substitutions": 0, "deletions": 0, "insertions": 0, "hits": 0}
    out = process_words(ref, hyp)
    total_ref_words = out.substitutions + out.deletions + out.hits
    wer_val = (out.substitutions + out.deletions + out.insertions) / max(total_ref_words, 1)
    return {
        "wer": round(wer_val, 4),
        "substitutions": out.substitutions,
        "deletions": out.deletions,
        "insertions": out.insertions,
        "hits": out.hits,
    }
