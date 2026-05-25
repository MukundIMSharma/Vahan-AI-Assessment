"""
Failure analysis: per-sample breakdown of what went wrong and why.
Categorizes errors into failure modes relevant to the hiring platform use case.
"""
import re
from typing import List, Dict


FAILURE_MODES = {
    "missed_locality": "Locality name not found at all in transcript",
    "phonetic_distortion": "Locality present but phonetically distorted (edit dist 1–3)",
    "partial_match": "Partial word match — first or last syllable missing",
    "language_confusion": "Model transcribed in wrong language or garbled",
    "filler_contamination": "Locality dropped; only filler words retained",
    "empty_output": "Model returned empty transcript",
    "noise_failure": "Model failed specifically on noisy condition",
}


def categorize_failure(sample: dict, result_transcript: str, lna_hit: bool, phonetic: dict) -> List[str]:
    """
    Given a ground truth sample and model output, return list of failure mode keys.
    A result can have multiple failure modes.
    """
    modes = []
    if not result_transcript or len(result_transcript.strip()) < 3:
        modes.append("empty_output")
        if sample.get("condition") == "bg_noise":
            modes.append("noise_failure")
        return modes

    if not lna_hit:
        if phonetic["best_edit_distance"] <= 3:
            modes.append("phonetic_distortion")
        elif phonetic["partial_credit"] < 0.3:
            modes.append("missed_locality")
        else:
            modes.append("partial_match")

    # Check if output is mostly non-Hindi/Hinglish (language confusion)
    # Heuristic: if >80% of chars are ASCII and transcript looks like English gibberish
    ascii_ratio = sum(1 for c in result_transcript if ord(c) < 128) / max(len(result_transcript), 1)
    hi_words = {"mein", "hai", "ka", "ki", "ke", "aur", "hoon", "rehta", "paas", "side", "road", "layout", "city"}
    transcript_words = set(result_transcript.lower().split())
    has_hinglish = bool(transcript_words & hi_words)

    if ascii_ratio > 0.95 and not has_hinglish and not lna_hit:
        modes.append("language_confusion")

    if not lna_hit and sample.get("condition") == "bg_noise":
        modes.append("noise_failure")

    # Filler contamination: output has words but no location token
    filler_words = {"haan", "main", "mera", "meri", "hai", "tha", "thi", "ka", "ki", "ke"}
    if not lna_hit and transcript_words & filler_words:
        modes.append("filler_contamination")

    return modes if modes else []


def build_failure_report(all_results: List[Dict]) -> Dict:
    """
    Aggregates failure modes across all models and samples.
    Returns a dict suitable for report generation.
    """
    summary = {}
    for entry in all_results:
        model = entry["model"]
        if model not in summary:
            summary[model] = {mode: 0 for mode in FAILURE_MODES}
            summary[model]["total_failures"] = 0
            summary[model]["total_samples"] = 0

        summary[model]["total_samples"] += 1
        if not entry.get("lna_hit", True):
            summary[model]["total_failures"] += 1
            for mode in entry.get("failure_modes", []):
                if mode in summary[model]:
                    summary[model][mode] += 1

    return summary
