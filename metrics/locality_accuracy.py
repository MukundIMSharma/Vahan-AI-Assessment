"""
Entity-aware metrics for locality name recognition.

Three complementary metrics beyond standard WER:
  1. Locality Name Accuracy (LNA) — binary: did the correct locality appear in transcript?
  2. Phonetic Partial Credit Score (PPCS) — Soundex/Metaphone + Levenshtein for near-misses
  3. Entity-Weighted WER (EWWER) — penalizes locality errors 3x more than filler words
  4. Fuzzy Locality Match — post-processing: best fuzzy match to the 30-locality list
"""
import re
import unicodedata
import editdistance
import jellyfish
from typing import Optional

BANGALORE_LOCALITIES = [
    "Koramangala", "Indiranagar", "Whitefield", "Electronic City", "Marathahalli",
    "Jayanagar", "Rajajinagar", "Hebbal", "Yelahanka", "Banashankari",
    "HSR Layout", "BTM Layout", "Majestic", "Silk Board", "Bellandur",
    "Sarjapur", "Bommanahalli", "KR Puram", "Peenya", "Yeshwanthpur",
    "Byatarayanapura", "Kadugondanahalli", "Hesaraghatta", "Chikkabanavara",
    "Rajarajeshwarinagar", "Kothanur Dinne", "Thanisandra", "Doddanekundi",
    "Kengeri Upanagara", "Thalaghattapura",
]

# Devanagari + phonetic variants for each locality.
# Deepgram with language=hi returns Hindi script, so LNA must check both scripts.
LOCALITY_VARIANTS = {
    "Koramangala":       ["koramangala", "kora mangala", "koramangla", "कोरामंगला", "कोरा मंगला", "kormanagala"],
    "Indiranagar":       ["indiranagar", "indranagar", "indira nagar", "इंदिरानगर", "इन्दिरानगर", "इंद्रनगर", "इन्द्रनगर", "indranagara"],
    "Whitefield":        ["whitefield", "whitefields", "white field", "व्हाइटफील्ड", "वाइटफील्ड"],
    "Electronic City":   ["electronic city", "electronics city", "electronic siti", "इलेक्ट्रॉनिक city", "इलेक्ट्रॉनिक सिटी"],
    "Marathahalli":      ["marathahalli", "marathon halli", "marathhalli", "मराठाहल्ली"],
    "Jayanagar":         ["jayanagar", "jaya nagar", "jayanangar", "जयनगर", "जया नगर", "जयानगर"],
    "Rajajinagar":       ["rajajinagar", "raja ji nagar", "rajajee nagar", "राजाजीनगर", "राजा जी नगर", "राजाजी नगर"],
    "Hebbal":            ["hebbal", "hebal", "हेब्बल", "हेब्ल", "हेबल", "हेब्बल"],
    "Yelahanka":         ["yelahanka", "येलहंका", "येलाहंका", "यलहंका", "येला हंका"],
    "Banashankari":      ["banashankari", "bana shankari", "बनशंकरी", "बाणशंकरी"],
    "HSR Layout":        ["hsr layout", "hsr", "एचएसआर", "एचएसआर लेआउट"],
    "BTM Layout":        ["btm layout", "btm", "btn layout", "बीटीएम", "बीटीएम लेआउट"],
    "Majestic":          ["majestic", "majistic", "मेजेस्टिक", "मैंजिस्टिक", "majestic"],
    "Silk Board":        ["silk board", "silk bord", "silkboard", "सिल्क बोर्ड", "board"],
    "Bellandur":         ["bellandur", "bellundur", "बेल्लंदूर"],
    "Sarjapur":          ["sarjapur", "sarajpur", "sarjapur road", "सरजापुर", "सरजपुर"],
    "Bommanahalli":      ["bommanahalli", "bomanahalli", "bhumali", "ghumali", "बोम्मनहल्ली", "घुमाली"],
    "KR Puram":          ["kr puram", "k r puram", "krupuram", "के आर पुरम", "केआर पुरम", "k r पूरम", "कृपुरम", "के आर पुरम"],
    "Peenya":            ["peenya", "पीन्या", "पीन्या"],
    "Yeshwanthpur":      ["yeshwanthpur", "yashwanthpur", "yashwantpur", "यशवंतपुर", "यशवंत पुर", "येशवंतपुर", "येशुवंतपुर", "येशुन्तपुर", "येशुन्त्पुर"],
    "Byatarayanapura":   ["byatarayanapura", "byatarayana pura", "byta", "बायतरायनपुरा"],
    "Kadugondanahalli":  ["kadugondanahalli", "kadugondana halli", "कादुगोंडनहल्ली"],
    "Hesaraghatta":      ["hesaraghatta", "hesaragatta", "हेसरघट्टा"],
    "Chikkabanavara":    ["chikkabanavara", "chikka banavara", "चिक्कबनावरा"],
    "Rajarajeshwarinagar": ["rajarajeshwarinagar", "raja rajeshwari nagar", "राजराजेश्वरीनगर"],
    "Kothanur Dinne":    ["kothanur dinne", "kothanur", "कोठनूर दिन्ने"],
    "Thanisandra":       ["thanisandra", "thani sandra", "तानिसंद्रा"],
    "Doddanekundi":      ["doddanekundi", "dodda nekundi", "डोड्डानेकुंडी"],
    "Kengeri Upanagara": ["kengeri upanagara", "kengeri", "केंगेरी"],
    "Thalaghattapura":   ["thalaghattapura", "thala ghatta pura", "थलघट्टपुरा"],
}

_LOCALITIES_LOWER = [loc.lower() for loc in BANGALORE_LOCALITIES]


def _normalize(text: str) -> str:
    if not text:
        return ""
    # Keep Devanagari + ASCII, normalize spaces
    text = text.lower()
    text = re.sub(r"[^ऀ-ॿ\w\s]", " ", text)  # keep Devanagari + word chars
    return re.sub(r"\s+", " ", text).strip()


def locality_name_accuracy(transcript: str, expected_locality: str) -> bool:
    """
    Binary hit: True if expected locality (or any known variant) appears in transcript.
    Handles both Devanagari and Roman script — critical since Deepgram language=hi
    returns Devanagari output.
    """
    t = _normalize(transcript)
    variants = LOCALITY_VARIANTS.get(expected_locality, [expected_locality.lower()])

    for v in variants:
        v_norm = _normalize(v)
        if v_norm in t:
            return True
        # Multi-word: all significant tokens present
        tokens = [w for w in v_norm.split() if len(w) > 2]
        if len(tokens) > 1 and all(w in t for w in tokens):
            return True

    # Fallback: direct roman check
    loc_norm = _normalize(expected_locality)
    if loc_norm in t:
        return True

    return False


def phonetic_partial_credit(transcript: str, expected_locality: str) -> dict:
    """
    Phonetic similarity score between expected locality and best matching
    n-gram window in the transcript. Works on Roman-script tokens only
    (Devanagari tokens are skipped for Soundex/Metaphone).
    """
    exp = expected_locality.lower()
    exp_words = exp.split()
    key_word = max(exp_words, key=len)

    # Extract roman tokens from transcript (exclude Devanagari)
    all_tokens = _normalize(transcript).split()
    roman_tokens = [w for w in all_tokens if all(ord(c) < 0x0900 or c == " " for c in w) and len(w) > 2]

    if not roman_tokens:
        # Try full token list for edit distance
        if not all_tokens:
            return {"soundex_match": False, "metaphone_match": False,
                    "best_edit_distance": len(key_word), "partial_credit": 0.0}
        roman_tokens = all_tokens  # fallback

    exp_soundex = jellyfish.soundex(key_word) if key_word.isascii() else ""
    exp_metaphone = jellyfish.metaphone(key_word) if key_word.isascii() else ""

    best_dist = len(key_word)
    soundex_match = False
    metaphone_match = False

    for w in roman_tokens:
        if not w.isascii():
            continue
        dist = editdistance.eval(key_word, w)
        if dist < best_dist:
            best_dist = dist
        if exp_soundex and jellyfish.soundex(w) == exp_soundex:
            soundex_match = True
        if exp_metaphone and jellyfish.metaphone(w) == exp_metaphone:
            metaphone_match = True

    # Also check known variants for edit distance
    for v in LOCALITY_VARIANTS.get(expected_locality, []):
        if not v.isascii():
            continue
        # Slide window over transcript tokens
        v_words = v.split()
        for start in range(max(1, len(roman_tokens) - len(v_words) + 1)):
            window = " ".join(roman_tokens[start: start + len(v_words)])
            dist = editdistance.eval(v, window)
            if dist < best_dist:
                best_dist = dist

    partial_credit = max(0.0, 1.0 - (best_dist / max(len(key_word), 1)))

    return {
        "soundex_match": soundex_match,
        "metaphone_match": metaphone_match,
        "best_edit_distance": best_dist,
        "partial_credit": round(partial_credit, 4),
    }


def entity_weighted_wer(reference: str, hypothesis: str, locality: str, penalty_multiplier: float = 3.0) -> float:
    """
    WER variant where substitution/deletion/insertion of the locality word(s)
    counts penalty_multiplier times more than regular words.
    """
    ref_words = _normalize(reference).split()
    hyp_words = _normalize(hypothesis).split()
    loc_words = set(_normalize(locality).split())
    # Also add variant tokens
    for v in LOCALITY_VARIANTS.get(locality, []):
        loc_words.update(_normalize(v).split())

    if not ref_words:
        return 0.0

    n, m = len(ref_words), len(hyp_words)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]

    def cost(word):
        return penalty_multiplier if word in loc_words else 1.0

    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + cost(ref_words[i - 1])
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + cost(hyp_words[j - 1])

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j - 1] + cost(ref_words[i - 1]),
                    dp[i - 1][j] + cost(ref_words[i - 1]),
                    dp[i][j - 1] + cost(hyp_words[j - 1]),
                )

    total_ref_weight = sum(cost(w) for w in ref_words)
    return round(dp[n][m] / max(total_ref_weight, 1e-9), 4)


def fuzzy_locality_extract(transcript: str) -> dict:
    """
    Best-effort fuzzy extraction: find which locality from the master list
    is most likely mentioned. Checks all variants including Devanagari.
    """
    t = _normalize(transcript)
    if not t:
        return {"matched_locality": None, "confidence": 0.0, "method": "none"}

    # Phase 1: exact variant match
    for loc, variants in LOCALITY_VARIANTS.items():
        for v in variants:
            if _normalize(v) in t:
                return {"matched_locality": loc, "confidence": 1.0, "method": "exact"}

    # Phase 2: fuzzy edit distance on roman tokens vs roman variants
    t_roman = [w for w in t.split() if w.isascii() and len(w) > 2]
    best_loc = None
    best_sim = 0.0

    for loc, variants in LOCALITY_VARIANTS.items():
        for v in variants:
            if not v.isascii():
                continue
            v_words = v.split()
            for start in range(max(1, len(t_roman) - len(v_words) + 1)):
                window = " ".join(t_roman[start: start + len(v_words)])
                dist = editdistance.eval(v, window)
                sim = 1.0 - dist / max(len(v), len(window))
                if sim > best_sim:
                    best_sim = sim
                    best_loc = loc

    if best_sim >= 0.5:
        return {"matched_locality": best_loc, "confidence": round(best_sim, 4), "method": "fuzzy"}

    # Phase 3: phonetic matching
    for loc, variants in LOCALITY_VARIANTS.items():
        for v in variants:
            if not v.isascii():
                continue
            key = max(v.split(), key=len)
            if not key.isascii():
                continue
            exp_soundex = jellyfish.soundex(key)
            for w in t_roman:
                if jellyfish.soundex(w) == exp_soundex:
                    return {"matched_locality": loc, "confidence": 0.4, "method": "phonetic"}

    return {"matched_locality": best_loc, "confidence": round(best_sim, 4), "method": "fuzzy_low_conf"}
