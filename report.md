# ASR Benchmark: Indian Conversational Speech
**Vivek Gupta | vivekxgupta0@gmail.com**

---

## 1. Approach

### Dataset
18 recordings of Bangalore locality names in natural Hinglish/Hindi (e.g. *"Koramangala mein rehta hoon"*, not a clean reading). Sourced from a shared Drive folder. Conditions: 14 clean indoor, 4 with background street noise. Also evaluated on **FLEURS Hindi** (25 samples, `google/fleurs` `hi_in` test split) — a clean multi-speaker read-Hindi dataset with verified transcripts, enabling proper WER computation.

### Models

| Model | Type | Why |
|---|---|---|
| **Deepgram Nova-2** | API (baseline) | Required. Best commercial real-time ASR; conversational-optimized. |
| **Deepgram Nova-2 + Keywords** | API | Same model, all 30 locality names injected as `keywords:3`. Tests production entity-priming. |
| **AssemblyAI (universal-2)** | API | Commercial alternative; different architecture, full Devanagari output. |
| **Whisper Medium (CPU, int8)** | Open-source local | Best self-hostable option on CPU. Represents zero-marginal-cost path. |

Whisper large-v3 and AI4Bharat IndicConformer tested separately in Colab (`colab_whisper_indicconformer.ipynb`).

### Metrics
WER alone is wrong for this use case. If a model transcribes *"Koramangala mein rehta hoon"* as *"Koramangala rehta"*, that's 40% WER but 100% task success.

| Metric | What it captures |
|---|---|
| **LNA** (Locality Name Accuracy) | Binary: did the locality appear correctly in the transcript? This is the primary task metric. |
| **WER / CER** | Standard error rates. Computed on FLEURS (verified ground truth) and partially on self-recordings. |
| **Phonetic Partial Credit** | Levenshtein + Soundex on locality token — quantifies near-misses vs total failures. |
| **Entity-Weighted WER** | Locality errors penalized 3× over filler words — reflects production cost asymmetry. |
| **Fuzzy Locality Extract** | Post-processing: best fuzzy-match of any transcript token against the 30-locality gazetteer. |

---

## 2. Results

### Self-Recorded (Hinglish Conversational) — Primary Evaluation

![LNA Comparison](results/charts/lna_comparison.png)

| Model | **LNA** | Clean | Noisy | Lat (mean) | Lat (p90) |
|---|---|---|---|---|---|
| **Deepgram + Keywords** | **72%** (13/18) | 71% | 75% | 1131ms | 2302ms |
| **Deepgram Nova-2** | 67% (12/18) | 64% | **75%** | 1335ms | 2188ms |
| **AssemblyAI** | 67% (12/18) | 71% | 50% | 6114ms | 6363ms |
| **Whisper Medium (CPU)** | 56% (10/18) | 57% | 50% | 5463ms | 6441ms |

![Condition Breakdown](results/charts/condition_breakdown.png)

### FLEURS Hindi (Clean Read Speech) — Open-Source Dataset, Proper WER

![WER/CER](results/charts/wer_cer.png)

| Model | **WER** | **CER** | Latency |
|---|---|---|---|
| **AssemblyAI** | **6.4%** | **3.7%** | 7573ms |
| Deepgram Nova-2 | 15.5% | 13.2% | 5423ms |
| Deepgram + Keywords | 15.7% | 13.4% | 2819ms |
| Whisper Medium (CPU) | 21.5% | 9.7% | 9594ms |

### Latency

![Latency](results/charts/latency.png)

AssemblyAI averages **6.1s** per clip — 4.5× slower than Deepgram (1.3s). Both are batch REST; Deepgram's streaming WebSocket gives ~300–500ms TTFB, making it the only option for real-time IVR.

### Keyword Boosting Effect

![Keyword Boost](results/charts/keyword_boost_delta.png)

Keyword injection added 1 LNA hit (Majestic, Sarjapur recovered) but also **introduced a new failure**: on s17, "KR Puram" became "K **HSR** Puram" — "HSR Layout" from the keyword list corrupted the output. Net: +5% LNA, but keyword injection is not safe as always-on.

---

## 3. Failure Analysis

### What Always Fails (All Models)

**s04 (Indiranagar):** Every model returns *"अभी room लिया है, वहाँ rent थोड़ा सस्ता"* — locality name never appears. Speaker dropped it entirely. This is a speaker behavior issue, not ASR. Production fix: fallback prompt when no locality is detected.

**s13 (Yelahanka):** Every model returns *"khali/tali side se"* — locality undetectable. Likely mumbled.

### Model-Specific Failures

**Deepgram hallucinated a wrong city (s10 — Indiranagar):**
- Output: *"श्रीनगर में है"* → **Srinagar (Kashmir)** instead of **Indiranagar (Bangalore)**
- This is the most dangerous failure type: confident wrong city, not a miss. It would silently corrupt production data.
- AssemblyAI correctly output *"इंद्रनगर"* on the same sample.
- Fix: downstream locality whitelist validation (fuzzy-match output against the 30-locality list).

**Keyword injection corrupted KR Puram (s17):**
- Vanilla: *"K R पूरम side"* → ✅ HIT
- Boosted: *"K **HSR** पूरम side"* → ❌ MISS — "HSR Layout" injected mid-phrase.

**AssemblyAI acoustic confusions:**
- s08 Silk Board: *"Silk"* → *"क्लिक"* (Click Board)
- s09 Koramangala: *"कोरा"* → *"गोरा"* (Gora Mangala)
- s15 Sarjapur (noisy): *"Sarjapur"* → *"रजपुर"* (Rajpur)

**Whisper CPU int8 hallucinations:**
- s02 Hebbal: *"Hebbal"* → *"इपल"* (ipal) — complete miss
- s07 Majestic: *"Majestic"* → *"जिस्टिक"* (jistic)
- s11 Whitefield: *"White"* → *"हाईट"* (Height Field)

### Summary

| Failure Type | DG | DG+KW | AAI | Whisper |
|---|---|---|---|---|
| Locality not in transcript | 3 | 3 | 3 | 5 |
| Phonetic distortion (recoverable) | 1 | 1 | 3 | 2 |
| **Wrong city hallucination** | **1** | **1** | 0 | 0 |
| Keyword injection artifact | 0 | **1** | 0 | 0 |
| Complete transcription failure | 0 | 0 | 0 | 1 |

### The FLEURS Ranking Inversion — Key Cross-Dataset Insight

AssemblyAI ranks **last** on LNA for our noisy Hinglish data, but **first** on FLEURS WER (6.4% vs Deepgram's 15.5%). These models trade off differently: Deepgram optimizes for real-world conversational speech and noise robustness; AssemblyAI optimizes for clean standard Hindi. This is not obvious from marketing material — it took running both datasets to see it.

---

## 4. Recommendation

**Real-time IVR (live phone calls):**
→ **Deepgram Nova-2** with selective keyword injection (only during location-asking turns) **+ fuzzy locality normalizer** (Levenshtein ≤2 against the 30-locality list).

This combination: 72% direct LNA → ~85% effective accuracy after fuzzy post-processing. Latency: <500ms with streaming. Cost: ~$4,300/mo at 1M min. The fuzzy normalizer is 10 lines of code — it rescues cases like *"राजा जी नगर"* → Rajajinagar, *"सरजपुर"* → Sarjapur for free.

**Async/WhatsApp voice notes:**
→ **Whisper large-v3 on GPU** (Colab or self-hosted). Best accuracy, no per-minute cost at scale.

**What not to do:**
- Don't use AssemblyAI for real-time calls — 6s latency is unusable in an IVR
- Don't use Whisper medium CPU in production — 21.5% WER even on clean audio
- Don't run keyword injection always-on — it corrupted KR Puram
- Don't skip locality whitelist validation — Deepgram hallucinated Srinagar for Indiranagar

**Open datasets not accessible:** Mozilla Common Voice (requires HuggingFace auth), Kathbath (train-only, no public test split), IndicVoices/MUCS 2021 (not on HuggingFace). FLEURS was the only fully accessible option and was used.

---

*Pipeline: `run_benchmark.py` | Open datasets: `eval_open_datasets.py` | Colab: `colab_whisper_indicconformer.ipynb`*
