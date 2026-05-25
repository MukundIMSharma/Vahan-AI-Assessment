#!/usr/bin/env python3
"""
Open-source dataset evaluation.
Downloads subsets of FLEURS (Hindi), Mozilla Common Voice (Hindi), and Kathbath,
runs all ASR models, computes WER/CER/LNA, and appends to the benchmark report.

Usage:
    python eval_open_datasets.py
    python eval_open_datasets.py --datasets fleurs common_voice
    python eval_open_datasets.py --n-samples 20
"""
import os, sys, json, csv, time, argparse
import numpy as np
import soundfile as sf
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))

from models.deepgram_asr  import DeepgramASR
from models.assemblyai_asr import AssemblyAIASR
from models.whisper_asr   import WhisperASR
from metrics.wer_cer      import compute_wer, compute_cer
from metrics.locality_accuracy import locality_name_accuracy, phonetic_partial_credit, fuzzy_locality_extract

AUDIO_DIR   = Path("audio/open_datasets")
RESULTS_DIR = Path("results")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# ─── dataset loaders ──────────────────────────────────────────────────────────

def load_fleurs(n: int = 25):
    """google/fleurs hi_in — clean multi-speaker Hindi, has ground truth."""
    from datasets import load_dataset
    print(f"  Streaming FLEURS Hindi (test split, {n} samples)...")
    ds = load_dataset("google/fleurs", "hi_in", split="test", streaming=True)
    samples = []
    for i, ex in enumerate(ds):
        if i >= n:
            break
        audio   = ex["audio"]
        arr     = np.array(audio["array"], dtype=np.float32)
        sr      = audio["sampling_rate"]
        fname   = AUDIO_DIR / f"fleurs_{i:03d}.wav"
        sf.write(str(fname), arr, sr)
        samples.append({
            "id":        f"fleurs_{i:03d}",
            "file":      fname.name,
            "path":      str(fname),
            "dataset":   "fleurs",
            "reference": ex["transcription"].strip(),
            "condition": "clean",
            "locality":  None,
            "gender":    ex.get("gender", ""),
        })
        print(f"    [{i+1}/{n}] saved {fname.name}  ref: {ex['transcription'][:60]}")
    return samples


def load_common_voice(n: int = 25):
    """mozilla-foundation/common_voice_17_0 hi — crowd-sourced, variable quality."""
    from datasets import load_dataset
    print(f"  Streaming Common Voice Hindi (test split, {n} samples)...")
    # Requires HF login for newer versions; fall back to v11 which is open
    for version in ["mozilla-foundation/common_voice_17_0",
                    "mozilla-foundation/common_voice_13_0",
                    "mozilla-foundation/common_voice_11_0"]:
        try:
            ds = load_dataset(version, "hi", split="test",
                              streaming=True, trust_remote_code=False)
            samples = []
            for i, ex in enumerate(ds):
                if i >= n:
                    break
                audio = ex["audio"]
                arr   = np.array(audio["array"], dtype=np.float32)
                sr    = audio["sampling_rate"]
                fname = AUDIO_DIR / f"cv_{i:03d}.wav"
                sf.write(str(fname), arr, sr)
                ref = (ex.get("sentence") or ex.get("transcription") or "").strip()
                samples.append({
                    "id":        f"cv_{i:03d}",
                    "file":      fname.name,
                    "path":      str(fname),
                    "dataset":   "common_voice",
                    "reference": ref,
                    "condition": "clean",
                    "locality":  None,
                    "gender":    ex.get("gender", ""),
                })
                print(f"    [{i+1}/{n}] saved {fname.name}  ref: {ref[:60]}")
            print(f"  Using {version}")
            return samples
        except Exception as e:
            print(f"  {version} failed: {e}")
    return []


def load_kathbath(n: int = 25):
    """ai4bharat/kathbath — Hindi read + spontaneous, varied accents."""
    from datasets import load_dataset
    print(f"  Streaming Kathbath (known_test, {n} samples)...")
    try:
        ds = load_dataset("ai4bharat/kathbath", "hi", split="test",
                          streaming=True, trust_remote_code=False)
        samples = []
        for i, ex in enumerate(ds):
            if i >= n:
                break
            audio = ex["audio"]
            arr   = np.array(audio["array"], dtype=np.float32)
            sr    = audio["sampling_rate"]
            fname = AUDIO_DIR / f"kathbath_{i:03d}.wav"
            sf.write(str(fname), arr, sr)
            ref = (ex.get("transcription") or ex.get("sentence") or "").strip()
            samples.append({
                "id":        f"kathbath_{i:03d}",
                "file":      fname.name,
                "path":      str(fname),
                "dataset":   "kathbath",
                "reference": ref,
                "condition": "clean",
                "locality":  None,
                "gender":    ex.get("gender", ""),
            })
            print(f"    [{i+1}/{n}] saved {fname.name}  ref: {ref[:60]}")
        return samples
    except Exception as e:
        print(f"  Kathbath failed: {e}")
        return []


# ─── inference ────────────────────────────────────────────────────────────────

def build_models(skip_whisper=False):
    models = []
    dg  = os.environ.get("DEEPGRAM_API_KEY", "")
    aai = os.environ.get("ASSEMBLYAI_API_KEY", "")
    if dg:
        models.append(DeepgramASR(dg, keyword_boost=False))
        models.append(DeepgramASR(dg, keyword_boost=True))
    if aai:
        models.append(AssemblyAIASR(aai))
    if not skip_whisper:
        print("Loading Whisper medium...")
        models.append(WhisperASR("medium", device="cpu", compute_type="int8"))
    return models


def run_on_samples(models, samples):
    rows = []
    for model in models:
        print(f"\n  [{model.name}]")
        for s in samples:
            t0  = time.perf_counter()
            res = model.transcribe(s["path"], s["id"])
            elapsed = (time.perf_counter() - t0) * 1000

            ref = s["reference"]
            hyp = res.transcript or ""
            wer = compute_wer(ref, hyp) if ref else None
            cer = compute_cer(ref, hyp) if ref else None
            lna = locality_name_accuracy(hyp, s["locality"]) if s["locality"] else None
            ppc = phonetic_partial_credit(hyp, s["locality"])["partial_credit"] if s["locality"] else None

            status = ("LNA-HIT" if lna else "LNA-MISS") if lna is not None else f"WER={wer:.2f}" if wer is not None else "ERR"
            lat = res.latency_ms or elapsed
            print(f"    {s['id']:15s} {status:10s} | {lat:.0f}ms | {hyp[:55]}")

            rows.append({
                "model":       model.name,
                "sample_id":   s["id"],
                "dataset":     s["dataset"],
                "file":        s["file"],
                "condition":   s["condition"],
                "locality":    s["locality"] or "",
                "reference":   ref,
                "transcript":  hyp,
                "wer":         wer,
                "cer":         cer,
                "lna_hit":     lna,
                "phonetic_partial_credit": ppc,
                "latency_ms":  lat,
                "confidence":  res.confidence,
                "error":       res.error or "",
            })
    return rows


# ─── report ───────────────────────────────────────────────────────────────────

def print_summary(rows, dataset_name):
    from collections import defaultdict
    import statistics

    by_model = defaultdict(list)
    for r in rows:
        if r["dataset"] == dataset_name:
            by_model[r["model"]].append(r)

    print(f"\n{'='*60}")
    print(f"  {dataset_name.upper()} RESULTS")
    print(f"{'='*60}")
    print(f"  {'Model':30s} {'WER':>6} {'CER':>6} {'Lat(ms)':>8}")
    print(f"  {'-'*55}")
    for model, rs in sorted(by_model.items()):
        wers = [r["wer"] for r in rs if r["wer"] is not None]
        cers = [r["cer"] for r in rs if r["cer"] is not None]
        lats = [r["latency_ms"] for r in rs if r["latency_ms"]]
        mean_wer = statistics.mean(wers) if wers else float("nan")
        mean_cer = statistics.mean(cers) if cers else float("nan")
        mean_lat = statistics.mean(lats) if lats else float("nan")
        print(f"  {model:30s} {mean_wer*100:5.1f}% {mean_cer*100:5.1f}% {mean_lat:8.0f}ms")


def append_to_report(all_rows, out_path="report_open_datasets.md"):
    from collections import defaultdict
    import statistics

    lines = ["# Open-Source Dataset Results\n",
             "Supplementary evaluation on FLEURS, Common Voice, and Kathbath.\n",
             "These datasets provide ground truth transcripts, enabling proper WER/CER computation.\n\n---\n"]

    datasets = list({r["dataset"] for r in all_rows})
    for ds in sorted(datasets):
        rows = [r for r in all_rows if r["dataset"] == ds]
        by_model = defaultdict(list)
        for r in rows:
            by_model[r["model"]].append(r)

        n = len(rows) // max(len(by_model), 1)
        lines.append(f"\n## {ds.replace('_',' ').title()} ({n} samples)\n\n")
        lines.append("| Model | WER | CER | Latency |\n|---|---|---|---|\n")

        for model in ["deepgram_nova2", "deepgram_nova2_boosted", "assemblyai", "whisper_medium"]:
            rs = by_model.get(model, [])
            if not rs:
                continue
            wers = [r["wer"] for r in rs if r["wer"] is not None]
            cers = [r["cer"] for r in rs if r["cer"] is not None]
            lats = [r["latency_ms"] for r in rs if r["latency_ms"]]
            mw = f"{statistics.mean(wers)*100:.1f}%" if wers else "N/A"
            mc = f"{statistics.mean(cers)*100:.1f}%" if cers else "N/A"
            ml = f"{statistics.mean(lats):.0f}ms" if lats else "N/A"
            lines.append(f"| {model} | {mw} | {mc} | {ml} |\n")

        # Worst 5 samples (highest WER) across all models for this dataset
        by_sample = defaultdict(list)
        for r in rows:
            if r["wer"] is not None:
                by_sample[r["sample_id"]].append(r)
        worst = sorted(by_sample.items(),
                       key=lambda x: statistics.mean(r["wer"] for r in x[1] if r["wer"] is not None),
                       reverse=True)[:5]
        if worst:
            lines.append("\n**Hardest samples (highest avg WER):**\n\n")
            lines.append("| ID | Reference | Best Transcript | Avg WER |\n|---|---|---|---|\n")
            for sid, srows in worst:
                avg_wer = statistics.mean(r["wer"] for r in srows if r["wer"] is not None)
                ref = srows[0]["reference"][:55]
                best_hyp = min(srows, key=lambda r: r["wer"] if r["wer"] is not None else 999)
                lines.append(f"| {sid} | {ref} | {best_hyp['transcript'][:55]} | {avg_wer*100:.0f}% |\n")

    with open(out_path, "w") as f:
        f.writelines(lines)
    print(f"\nReport written: {out_path}")


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        choices=["fleurs", "common_voice", "kathbath"],
                        default=["fleurs", "common_voice", "kathbath"])
    parser.add_argument("--n-samples", type=int, default=25)
    parser.add_argument("--skip-whisper", action="store_true")
    args = parser.parse_args()

    print("=== Open-Source Dataset Evaluation ===\n")
    print("Downloading audio samples...")

    all_samples = []
    if "fleurs" in args.datasets:
        all_samples += load_fleurs(args.n_samples)
    if "common_voice" in args.datasets:
        all_samples += load_common_voice(args.n_samples)
    if "kathbath" in args.datasets:
        all_samples += load_kathbath(args.n_samples)

    if not all_samples:
        print("No samples loaded. Exiting.")
        return

    print(f"\nTotal samples: {len(all_samples)}")
    print("\nRunning inference...")
    models = build_models(skip_whisper=args.skip_whisper)
    all_rows = run_on_samples(models, all_samples)

    # Save CSV
    ts = time.strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS_DIR / f"open_datasets_{ts}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nResults saved: {csv_path}")

    # Print summaries
    for ds in {r["dataset"] for r in all_rows}:
        print_summary(all_rows, ds)

    # Save raw json
    with open(RESULTS_DIR / f"open_datasets_{ts}.json", "w") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2)

    # Append to report
    append_to_report(all_rows)

    # Generate charts
    try:
        from analysis.visualize import generate_all_charts
        import pandas as pd
        df = pd.read_csv(csv_path)
        if "lna_hit" not in df.columns:
            df["lna_hit"] = False
        if "failure_modes" not in df.columns:
            df["failure_modes"] = ""
        if "phonetic_partial_credit" not in df.columns:
            df["phonetic_partial_credit"] = 0.0
        df.to_csv(csv_path, index=False)
        generate_all_charts(str(csv_path), "results/charts_open")
    except Exception as e:
        print(f"Charts skipped: {e}")


if __name__ == "__main__":
    main()
