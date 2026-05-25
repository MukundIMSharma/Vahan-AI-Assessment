"""Generate charts for the benchmark report."""
import os
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path


COLORS = {
    "deepgram_nova2": "#1f77b4",
    "deepgram_nova2_boosted": "#2ca02c",
    "assemblyai": "#ff7f0e",
    "whisper_medium": "#9467bd",
    "whisper_large-v3": "#d62728",
}

MODEL_LABELS = {
    "deepgram_nova2": "Deepgram Nova-2",
    "deepgram_nova2_boosted": "Deepgram Nova-2\n(keyword boosted)",
    "assemblyai": "AssemblyAI",
    "whisper_medium": "Whisper Medium",
    "whisper_large-v3": "Whisper Large-v3",
}


def _color(model: str) -> str:
    return COLORS.get(model, "#aaaaaa")


def _label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def plot_lna_comparison(df: pd.DataFrame, out_dir: str):
    """Bar chart: Locality Name Accuracy by model."""
    lna = df.groupby("model")["lna_hit"].mean().reset_index()
    lna["lna_pct"] = lna["lna_hit"] * 100
    lna = lna.sort_values("lna_pct", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        lna["model"].map(_label),
        lna["lna_pct"],
        color=[_color(m) for m in lna["model"]],
        edgecolor="white",
        linewidth=0.8,
    )
    for bar, val in zip(bars, lna["lna_pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                f"{val:.0f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylim(0, 110)
    ax.set_ylabel("Locality Name Accuracy (%)", fontsize=12)
    ax.set_title("Locality Name Accuracy — All Models\n(Did the ASR correctly capture the Bangalore locality?)", fontsize=13)
    ax.axhline(100, color="gray", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "lna_comparison.png"), dpi=150)
    plt.close()


def plot_wer_cer(df: pd.DataFrame, out_dir: str):
    """Grouped bar: WER vs CER by model (only samples with known ground truth)."""
    valid = df[df["reference"].notna() & (df["reference"] != "")].copy()
    if valid.empty:
        return

    agg = valid.groupby("model")[["wer", "cer"]].mean().reset_index()
    agg = agg.sort_values("wer")

    x = np.arange(len(agg))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - w / 2, agg["wer"] * 100, w, label="WER", color="#1f77b4", alpha=0.85)
    bars2 = ax.bar(x + w / 2, agg["cer"] * 100, w, label="CER", color="#ff7f0e", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([_label(m) for m in agg["model"]], fontsize=10)
    ax.set_ylabel("Error Rate (%)")
    ax.set_title("Word Error Rate vs Character Error Rate by Model")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "wer_cer.png"), dpi=150)
    plt.close()


def plot_latency(df: pd.DataFrame, out_dir: str):
    """Box plot of per-sample latency by model."""
    lat = df[df["latency_ms"].notna()].copy()
    if lat.empty:
        return

    models = lat["model"].unique()
    data = [lat[lat["model"] == m]["latency_ms"].values for m in models]
    labels = [_label(m) for m in models]

    fig, ax = plt.subplots(figsize=(9, 5))
    bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=False)
    for patch, model in zip(bp["boxes"], models):
        patch.set_facecolor(_color(model))
        patch.set_alpha(0.7)

    ax.set_ylabel("Latency (ms)")
    ax.set_title("End-to-End Transcription Latency per Sample")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "latency.png"), dpi=150)
    plt.close()


def plot_condition_breakdown(df: pd.DataFrame, out_dir: str):
    """Grouped bar: LNA by model × condition (clean vs bg_noise)."""
    agg = df.groupby(["model", "condition"])["lna_hit"].mean().unstack(fill_value=0) * 100
    if agg.empty:
        return

    models = agg.index.tolist()
    conditions = agg.columns.tolist()
    x = np.arange(len(models))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    cond_colors = {"clean": "#2196F3", "bg_noise": "#F44336"}
    for i, cond in enumerate(conditions):
        vals = agg[cond].values
        offset = (i - len(conditions) / 2 + 0.5) * w
        ax.bar(x + offset, vals, w, label=cond.replace("_", " ").title(),
               color=cond_colors.get(cond, "#aaaaaa"), alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([_label(m) for m in models], fontsize=10)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Locality Name Accuracy (%)")
    ax.set_title("LNA by Model and Recording Condition\n(Clean vs Background Noise)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "condition_breakdown.png"), dpi=150)
    plt.close()


def plot_phonetic_partial_credit(df: pd.DataFrame, out_dir: str):
    """Scatter: phonetic partial credit by model (shows near-misses vs total misses)."""
    agg = df.groupby("model")["phonetic_partial_credit"].mean().reset_index()
    lna = df.groupby("model")["lna_hit"].mean().reset_index()
    merged = agg.merge(lna, on="model")
    merged["lna_pct"] = merged["lna_hit"] * 100
    merged["ppc_pct"] = merged["phonetic_partial_credit"] * 100

    fig, ax = plt.subplots(figsize=(7, 6))
    for _, row in merged.iterrows():
        ax.scatter(row["ppc_pct"], row["lna_pct"], s=120, color=_color(row["model"]),
                   label=_label(row["model"]), zorder=3)
        ax.annotate(_label(row["model"]), (row["ppc_pct"], row["lna_pct"]),
                    textcoords="offset points", xytext=(6, 3), fontsize=9)

    ax.set_xlabel("Phonetic Partial Credit (%)\n(how phonetically close even wrong transcripts are)")
    ax.set_ylabel("Locality Name Accuracy (%)")
    ax.set_title("Exact Hit vs Phonetic Closeness\n(top-right = best)")
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "phonetic_vs_lna.png"), dpi=150)
    plt.close()


def plot_keyword_boost_delta(df: pd.DataFrame, out_dir: str):
    """Compare Deepgram vanilla vs keyword-boosted LNA."""
    base = df[df["model"] == "deepgram_nova2"]["lna_hit"].mean()
    boosted = df[df["model"] == "deepgram_nova2_boosted"]["lna_hit"].mean()
    if pd.isna(base) or pd.isna(boosted):
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    vals = [base * 100, boosted * 100]
    labels = ["Nova-2\nVanilla", "Nova-2\nKeyword Boosted"]
    colors = [_color("deepgram_nova2"), _color("deepgram_nova2_boosted")]
    bars = ax.bar(labels, vals, color=colors, width=0.5, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{v:.0f}%", ha="center", fontsize=13, fontweight="bold")

    delta = boosted * 100 - base * 100
    ax.set_title(f"Keyword Boosting Impact on Deepgram\n(Δ = {delta:+.1f}% LNA)")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Locality Name Accuracy (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "keyword_boost_delta.png"), dpi=150)
    plt.close()


def generate_all_charts(results_csv: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(results_csv)
    plot_lna_comparison(df, out_dir)
    plot_wer_cer(df, out_dir)
    plot_latency(df, out_dir)
    plot_condition_breakdown(df, out_dir)
    plot_phonetic_partial_credit(df, out_dir)
    plot_keyword_boost_delta(df, out_dir)
    print(f"Charts saved to {out_dir}")
