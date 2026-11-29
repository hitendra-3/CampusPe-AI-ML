"""
Phase 2: Exploratory Data Analysis (EDA)
Generates 5 clear visualizations in reports/figures/ and writes 5 concrete,
data-backed findings to reports/eda_findings.md.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import SUITABILITY_LABELS


def main() -> None:
    data_path = ROOT_DIR / "data" / "dataset.csv"
    fig_dir = ROOT_DIR / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Class distribution bar chart
    counts = df["suitability"].value_counts().reindex(SUITABILITY_LABELS, fill_value=0)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    colors = ["#d9534f", "#f0ad4e", "#5cb85c"]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="#333333", linewidth=0.8)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            str(int(bar.get_height())),
            ha="center",
            fontweight="bold",
        )
    ax.set_title("1. Dataset Class Distribution (Suitability Labels)")
    ax.set_ylabel("Number of Resume-JD Pairs")
    ax.set_ylim(0, max(counts.values) + 18)
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_1_class_distribution.png", dpi=150)
    plt.close()

    # 2. Core Technical Mandatory vs Preferred Skill Coverage by Suitability
    grouped = df.groupby("suitability")[["core_ml_skill_coverage", "preferred_skill_coverage"]].mean().reindex(SUITABILITY_LABELS)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(SUITABILITY_LABELS))
    width = 0.35
    ax.bar(x - width / 2, grouped["core_ml_skill_coverage"], width, label="Core Technical Mandatory Coverage", color="#2b6cb0")
    ax.bar(x + width / 2, grouped["preferred_skill_coverage"], width, label="Preferred Coverage", color="#63b3ed")
    ax.set_xticks(x)
    ax.set_xticklabels(SUITABILITY_LABELS)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Average Coverage (0 to 1)")
    ax.set_title("2. Core Technical Mandatory vs. Preferred Skill Coverage")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_2_mandatory_vs_preferred.png", dpi=150)
    plt.close()

    # 3. Text Similarity vs Core Technical Coverage Scatter
    fig, ax = plt.subplots(figsize=(7, 4.5))
    palette = {"Unsuitable": "#d9534f", "Partially Suitable": "#f0ad4e", "Suitable": "#5cb85c"}
    for label in SUITABILITY_LABELS:
        sub = df[df["suitability"] == label]
        ax.scatter(
            sub["text_similarity"],
            sub["core_ml_skill_coverage"],
            label=label,
            color=palette[label],
            alpha=0.75,
            edgecolors="white",
            s=55,
        )
    ax.set_xlabel("TF-IDF Text Similarity")
    ax.set_ylabel("Core Technical Mandatory Coverage")
    ax.set_title("3. Text Similarity vs. Core Mandatory Coverage (Why Similarity Alone Fails)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_3_similarity_vs_mandatory.png", dpi=150)
    plt.close()

    # 4. Demonstrated vs Listed-Only Technical Skill Ratios
    ev_grp = df.groupby("suitability")[["demonstrated_ml_skill_ratio", "listed_ml_skill_ratio"]].mean().reindex(SUITABILITY_LABELS)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x - width / 2, ev_grp["demonstrated_ml_skill_ratio"], width, label="Demonstrated in Projects/Work", color="#2f855a")
    ax.bar(x + width / 2, ev_grp["listed_ml_skill_ratio"], width, label="Listed Only (No Practical Proof)", color="#dd6b20")
    ax.set_xticks(x)
    ax.set_xticklabels(SUITABILITY_LABELS)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Average Ratio of Technical Skills")
    ax.set_title("4. Practical Evidence (Demonstrated) vs. Listed-Only Skills")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_4_gaps_vs_unknown.png", dpi=150)
    plt.close()

    # 5. Matching Score Distribution Across Suitability Classes
    cov_counts = {str(k): int(v) for k, v in df["information_coverage"].value_counts().items()}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    data_to_plot = [df[df["suitability"] == lbl]["matching_score"].values for lbl in SUITABILITY_LABELS]
    bp = ax.boxplot(data_to_plot, tick_labels=SUITABILITY_LABELS, patch_artist=True)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_ylabel("Documented Matching Score (0–100)")
    ax.set_title("5. Matching Score Distribution Across Suitability Classes")
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_5_matching_score_boxplot.png", dpi=150)
    plt.close()

    mand_means = grouped["core_ml_skill_coverage"].to_dict()
    pref_means = grouped["preferred_skill_coverage"].to_dict()
    sim_means = df.groupby("suitability")["text_similarity"].mean().to_dict()
    demo_means = ev_grp["demonstrated_ml_skill_ratio"].to_dict()
    listed_means = ev_grp["listed_ml_skill_ratio"].to_dict()
    score_means = df.groupby("suitability")["matching_score"].mean().to_dict()
    unsuitable_high_sim = df[(df["suitability"] == "Unsuitable") & (df["text_similarity"] >= 0.20)].shape[0]

    findings_md = f"""# Exploratory Data Analysis (EDA) — Five Key Findings

Dataset size: **{len(df)}** labeled Resume–Job Description pairs across **{df['target_role'].nunique()}** technical roles and **{df['archetype'].nunique()}** candidate archetypes.

## Finding 1: Representative Class Balance Across 12 Archetypes
- **Suitable**: {int(counts['Suitable'])} samples ({counts['Suitable']/len(df)*100:.1f}%)
- **Partially Suitable**: {int(counts['Partially Suitable'])} samples ({counts['Partially Suitable']/len(df)*100:.1f}%)
- **Unsuitable**: {int(counts['Unsuitable'])} samples ({counts['Unsuitable']/len(df)*100:.1f}%)
- **Why it matters**: Balanced representation across diverse failure/partial modes ensures Macro F1 reflects genuine multi-class discrimination.
- Chart: `reports/figures/eda_1_class_distribution.png`

## Finding 2: Core Technical Mandatory Coverage Separates Classes Better Than Preferred Skills
- Average **Core Technical Mandatory Coverage**: Suitable = `{mand_means['Suitable']:.2f}`, Partially Suitable = `{mand_means['Partially Suitable']:.2f}`, Unsuitable = `{mand_means['Unsuitable']:.2f}`.
- Average **Preferred Skill Coverage**: Suitable = `{pref_means['Suitable']:.2f}`, Partially Suitable = `{pref_means['Partially Suitable']:.2f}`, Unsuitable = `{pref_means['Unsuitable']:.2f}`.
- **Why it matters**: Weighting core technical mandatory skills separately from preferred/soft requirements prevents minor nice-to-have gaps from masking missing core skills.
- Chart: `reports/figures/eda_2_mandatory_vs_preferred.png`

## Finding 3: Text Similarity Alone Is Misleading
- Average TF-IDF similarity overlaps across classes: Suitable = `{sim_means['Suitable']:.2f}`, Partially Suitable = `{sim_means['Partially Suitable']:.2f}`, Unsuitable = `{sim_means['Unsuitable']:.2f}`.
- Even among **Unsuitable** resumes, **{unsuitable_high_sim}** cases have text similarity `>= 0.20` (due to buzzwords, role titles, or wrong-domain project overlap).
- **Why it matters**: Confirms why structured evidence features are essential alongside text similarity.
- Chart: `reports/figures/eda_3_similarity_vs_mandatory.png`

## Finding 4: Demonstrated Practical Evidence vs. Listed-Only Skills Distinguishes Real Readiness
- Average **Demonstrated Technical Skill Ratio**: Suitable = `{demo_means['Suitable']:.2f}`, Partially Suitable = `{demo_means['Partially Suitable']:.2f}`, Unsuitable = `{demo_means['Unsuitable']:.2f}`.
- Average **Listed-Only Skill Ratio**: Suitable = `{listed_means['Suitable']:.2f}`, Partially Suitable = `{listed_means['Partially Suitable']:.2f}`, Unsuitable = `{listed_means['Unsuitable']:.2f}`.
- **Why it matters**: Candidates who only list skills without project/work proof are systematically separated from candidates who demonstrate applied usage.
- Chart: `reports/figures/eda_4_gaps_vs_unknown.png`

## Finding 5: Information Coverage & Rubric Score Overlap Motivate Independent ML + Disagreement Checks
- Information coverage breakdown: `{cov_counts}`.
- Mean Matching Score (0–100): Suitable = `{score_means['Suitable']:.1f}`, Partially Suitable = `{score_means['Partially Suitable']:.1f}`, Unsuitable = `{score_means['Unsuitable']:.1f}`.
- Noticeable overlap exists between classes when candidates have transferable analytics skills or sparse resumes, motivating both our **Reliability Warning** and our **Rubric vs. ML Disagreement Indicator**.
- Chart: `reports/figures/eda_5_matching_score_boxplot.png`
"""
    findings_path = ROOT_DIR / "reports" / "eda_findings.md"
    findings_path.write_text(findings_md, encoding="utf-8")
    print(f"Generated 5 EDA figures in {fig_dir} and summary in {findings_path}")


if __name__ == "__main__":
    main()
