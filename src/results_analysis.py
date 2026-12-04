
import json
import os

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from dotenv import load_dotenv

from .config import (
    ENV_PATH,
    PROCESSED_DATA_DIR,
    METRICS_DIR,
    SYSTEM_RESULTS_DIR,
    FIGURES_DIR,
    RESULTS_DIR
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

load_dotenv(ENV_PATH, override=True)

MODEL_ID = os.environ["JUDGE_LLM_MODEL"]

ANALYSIS_DIR = RESULTS_DIR / "analysis"

METRIC_LABELS = {
    "llm_context_precision_with_reference":
        "Context Precision",

    "context_recall":
        "Context Recall",

    "faithfulness":
        "Faithfulness",

    "answer_relevancy":
        "Answer Relevancy",

    "factual_correctness":
        "Factual Correctness"
}

METRICS = list(METRIC_LABELS)

CATEGORY_ORDER = [
    "factual",
    "technical",
    "comparative",
    "numerical",
    "false_premise"
]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# ==================================================
# 2. LOAD RESULTS
# ==================================================

def read_json(path):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def read_jsonl(path):

    with open(path, encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def load_results():

    scores = pd.read_csv(
        METRICS_DIR /
        f"ragas_{MODEL_ID}_full.csv"
    )

    dataset = pd.DataFrame(
        read_jsonl(
            PROCESSED_DATA_DIR /
            "evaluation_dataset.jsonl"
        )
    )

    coverage = read_json(
        SYSTEM_RESULTS_DIR /
        "document_coverage" /
        "coverage_summary_full.json"
    )

    robustness = read_json(
        SYSTEM_RESULTS_DIR /
        "robustness" /
        "system_summary.json"
    )

    expected_sources = pd.DataFrame(
        read_json(
            SYSTEM_RESULTS_DIR /
            "robustness" /
            "expected_source_results.json"
        )
    )

    errors = read_json(
        SYSTEM_RESULTS_DIR /
        "error_handling" /
        "error_handling_summary.json"
    )

    judge = pd.read_csv(
        SYSTEM_RESULTS_DIR /
        "judge_reliability" /
        "judge_reliability_summary.csv"
    )

    unsupported = pd.DataFrame(
        read_json(
            SYSTEM_RESULTS_DIR /
            "robustness" /
            "unsupported_questions.json"
        )
    )

    return (
        scores,
        dataset,
        coverage,
        robustness,
        expected_sources,
        errors,
        judge,
        unsupported
    )


# ==================================================
# 3. SAVE FIGURES
# ==================================================

def save_figure(fig, name):

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.tight_layout()

    for extension in ["png", "pdf"]:

        fig.savefig(
            FIGURES_DIR /
            f"{name}.{extension}",
            bbox_inches="tight"
        )

    plt.close(fig)

    print("Figure saved:", name)


# ==================================================
# 4. OVERALL RAGAS METRICS
# ==================================================

def plot_overall_metrics(scores):

    means = scores[METRICS].mean()

    labels = [
        METRIC_LABELS[metric]
        for metric in METRICS
    ]

    fig, ax = plt.subplots(
        figsize=(8, 4.5)
    )

    positions = np.arange(len(METRICS))

    bars = ax.barh(
        positions,
        means.values,
        color=[
            "#4477AA",
            "#4477AA",
            "#228833",
            "#228833",
            "#CC6677"
        ]
    )

    ax.set_yticks(
        positions,
        labels=labels
    )

    ax.invert_yaxis()

    ax.set_xlim(0, 1.08)

    ax.set_xlabel("Mean Ragas score")

    ax.set_title(
        f"Overall RAG quality (n={len(scores)})"
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=4
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    save_figure(
        fig,
        "01_overall_ragas_metrics"
    )


# ==================================================
# 5. CATEGORY-LEVEL HEATMAP
# ==================================================

def plot_category_heatmap(scores):

    means = (
        scores.groupby("category")[METRICS]
        .mean()
        .reindex(CATEGORY_ORDER)
    )

    counts = (
        scores.groupby("category")
        .size()
    )

    labels = [
        category.replace("_", " ").title()
        + f" (n={counts.get(category, 0)})"
        for category in means.index
    ]

    fig, ax = plt.subplots(
        figsize=(9, 4.8)
    )

    image = ax.imshow(
        means.values,
        cmap="RdYlGn",
        vmin=0,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(
        np.arange(len(METRICS)),
        labels=[
            "Context\nPrecision",
            "Context\nRecall",
            "Faithfulness",
            "Answer\nRelevancy",
            "Factual\nCorrectness"
        ]
    )

    ax.set_yticks(
        np.arange(len(labels)),
        labels=labels
    )

    for i in range(len(means)):

        for j in range(len(METRICS)):

            value = means.iloc[i, j]

            text = (
                f"{value:.2f}"
                if pd.notna(value)
                else "N/A"
            )

            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=11
            )

    ax.set_title(
        "RAG performance by question category"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Mean score"
    )

    save_figure(
        fig,
        "02_category_heatmap"
    )


# ==================================================
# 6. METRIC SCORE DISTRIBUTIONS
# ==================================================

def plot_metric_distributions(scores):

    values = [
        scores[metric].dropna().values
        for metric in METRICS
    ]

    labels = [
        METRIC_LABELS[metric]
        for metric in METRICS
    ]

    fig, ax = plt.subplots(
        figsize=(9, 4.8)
    )

    boxes = ax.boxplot(
        values,
        patch_artist=True,
        showmeans=True
    )

    for box in boxes["boxes"]:
        box.set_facecolor("#A8C5E5")

    ax.set_xticks(
        np.arange(1, len(labels) + 1),
        labels=labels,
        rotation=20,
        ha="right"
    )

    ax.set_ylabel("Metric score")

    ax.set_title(
        "Distribution of evaluation scores"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    save_figure(
        fig,
        "03_metric_distributions"
    )


# ==================================================
# 7. DOCUMENT DISCOVERABILITY
# ==================================================

def plot_document_coverage(
    coverage,
    robustness
):

    total = coverage[
        "total_collection_files"
    ]

    initial = coverage[
        "exact_documents_discovered"
    ]

    recovered = robustness[
        "missed_documents_recovered"
    ]

    cumulative = initial + recovered

    values = [
        coverage["exact_hit_at_1"] * 100,
        coverage["exact_hit_at_3"] * 100,
        coverage["exact_hit_at_5"] * 100,
        cumulative / total * 100
    ]

    labels = [
        "Hit@1",
        "Hit@3",
        "Hit@5",
        "Cumulative\nfollow-up"
    ]

    fig, ax = plt.subplots(
        figsize=(7.5, 4.5)
    )

    bars = ax.bar(
        labels,
        values,
        color=[
            "#4477AA",
            "#4477AA",
            "#4477AA",
            "#228833"
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=4
    )

    ax.set_ylim(0, 108)

    ax.set_ylabel(
        "Documents discovered (%)"
    )

    ax.set_title(
        f"Title-based discoverability "
        f"({total} source files)"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    save_figure(
        fig,
        "04_document_coverage"
    )


# ==================================================
# 8. ENDPOINT LATENCY
# ==================================================

def plot_latency(dataset):

    coverage_df = pd.read_csv(
        SYSTEM_RESULTS_DIR /
        "document_coverage" /
        "coverage_results_full.csv"
    )

    # Remove repeated observations caused
    # by duplicate title queries.

    coverage_df = coverage_df.drop_duplicates(
        subset=["query"]
    )

    chat_latency = pd.to_numeric(

        dataset.loc[
            dataset["success"] == True,
            "latency_seconds"
        ],

        errors="coerce"

    ).dropna()

    retrieval_latency = pd.to_numeric(

        coverage_df.loc[
            coverage_df["success"] == True,
            "latency_seconds"
        ],

        errors="coerce"

    ).dropna()

    fig, ax = plt.subplots(
        figsize=(7.5, 4.5)
    )

    boxes = ax.boxplot(
        [
            chat_latency.values,
            retrieval_latency.values
        ],
        patch_artist=True,
        showmeans=True
    )

    colors = [
        "#4477AA",
        "#66CCAA"
    ]

    for box, color in zip(
        boxes["boxes"],
        colors
    ):

        box.set_facecolor(color)

    ax.set_xticks(
        [1, 2],
        labels=[
            f"Chat\n(n={len(chat_latency)})",
            f"Context\n(n={len(retrieval_latency)})"
        ]
    )

    ax.set_ylabel("Latency (seconds)")

    ax.set_title(
        "API response latency by endpoint"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    save_figure(
        fig,
        "05_endpoint_latency"
    )

    summary = pd.DataFrame([

        {
            "endpoint": name,
            "n": len(values),
            "mean": values.mean(),
            "median": values.median(),
            "std": values.std(),
            "p25": values.quantile(0.25),
            "p75": values.quantile(0.75),
            "p95": values.quantile(0.95),
            "min": values.min(),
            "max": values.max()
        }

        for name, values in [

            ("chat", chat_latency),

            ("context", retrieval_latency)
        ]
    ])

    return summary


# ==================================================
# 9. JUDGE REPEATABILITY
# ==================================================

def plot_judge_reliability(judge):

    positions = np.arange(len(judge))

    fig, ax = plt.subplots(
        figsize=(8, 4.5)
    )

    ax.bar(
        positions - 0.18,
        judge["original_score"],
        width=0.36,
        label="Original score",
        color="#999999"
    )

    ax.bar(
        positions + 0.18,
        judge["mean_score"],
        width=0.36,
        yerr=judge["std_score"].fillna(0),
        capsize=4,
        label="Repeated mean ± SD",
        color="#4477AA"
    )

    ax.set_xticks(
        positions,
        labels=judge["question_id"]
    )

    ax.set_ylim(0, 1.12)

    ax.set_ylabel(
        "Factual Correctness"
    )

    ax.set_title(
        "LLM judge repeatability"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    save_figure(
        fig,
        "06_judge_reliability"
    )


# ==================================================
# 10. QUESTION-LEVEL FAILURE ANALYSIS
# ==================================================

def analyze_failures(
    scores,
    dataset,
    expected_sources
):

    columns = [
        "question_id",
        "user_input",
        "reference",
        "response",
        "expected_sources",
        "retrieved_sources",
        "supporting_evidence"
    ]

    available_columns = [
        column for column in columns
        if column in dataset.columns
    ]

    merged = scores.merge(

        dataset[available_columns],

        on="question_id",

        how="left",

        validate="one_to_one"
    )

    source_columns = [
        "question_id",
        "source_hit_at_5",
        "source_recall_at_5",
        "all_sources_retrieved"
    ]

    merged = merged.merge(

        expected_sources[source_columns],

        on="question_id",

        how="left",

        validate="one_to_one"
    )

    # Diagnostic flags, not independently
    # verified causal classifications.

    merged["source_missing"] = (
        merged["source_recall_at_5"] < 1
    )

    merged["low_context_recall"] = (
        merged["context_recall"] < 0.5
    )

    merged["low_faithfulness"] = (
        merged["faithfulness"] < 0.5
    )

    merged["low_factual_correctness"] = (
        merged["factual_correctness"] < 0.5
    )

    merged["zero_answer_relevancy"] = (
        merged["answer_relevancy"] == 0
    )

    failures = merged.loc[

        merged["source_missing"]
        | merged["low_context_recall"]
        | merged["low_faithfulness"]
        | merged["low_factual_correctness"]
        | merged["zero_answer_relevancy"]

    ].copy()

    failures = failures.sort_values(
        "factual_correctness"
    )

    return merged, failures


# ==================================================
# 11. EXPORT EXCEL
# ==================================================

def excel_safe(df):

    result = df.copy()

    for column in result.columns:

        result[column] = result[column].apply(

            lambda value:

            json.dumps(
                value,
                ensure_ascii=False
            )

            if isinstance(value, (list, dict))

            else value
        )

    return result


def export_analysis(
    scores,
    merged,
    failures,
    coverage,
    robustness,
    errors,
    judge,
    unsupported,
    latency
):

    overall = pd.DataFrame({

        "mean": scores[METRICS].mean(),

        "median": scores[METRICS].median(),

        "std": scores[METRICS].std(),

        "min": scores[METRICS].min(),

        "max": scores[METRICS].max(),

        "valid_n": scores[METRICS].count()
    })

    category = scores.groupby(
        "category"
    )[METRICS].mean()

    category.insert(

        0,

        "n",

        scores.groupby("category").size()
    )

    output_path = (
        ANALYSIS_DIR /
        "final_evaluation_analysis.xlsx"
    )

    with pd.ExcelWriter(
        output_path,
        engine="openpyxl"
    ) as writer:

        overall.to_excel(
            writer,
            sheet_name="Overall Ragas"
        )

        category.to_excel(
            writer,
            sheet_name="Category Results"
        )

        excel_safe(merged).to_excel(
            writer,
            sheet_name="Question Details",
            index=False
        )

        excel_safe(failures).to_excel(
            writer,
            sheet_name="Failure Cases",
            index=False
        )

        pd.DataFrame(
            list(coverage.items()),
            columns=["metric", "value"]
        ).to_excel(
            writer,
            sheet_name="Document Coverage",
            index=False
        )

        pd.json_normalize(
            robustness
        ).T.to_excel(
            writer,
            sheet_name="System Summary"
        )

        latency.to_excel(
            writer,
            sheet_name="Latency",
            index=False
        )

        pd.json_normalize(
            errors
        ).T.to_excel(
            writer,
            sheet_name="Error Handling"
        )

        judge.to_excel(
            writer,
            sheet_name="Judge Reliability",
            index=False
        )

        excel_safe(unsupported).to_excel(
            writer,
            sheet_name="Unsupported Questions",
            index=False
        )

    excel_safe(failures).to_csv(

        ANALYSIS_DIR /
        "failure_cases.csv",

        index=False,

        encoding="utf-8-sig"
    )

    print("\nFinal workbook:", output_path)

    print("\nOverall results:")

    print(overall.round(4))

    print("\nCategory results:")

    print(category.round(4))

    print("\nFlagged diagnostic cases:", len(failures))

    print("\nUnique-query latency statistics:")

    print(latency.round(4).to_string(index=False))


# ==================================================
# 12. MAIN
# ==================================================

def main():

    ANALYSIS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        scores,
        dataset,
        coverage,
        robustness,
        expected_sources,
        errors,
        judge,
        unsupported
    ) = load_results()

    print("=" * 60)
    print("FINAL EVALUATION ANALYSIS")
    print("=" * 60)

    print("Dataset size:", len(dataset))

    print("Ragas evaluated records:", len(scores))

    print(
        "Valid metric scores:",
        int(scores[METRICS].count().sum())
    )

    plot_overall_metrics(scores)

    plot_category_heatmap(scores)

    plot_metric_distributions(scores)

    plot_document_coverage(
        coverage,
        robustness
    )

    latency = plot_latency(dataset)

    plot_judge_reliability(judge)

    merged, failures = analyze_failures(
        scores,
        dataset,
        expected_sources
    )

    export_analysis(
        scores,
        merged,
        failures,
        coverage,
        robustness,
        errors,
        judge,
        unsupported,
        latency
    )

    print("\nAnalysis completed.")

    print("Figures:", FIGURES_DIR)

    print("Analysis:", ANALYSIS_DIR)


if __name__ == "__main__":

    main()
