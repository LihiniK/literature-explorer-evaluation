
import pandas as pd

from ragas import EvaluationDataset, evaluate
from ragas.metrics import FactualCorrectness
from ragas.run_config import RunConfig

from .config import (
    PROCESSED_DATA_DIR,
    METRICS_DIR
)

from .ragas_evaluation import (
    configure_judge,
    load_records,
    save_records,
    prepare_samples,
    evaluation_key,
    clean_score,
    export_results,
    summarize_results,
    create_metrics
)


BATCH_SIZE = 4
MAX_WORKERS = 4

METRIC_NAME = "factual_correctness"


def main():

    # ==============================================
    # 1. LOAD ORIGINAL EVALUATION DATASET
    # ==============================================

    input_path = (
        PROCESSED_DATA_DIR /
        "evaluation_dataset.jsonl"
    )

    records = load_records(input_path)

    eligible, excluded = prepare_samples(
        records
    )

    (
        llm,
        embeddings,
        model_id,
        embedding_id
    ) = configure_judge()


    # ==============================================
    # 2. LOAD EXISTING EVALUATION RESULTS
    # ==============================================

    cache_path = (
        METRICS_DIR /
        f"ragas_{model_id}.jsonl"
    )

    csv_path = (
        METRICS_DIR /
        f"ragas_{model_id}_full.csv"
    )

    excel_path = (
        METRICS_DIR /
        f"ragas_{model_id}_full.xlsx"
    )

    existing = load_records(cache_path)

    completed = {
        row["evaluation_key"]: row
        for row in existing
    }

    pending = []

    for record in eligible:

        key = evaluation_key(
            record,
            model_id,
            embedding_id
        )

        cached = completed.get(key)

        if cached is None:

            raise ValueError(
                f"Existing results not found for "
                f"{record['question_id']}"
            )

        if cached["scores"].get(
            METRIC_NAME
        ) is None:

            pending.append(
                (key, record)
            )


    # ==============================================
    # 3. BACK UP EXISTING EVALUATION RESULTS
    # ==============================================

    backup_path = (
        METRICS_DIR /
        f"ragas_{model_id}_before_recovery.jsonl"
    )

    if not backup_path.exists():

        save_records(
            existing,
            backup_path
        )


    # ==============================================
    # 4. DISPLAY RECOVERY CONFIGURATION
    # ==============================================

    print("=" * 70)
    print("FACTUAL CORRECTNESS RECOVERY")
    print("=" * 70)

    print("Judge model:", model_id)

    print(
        "Total eligible records:",
        len(eligible)
    )

    print(
        "Missing factual correctness scores:",
        len(pending)
    )

    print(
        "Existing factual correctness scores:",
        len(eligible) - len(pending)
    )

    print(
        "Other four metrics will be preserved."
    )

    print("Backup:", backup_path)


    # ==============================================
    # 5. CONFIGURE RAGAS
    # ==============================================

    run_config = RunConfig(
        timeout=180,
        max_workers=MAX_WORKERS,
        max_retries=2,
        max_wait=20,
        seed=42
    )


    # ==============================================
    # 6. RECOVER MISSING SCORES
    # ==============================================

    for start in range(
        0,
        len(pending),
        BATCH_SIZE
    ):

        batch = pending[
            start:start + BATCH_SIZE
        ]

        samples = [

            {
                "user_input": row[
                    "user_input"
                ],

                "response": row[
                    "response"
                ],

                "reference": row[
                    "reference"
                ],

                "retrieved_contexts": row[
                    "retrieved_contexts"
                ]
            }

            for _, row in batch
        ]

        dataset = EvaluationDataset.from_list(
            samples
        )

        metric = FactualCorrectness(
            mode="f1",
            atomicity="low",
            coverage="low"
        )

        print("\n" + "-" * 70)

        print(
            "Batch:",
            start // BATCH_SIZE + 1
        )

        print(
            "Questions:",
            [
                row["question_id"]
                for _, row in batch
            ]
        )

        result = evaluate(
            dataset=dataset,
            metrics=[metric],
            llm=llm,
            embeddings=embeddings,
            run_config=run_config,
            raise_exceptions=False,
            show_progress=True
        )

        result_df = result.to_pandas()

        # Ragas 0.2.15 returns the metric
        # name together with its scoring mode.

        expected_column = (
            f"{metric.name}(mode={metric.mode})"
        )

        if expected_column in result_df.columns:

            score_column = expected_column

        elif metric.name in result_df.columns:

            score_column = metric.name

        else:

            raise KeyError(
                "Factual correctness result column "
                f"not found. Available columns: "
                f"{result_df.columns.tolist()}"
            )

        for index, (key, record) in enumerate(
            batch
        ):

            score = clean_score(
                result_df.iloc[index][score_column]
            )

            completed[key]["scores"][
                METRIC_NAME
            ] = score

            print(
                record["question_id"],
                "| Factual correctness:",
                score
            )

        # Preserve all results after each batch.

        save_records(
            list(completed.values()),
            cache_path
        )

        print("Checkpoint saved.")


    # ==============================================
    # 7. REGENERATE FINAL CSV RESULTS
    # ==============================================

    df = export_results(
        completed,
        eligible,
        model_id,
        embedding_id,
        csv_path
    )

    if df.empty:

        raise ValueError(
            "No evaluation results available."
        )


    # ==============================================
    # 8. GENERATE STATISTICAL SUMMARIES
    # ==============================================

    (
        summary,
        category_means,
        category_counts
    ) = summarize_results(df)


    # ==============================================
    # 9. UPDATE EXCEL WORKBOOK
    # ==============================================

    with pd.ExcelWriter(
        excel_path,
        engine="openpyxl"
    ) as writer:

        df.to_excel(
            writer,
            sheet_name="Individual Scores",
            index=False
        )

        summary.to_excel(
            writer,
            sheet_name="Overall Summary"
        )

        category_means.to_excel(
            writer,
            sheet_name="Category Means"
        )

        category_counts.to_excel(
            writer,
            sheet_name="Valid Score Counts"
        )


    # ==============================================
    # 10. DISPLAY FINAL RECOVERY SUMMARY
    # ==============================================

    metric_names = [
        metric.name
        for metric in create_metrics()
    ]

    print("\n" + "=" * 70)
    print("RECOVERY SUMMARY")
    print("=" * 70)

    print(
        "Valid factual correctness scores:",
        df[METRIC_NAME].notna().sum()
    )

    print(
        "Missing factual correctness scores:",
        df[METRIC_NAME].isna().sum()
    )

    print(
        "Mean factual correctness:",
        df[METRIC_NAME].mean()
    )

    print(
        "Complete metric records:",
        df[metric_names]
        .notna()
        .all(axis=1)
        .sum()
    )

    print(
        "Total valid metric scores:",
        df[metric_names]
        .notna()
        .sum()
        .sum()
    )

    print(
        "Total missing metric scores:",
        df[metric_names]
        .isna()
        .sum()
        .sum()
    )

    print("\nUpdated files:")

    print("JSONL:", cache_path)
    print("CSV:", csv_path)
    print("Excel:", excel_path)

    return df


if __name__ == "__main__":

    main()
