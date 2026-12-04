
import json
import math

import pandas as pd

from ragas import EvaluationDataset, evaluate
from ragas.metrics import FactualCorrectness
from ragas.run_config import RunConfig

from langchain_core.globals import set_llm_cache

from .config import (
    PROCESSED_DATA_DIR,
    METRICS_DIR,
    SYSTEM_RESULTS_DIR
)

from .ragas_evaluation import (
    configure_judge,
    load_records,
    evaluation_key,
    clean_score
)


OUTPUT_DIR = (
    SYSTEM_RESULTS_DIR / "judge_reliability"
)

SELECTED_IDS = [
    "Q001",
    "Q013",
    "Q021",
    "Q025",
    "Q030"
]

REPETITIONS = 3


def save_json(path, data):

    temporary = path.with_suffix(".tmp")

    with open(
        temporary,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    temporary.replace(path)


def evaluate_once(record, llm, embeddings):

    dataset = EvaluationDataset.from_list([

        {
            "user_input": record["user_input"],
            "response": record["response"],
            "reference": record["reference"],
            "retrieved_contexts": (
                record["retrieved_contexts"]
            )
        }
    ])

    metric = FactualCorrectness(
        mode="f1",
        atomicity="low",
        coverage="low"
    )

    run_config = RunConfig(
        timeout=180,
        max_workers=1,
        max_retries=2,
        seed=42
    )

    result = evaluate(

        dataset=dataset,

        metrics=[metric],

        llm=llm,

        embeddings=embeddings,

        run_config=run_config,

        raise_exceptions=False,

        show_progress=False
    )

    df = result.to_pandas()

    column = (
        f"{metric.name}(mode={metric.mode})"
    )

    if column not in df.columns:

        raise KeyError(
            f"Missing metric column: {column}"
        )

    return clean_score(
        df.iloc[0][column]
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    records = load_records(
        PROCESSED_DATA_DIR /
        "evaluation_dataset.jsonl"
    )

    selected = [

        row for row in records

        if row["question_id"] in SELECTED_IDS
        and row.get("success")
        and row.get("answerable")
    ]

    (
        llm,
        embeddings,
        model_id,
        embedding_id
    ) = configure_judge()

    # Disable the LangChain prompt cache
    # to request fresh judge evaluations.

    set_llm_cache(None)

    cache_path = (
        METRICS_DIR /
        f"ragas_{model_id}.jsonl"
    )

    original_results = {
        row["evaluation_key"]: row
        for row in load_records(cache_path)
    }

    output_path = (
        OUTPUT_DIR /
        f"judge_repetitions_{model_id}.json"
    )

    if output_path.exists():

        with open(
            output_path,
            encoding="utf-8"
        ) as file:

            results = json.load(file)

    else:

        results = []

    completed = {

        (
            row["evaluation_key"],
            row["repetition"]
        )

        for row in results

        if row["score"] is not None
    }

    print("=" * 60)
    print("JUDGE RELIABILITY EVALUATION")
    print("=" * 60)

    print("Judge model:", model_id)

    print("Selected questions:", len(selected))

    print("Repetitions:", REPETITIONS)

    current_keys = set()

    for record in selected:

        key = evaluation_key(
            record,
            model_id,
            embedding_id
        )

        current_keys.add(key)

        original_score = (

            original_results
            .get(key, {})
            .get("scores", {})
            .get("factual_correctness")
        )

        print(
            "\nQuestion:",
            record["question_id"]
        )

        print(
            "Original score:",
            original_score
        )

        for repetition in range(
            1, REPETITIONS + 1
        ):

            if (key, repetition) in completed:

                print(
                    "Repetition",
                    repetition,
                    "already completed"
                )

                continue

            score = evaluate_once(
                record,
                llm,
                embeddings
            )

            row = {

                "evaluation_key": key,

                "question_id": record[
                    "question_id"
                ],

                "category": record[
                    "category"
                ],

                "judge_model": model_id,

                "original_score": original_score,

                "repetition": repetition,

                "score": score
            }

            # Replace a previous missing result
            # rather than duplicating the row.

            results = [

                item for item in results

                if not (
                    item["evaluation_key"] == key
                    and item["repetition"]
                    == repetition
                )
            ]

            results.append(row)

            print(
                "Repetition",
                repetition,
                "| Score:",
                score
            )

            save_json(
                output_path,
                results
            )

    current_results = [

        row for row in results

        if row["evaluation_key"]
        in current_keys
    ]

    df = pd.DataFrame(current_results)

    df["score"] = pd.to_numeric(
        df["score"],
        errors="coerce"
    )

    df.to_csv(

        OUTPUT_DIR /
        "judge_repetitions.csv",

        index=False
    )

    summary = df.groupby(
        ["question_id", "category"]
    ).agg(

        original_score=(
            "original_score", "first"
        ),

        mean_score=("score", "mean"),

        std_score=("score", "std"),

        min_score=("score", "min"),

        max_score=("score", "max"),

        valid_repetitions=("score", "count")
    )

    summary["score_range"] = (
        summary["max_score"]
        - summary["min_score"]
    )

    summary["absolute_mean_difference"] = (

        summary["mean_score"]
        - summary["original_score"]

    ).abs()

    summary.to_csv(
        OUTPUT_DIR /
        "judge_reliability_summary.csv"
    )

    with pd.ExcelWriter(

        OUTPUT_DIR /
        "judge_reliability.xlsx",

        engine="openpyxl"

    ) as writer:

        df.to_excel(
            writer,
            sheet_name="Repetitions",
            index=False
        )

        summary.to_excel(
            writer,
            sheet_name="Summary"
        )

    print("\n" + "=" * 70)
    print("JUDGE RELIABILITY SUMMARY")
    print("=" * 70)

    print(
        summary.round(4).to_string()
    )

    print(
        "\nMean within-question standard deviation:",
        summary["std_score"].mean()
    )

    print(
        "Mean within-question score range:",
        summary["score_range"].mean()
    )

    print(
        "Valid repeated scores:",
        int(df["score"].count())
    )

    print(
        "Missing repeated scores:",
        int(df["score"].isna().sum())
    )

    print("\nResults:", OUTPUT_DIR)


if __name__ == "__main__":

    main()
