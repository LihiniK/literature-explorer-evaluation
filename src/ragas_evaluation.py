
import os
import json
import math
import argparse
import hashlib

import pandas as pd

from pathlib import Path
from dotenv import load_dotenv

# Disable optional Ragas telemetry
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

from langchain_openai import (
    ChatOpenAI,
    OpenAIEmbeddings
)

from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache

from ragas import EvaluationDataset, evaluate

from ragas.llms import LangchainLLMWrapper

from ragas.embeddings import (
    LangchainEmbeddingsWrapper
)

from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    FactualCorrectness,
    LLMContextPrecisionWithReference,
    LLMContextRecall
)

from ragas.run_config import RunConfig

from .config import (
    ENV_PATH,
    PROCESSED_DATA_DIR,
    METRICS_DIR
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

INPUT_PATH = (
    PROCESSED_DATA_DIR /
    "evaluation_dataset.jsonl"
)

RAGAS_VERSION = "0.2.15"

METRIC_CONFIGURATION = "five_metrics_v1"

DEFAULT_BATCH_SIZE = 4

MAX_WORKERS = 4

SEED = 42


# ==================================================
# 2. JSONL UTILITIES
# ==================================================

def load_records(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def save_records(records, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False
                ) + "\n"
            )

    temporary_path.replace(path)


# ==================================================
# 3. CONFIGURE LEHMUS AI
# ==================================================

def configure_judge(model_override=None):

    load_dotenv(
        ENV_PATH,
        override=True
    )

    base_url = os.environ[
        "JUDGE_BASE_URL"
    ].strip().rstrip("/")

    api_key = os.environ[
        "JUDGE_API_KEY"
    ].strip()

    model_id = (
        model_override
        or os.environ["JUDGE_LLM_MODEL"]
    ).strip()

    embedding_id = os.environ[
        "JUDGE_EMBEDDING_MODEL"
    ].strip()

    timeout = int(
        os.getenv(
            "JUDGE_TIMEOUT_SECONDS",
            "120"
        )
    )

    if not base_url.endswith("/v1"):

        base_url += "/v1"

    if not api_key:

        raise ValueError(
            "Missing Lehmus API key."
        )

    # Cache identical LLM requests within
    # the current Python process.
    set_llm_cache(InMemoryCache())

    # LLM judge
    llm = ChatOpenAI(
        model=model_id,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        timeout=timeout,
        max_retries=1
    )

    # Embedding model
    embeddings = OpenAIEmbeddings(
        model=embedding_id,
        api_key=api_key,
        base_url=base_url,
        check_embedding_ctx_length=False,
        chunk_size=4,
        request_timeout=timeout,
        max_retries=1
    )

    # Convert LangChain models into
    # Ragas-compatible model wrappers.

    evaluator_llm = LangchainLLMWrapper(
        llm
    )

    evaluator_embeddings = (
        LangchainEmbeddingsWrapper(
            embeddings
        )
    )

    return (
        evaluator_llm,
        evaluator_embeddings,
        model_id,
        embedding_id
    )


# ==================================================
# 4. DEFINE RAGAS METRICS
# ==================================================

def create_metrics():

    return [

        # Are retrieved chunks relevant
        # and ranked appropriately?
        LLMContextPrecisionWithReference(),

        # Does retrieved context contain
        # the required reference information?
        LLMContextRecall(),

        # Is the generated response supported
        # by retrieved evidence?
        Faithfulness(),

        # Does the response address
        # the user's question?
        ResponseRelevancy(
            strictness=3
        ),

        # Does the response agree
        # with the reference answer?
        FactualCorrectness(
            mode="f1"
        )
    ]


# ==================================================
# 5. SELECT ELIGIBLE EVALUATION RECORDS
# ==================================================

def prepare_samples(records):

    eligible = []
    excluded = []

    for record in records:

        reason = None

        if not record.get("success"):

            reason = "API request unsuccessful"

        elif not record.get("answerable"):

            reason = "Unsupported question"

        elif not record.get("reference"):

            reason = "Missing reference answer"

        elif not isinstance(
            record.get("response"), str
        ):

            reason = "Invalid response"

        elif not record["response"].strip():

            reason = "Empty response"

        elif not isinstance(
            record.get("retrieved_contexts"),
            list
        ):

            reason = "Invalid retrieved contexts"

        elif not all(
            isinstance(context, str)
            for context in record["retrieved_contexts"]
        ):

            reason = "Invalid context text"

        if reason is not None:

            excluded.append({
                "question_id": record.get(
                    "question_id"
                ),
                "category": record.get(
                    "category"
                ),
                "reason": reason
            })

        else:

            eligible.append(record)

    return eligible, excluded


# ==================================================
# 6. CONVERT TO RAGAS DATA FORMAT
# ==================================================

def create_ragas_dataset(records):

    samples = []

    for record in records:

        samples.append({

            "user_input": record[
                "user_input"
            ],

            "response": record[
                "response"
            ],

            "reference": record[
                "reference"
            ],

            "retrieved_contexts": record[
                "retrieved_contexts"
            ]
        })

    return EvaluationDataset.from_list(
        samples
    )


# ==================================================
# 7. PERSISTENT EVALUATION CACHE
# ==================================================

def evaluation_key(
    record,
    model_id,
    embedding_id
):

    # Include only information relevant
    # to the metric calculation.

    content = {

        "question_id": record[
            "question_id"
        ],

        "user_input": record[
            "user_input"
        ],

        "response": record[
            "response"
        ],

        "reference": record[
            "reference"
        ],

        "retrieved_contexts": record[
            "retrieved_contexts"
        ],

        "model_id": model_id,

        "embedding_id": embedding_id,

        "ragas_version": RAGAS_VERSION,

        "metric_configuration": (
            METRIC_CONFIGURATION
        )
    }

    serialized = json.dumps(
        content,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def clean_score(value):

    try:

        value = float(value)

        if not math.isfinite(value):

            return None

        return value

    except (ValueError, TypeError):

        return None


def is_completed(record, metric_names):

    if not record:

        return False

    scores = record.get(
        "scores", {}
    )

    return all(
        scores.get(name) is not None
        for name in metric_names
    )


# ==================================================
# 8. EXPORT EVALUATION RESULTS
# ==================================================

def export_results(
    completed,
    eligible,
    model_id,
    embedding_id,
    csv_path
):

    rows = []

    for record in eligible:

        key = evaluation_key(
            record,
            model_id,
            embedding_id
        )

        result = completed.get(key)

        if result is None:

            continue

        rows.append({

            "question_id": record[
                "question_id"
            ],

            "category": record[
                "category"
            ],

            "difficulty": record.get(
                "difficulty"
            ),

            "judge_model": model_id,

            "embedding_model": embedding_id,

            "latency_seconds": record.get(
                "latency_seconds"
            ),

            "num_contexts": record.get(
                "num_contexts"
            ),

            **result["scores"]
        })

    df = pd.DataFrame(rows)

    if df.empty:

        return df

    df = df.sort_values(
        "question_id"
    )

    df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    return df


# ==================================================
# 9. GENERATE STATISTICAL SUMMARIES
# ==================================================

def summarize_results(df):

    if df.empty:

        print("No evaluation results.")
        return

    metric_names = [
        metric.name
        for metric in create_metrics()
    ]

    for name in metric_names:

        df[name] = pd.to_numeric(
            df[name],
            errors="coerce"
        )

    summary = pd.DataFrame({

        "mean": df[
            metric_names
        ].mean(),

        "median": df[
            metric_names
        ].median(),

        "std": df[
            metric_names
        ].std(),

        "min": df[
            metric_names
        ].min(),

        "max": df[
            metric_names
        ].max(),

        "valid_scores": df[
            metric_names
        ].count(),

        "missing_scores": df[
            metric_names
        ].isna().sum()
    })

    category_means = (
        df.groupby("category")[
            metric_names
        ].mean()
    )

    category_counts = (
        df.groupby("category")[
            metric_names
        ].count()
    )

    category_sizes = (
        df.groupby("category").size()
    )

    print("\n" + "=" * 70)
    print("OVERALL RAGAS RESULTS")
    print("=" * 70)

    print(
        summary.round(4).to_string()
    )

    print("\n" + "=" * 70)
    print("MEAN SCORES BY QUESTION CATEGORY")
    print("=" * 70)

    print(
        category_means.round(4).to_string()
    )

    print("\nValid scores by category:")

    print(
        category_counts.to_string()
    )

    print("\nQuestions by category:")

    print(
        category_sizes.to_string()
    )

    return (
        summary,
        category_means,
        category_counts
    )


# ==================================================
# 10. MAIN EVALUATION PIPELINE
# ==================================================

def run_evaluation(
    input_path=INPUT_PATH,
    limit=None,
    model_override=None,
    batch_size=DEFAULT_BATCH_SIZE
):

    if batch_size < 1:

        raise ValueError(
            "Batch size must be positive."
        )

    if limit is not None and limit < 1:

        raise ValueError(
            "Limit must be positive."
        )

    records = load_records(
        input_path
    )

    eligible, excluded = prepare_samples(
        records
    )

    total_eligible = len(eligible)

    if limit is not None:

        eligible = eligible[:limit]

    if not eligible:

        raise ValueError(
            "No eligible evaluation samples."
        )

    (
        llm,
        embeddings,
        model_id,
        embedding_id
    ) = configure_judge(
        model_override
    )

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Pilot and full evaluation use
    # the same persistent cache.

    cache_path = (
        METRICS_DIR /
        f"ragas_{model_id}.jsonl"
    )

    # Keep exported pilot and full
    # results in separate files.

    suffix = (
        f"pilot_{limit}"
        if limit is not None
        else "full"
    )

    csv_path = (
        METRICS_DIR /
        f"ragas_{model_id}_{suffix}.csv"
    )

    excel_path = (
        METRICS_DIR /
        f"ragas_{model_id}_{suffix}.xlsx"
    )

    excluded_path = (
        METRICS_DIR /
        f"excluded_samples_{suffix}.json"
    )

    with open(
        excluded_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            excluded,
            file,
            indent=2,
            ensure_ascii=False
        )

    metric_names = [
        metric.name
        for metric in create_metrics()
    ]

    existing = (
        load_records(cache_path)
        if cache_path.exists()
        else []
    )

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

        if is_completed(
            cached,
            metric_names
        ):

            continue

        pending.append(
            (key, record)
        )

    print("=" * 70)
    print("RAGAS EVALUATION")
    print("=" * 70)

    print("Ragas version:", RAGAS_VERSION)

    print("Judge model:", model_id)

    print("Embedding model:", embedding_id)

    print("Input records:", len(records))

    print(
        "Total eligible records:",
        total_eligible
    )

    print(
        "Excluded records:",
        len(excluded)
    )

    print(
        "Selected records:",
        len(eligible)
    )

    print(
        "Cached completed records:",
        len(eligible) - len(pending)
    )

    print(
        "Pending records:",
        len(pending)
    )

    print(
        "Number of metrics:",
        len(metric_names)
    )

    print(
        "Maximum concurrent metric jobs:",
        MAX_WORKERS
    )

    print("Batch size:", batch_size)

    run_config = RunConfig(
        timeout=180,
        max_workers=MAX_WORKERS,
        max_retries=2,
        max_wait=20,
        seed=SEED
    )

    # Evaluate in small batches
    # and save progress after each batch.

    for start in range(
        0,
        len(pending),
        batch_size
    ):

        batch = pending[
            start:start + batch_size
        ]

        batch_records = [
            record
            for _, record in batch
        ]

        dataset = create_ragas_dataset(
            batch_records
        )

        metrics = create_metrics()

        print("\n" + "-" * 70)

        print(
            f"Batch "
            f"{start // batch_size + 1}"
        )

        print(
            "Questions:",
            [
                record["question_id"]
                for record in batch_records
            ]
        )

        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=llm,
            embeddings=embeddings,
            run_config=run_config,
            raise_exceptions=False,
            show_progress=True
        )

        result_df = result.to_pandas()

        for index, (key, record) in enumerate(
            batch
        ):

            scores = {}

            for metric in metrics:

                column_name = metric.name

                if isinstance(metric, FactualCorrectness):

                    column_name = (
                        f"{metric.name}(mode={metric.mode})"
                    )

                scores[metric.name] = clean_score(
                    result_df.iloc[index].get(
                        column_name
                    )
                )

            # Preserve previously valid
            # metric scores during retries.

            previous_scores = (
                completed.get(key, {})
                .get("scores", {})
            )

            for name in scores:

                previous_value = (
                    previous_scores.get(name)
                )

                if previous_value is not None:

                    scores[name] = (
                        previous_value
                    )

            completed[key] = {

                "evaluation_key": key,

                "question_id": record[
                    "question_id"
                ],

                "category": record[
                    "category"
                ],

                "difficulty": record.get(
                    "difficulty"
                ),

                "judge_model": model_id,

                "embedding_model": (
                    embedding_id
                ),

                "scores": scores
            }

            print(
                record["question_id"],
                scores
            )

        # Persistent checkpoint

        save_records(
            list(completed.values()),
            cache_path
        )

        # Also update CSV after every batch

        export_results(
            completed,
            eligible,
            model_id,
            embedding_id,
            csv_path
        )

        print("\nBatch checkpoint saved.")

    # Final export

    df = export_results(
        completed,
        eligible,
        model_id,
        embedding_id,
        csv_path
    )

    if df.empty:

        print("No results were produced.")

        return df

    (
        summary,
        category_means,
        category_counts
    ) = summarize_results(df)

    # Export an Excel workbook containing
    # individual scores and aggregate results.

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

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)

    print(
        "Evaluated records:",
        len(df)
    )

    print(
        "Complete metric records:",
        df[metric_names]
        .notna()
        .all(axis=1)
        .sum()
    )

    print(
        "Valid metric scores:",
        int(
            df[metric_names]
            .notna()
            .sum()
            .sum()
        )
    )

    print(
        "Missing metric scores:",
        int(
            df[metric_names]
            .isna()
            .sum()
            .sum()
        )
    )

    print("\nSaved files:")

    print("JSONL cache:", cache_path)

    print("CSV results:", csv_path)

    print("Excel results:", excel_path)

    print("Excluded samples:", excluded_path)

    return df


# ==================================================
# 11. COMMAND-LINE INTERFACE
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate LiteratureExplorer "
            "using Ragas and Lehmus AI."
        )
    )

    parser.add_argument(
        "--input",
        default=str(INPUT_PATH),
        help="Collected evaluation dataset"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate a subset of records"
    )

    parser.add_argument(
        "--model",
        default=None,
        help="Optional alternative judge model"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE
    )

    args = parser.parse_args()

    run_evaluation(
        input_path=Path(args.input),
        limit=args.limit,
        model_override=args.model,
        batch_size=args.batch_size
    )


if __name__ == "__main__":

    main()
