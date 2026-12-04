
import json
import random
import re
import unicodedata

import pandas as pd

from collections import defaultdict

from .config import (
    load_rag_config,
    RAW_RESPONSE_DIR,
    PROCESSED_DATA_DIR,
    SYSTEM_RESULTS_DIR
)

from .rag_client import RAGClient

from .document_coverage import (
    extract_contexts,
    extract_source,
    extract_title
)


SEED = 42

OUTPUT_DIR = (
    SYSTEM_RESULTS_DIR / "robustness"
)

DATASET_PATH = (
    PROCESSED_DATA_DIR /
    "evaluation_dataset.jsonl"
)

COVERAGE_PATH = (
    SYSTEM_RESULTS_DIR /
    "document_coverage" /
    "coverage_results_full.jsonl"
)


# ==================================================
# 1. GENERAL UTILITIES
# ==================================================

def load_jsonl(path):

    with open(path, encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(".tmp")

    with open(
        temporary, "w", encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )

    temporary.replace(path)


def normalize_source(source):

    source = str(source)

    source = source.replace("\\", "/")

    source = source.split("/")[-1]

    source = unicodedata.normalize(
        "NFKC", source
    )

    return source.strip().casefold()


def source_set(sources):

    return {
        normalize_source(source)
        for source in sources
        if source
    }


def jaccard(first, second):

    first = set(first)
    second = set(second)

    union = first | second

    if not union:
        return None

    return len(
        first & second
    ) / len(union)


def expected_source_metrics(
    expected,
    retrieved
):

    expected = source_set(expected)

    retrieved = source_set(
        retrieved[:5]
    )

    if not expected:

        return {
            "source_hit_at_5": None,
            "source_recall_at_5": None,
            "all_sources_retrieved": None
        }

    intersection = expected & retrieved

    return {

        "source_hit_at_5": int(
            bool(intersection)
        ),

        "source_recall_at_5": (
            len(intersection)
            / len(expected)
        ),

        "all_sources_retrieved": int(
            expected.issubset(retrieved)
        )
    }


def retrieve(client, question):

    record = client.retrieve(
        question,
        use_cache=False
    )

    result = {

        "query": question,

        "request_id": record.get(
            "request_id"
        ),

        "success": record.get(
            "success", False
        ),

        "status_code": record.get(
            "status_code"
        ),

        "latency_seconds": record.get(
            "latency_seconds"
        ),

        "error": record.get("error"),

        "retrieved_sources": []
    }

    if result["success"]:

        try:

            contexts = extract_contexts(
                record["response"]
            )

            result["retrieved_sources"] = [
                extract_source(context)
                for context in contexts
            ]

            if contexts and not any(
                result["retrieved_sources"]
            ):

                raise ValueError(
                    "Missing source metadata"
                )

        except ValueError as exc:

            result["success"] = False

            result["error"] = str(exc)

    return result


# ==================================================
# 2. PRIMARY DATASET SOURCE RETRIEVAL
# ==================================================

def evaluate_expected_sources(records):

    results = []

    for record in records:

        if not record.get("answerable"):
            continue

        if not record.get("success"):
            continue

        expected = record.get(
            "expected_sources", []
        )

        retrieved = record.get(
            "retrieved_sources", []
        )

        metrics = expected_source_metrics(
            expected,
            retrieved
        )

        results.append({

            "question_id": record[
                "question_id"
            ],

            "category": record[
                "category"
            ],

            "expected_sources": expected,

            "retrieved_sources": retrieved,

            **metrics
        })

    save_json(
        OUTPUT_DIR /
        "expected_source_results.json",
        results
    )

    df = pd.DataFrame(results)

    columns = [
        "source_hit_at_5",
        "source_recall_at_5",
        "all_sources_retrieved"
    ]

    print("\nEXPECTED SOURCE RETRIEVAL")

    print(
        df[columns].mean().round(4)
    )

    print("\nBy category:")

    print(
        df.groupby("category")[
            columns
        ].mean().round(4)
    )

    return df


# ==================================================
# 3. RETRIEVAL CONSISTENCY
# ==================================================

def evaluate_consistency(client, records):

    rng = random.Random(SEED)

    eligible = [
        record for record in records
        if record.get("answerable")
        and record.get("success")
    ]

    selected = rng.sample(
        eligible,
        min(5, len(eligible))
    )

    results = []

    for record in selected:

        question = record["user_input"]

        print(
            "\nConsistency:",
            record["question_id"]
        )

        repetitions = []

        for repetition in range(3):

            result = retrieve(
                client,
                question
            )

            result["repetition"] = (
                repetition + 1
            )

            repetitions.append(result)

        similarities = []

        for i in range(len(repetitions)):

            for j in range(
                i + 1, len(repetitions)
            ):

                first = repetitions[i]
                second = repetitions[j]

                if not (
                    first["success"]
                    and second["success"]
                ):

                    continue

                similarity = jaccard(

                    source_set(
                        first["retrieved_sources"]
                    ),

                    source_set(
                        second["retrieved_sources"]
                    )
                )

                if similarity is not None:

                    similarities.append(
                        similarity
                    )

        mean_similarity = (
            sum(similarities)
            / len(similarities)
            if similarities else None
        )

        successful = sum(
            result["success"]
            for result in repetitions
        )

        results.append({

            "question_id": record[
                "question_id"
            ],

            "category": record[
                "category"
            ],

            "question": question,

            "successful_repetitions": (
                successful
            ),

            "valid_pair_count": len(
                similarities
            ),

            "mean_source_jaccard": (
                mean_similarity
            ),

            "repetitions": repetitions
        })

        print(
            "Mean source Jaccard:",
            mean_similarity
        )

        save_json(
            OUTPUT_DIR /
            "consistency_results.json",
            results
        )

    return pd.DataFrame(results)


# ==================================================
# 4. PARAPHRASE ROBUSTNESS
# ==================================================

def create_query_variant(question):

    question = question.strip()

    replacements = [

        (r"^What is\b", "Explain what"),

        (r"^What are\b", "Describe"),

        (r"^How does\b", "Explain how"),

        (r"^Explain how\b", "Describe how"),

        (r"^Describe\b", "Explain")
    ]

    for pattern, replacement in replacements:

        if re.search(
            pattern,
            question,
            flags=re.IGNORECASE
        ):

            # Use an instruction prefix rather
            # than potentially changing meaning.
            return (
                "Using the scientific literature, "
                "please answer the following "
                "question: "
                + question
            )

    return (
        "Based on the available research papers, "
        "please answer: "
        + question
    )


def evaluate_paraphrases(client, records):

    rng = random.Random(SEED)

    eligible = [
        record for record in records
        if record.get("answerable")
        and record.get("success")
    ]

    selected = rng.sample(
        eligible,
        min(10, len(eligible))
    )

    results = []

    for record in selected:

        original = record["user_input"]

        variant = create_query_variant(
            original
        )

        original_sources = record.get(
            "retrieved_sources", []
        )

        expected_sources = record.get(
            "expected_sources", []
        )

        response = retrieve(
            client,
            variant
        )

        original_metrics = (
            expected_source_metrics(
                expected_sources,
                original_sources
            )
        )

        variant_metrics = (

            expected_source_metrics(
                expected_sources,
                response["retrieved_sources"]
            )

            if response["success"]

            else {
                "source_hit_at_5": None,
                "source_recall_at_5": None
            }
        )

        similarity = (

            jaccard(
                source_set(original_sources),
                source_set(
                    response["retrieved_sources"]
                )
            )

            if response["success"]
            else None
        )

        original_recall = original_metrics[
            "source_recall_at_5"
        ]

        variant_recall = variant_metrics[
            "source_recall_at_5"
        ]

        recall_change = (

            variant_recall - original_recall

            if original_recall is not None
            and variant_recall is not None

            else None
        )

        results.append({

            "question_id": record[
                "question_id"
            ],

            "category": record[
                "category"
            ],

            "original_query": original,

            "query_variant": variant,

            "success": response["success"],

            "original_source_recall": (
                original_recall
            ),

            "variant_source_recall": (
                variant_recall
            ),

            "source_recall_change": (
                recall_change
            ),

            "source_jaccard": similarity,

            "original_sources": (
                original_sources
            ),

            "variant_response": response
        })

        print(
            "Query variant:",
            record["question_id"],
            "| Jaccard:",
            similarity,
            "| Recall change:",
            recall_change
        )

        save_json(
            OUTPUT_DIR /
            "query_variant_results.json",
            results
        )

    return pd.DataFrame(results)


# ==================================================
# 5. FOLLOW-UP ON MISSED DOCUMENTS
# ==================================================

def evaluate_missed_documents(client):

    coverage = load_jsonl(
        COVERAGE_PATH
    )

    missed = [

        row for row in coverage

        if row.get("success")

        and row.get(
            "exact_hit_at_5"
        ) is False
    ]

    results = []

    for document in missed:

        filename = document["filename"]

        title = extract_title(filename)

        # Remove the original contribution
        # question and search by title alone.
        query = title

        response = retrieve(
            client,
            query
        )

        metrics = (

            expected_source_metrics(
                [filename],
                response["retrieved_sources"]
            )

            if response["success"]

            else {
                "source_hit_at_5": None,
                "source_recall_at_5": None
            }
        )

        recovered = metrics[
            "source_hit_at_5"
        ]

        results.append({

            "filename": filename,

            "original_query": document[
                "query"
            ],

            "followup_query": query,

            "success": response["success"],

            "recovered_at_5": recovered,

            "retrieved_sources": response[
                "retrieved_sources"
            ],

            "request_id": response[
                "request_id"
            ],

            "latency_seconds": response[
                "latency_seconds"
            ]
        })

        print(
            "Missed document:",
            filename,
            "| Recovered:",
            recovered
        )

        save_json(
            OUTPUT_DIR /
            "missed_document_followup.json",
            results
        )

    return pd.DataFrame(results)


# ==================================================
# 6. UNSUPPORTED QUESTION ANALYSIS
# ==================================================

def inspect_unsupported(records):

    results = []

    for record in records:

        if record.get("answerable"):
            continue

        results.append({

            "question_id": record[
                "question_id"
            ],

            "question": record[
                "user_input"
            ],

            "expected_behavior": record[
                "reference"
            ],

            "response": record.get(
                "response"
            ),

            "retrieved_sources": record.get(
                "retrieved_sources", []
            ),

            "success": record.get(
                "success", False
            )
        })

    save_json(
        OUTPUT_DIR /
        "unsupported_questions.json",
        results
    )

    for row in results:

        print("\n" + "=" * 70)

        print(row["question_id"])

        print(
            "Question:",
            row["question"]
        )

        print(
            "Expected behavior:",
            row["expected_behavior"]
        )

        print(
            "Response:",
            row["response"]
        )

        print(
            "Sources:",
            row["retrieved_sources"]
        )

    return pd.DataFrame(results)


# ==================================================
# 7. LATENCY ANALYSIS
# ==================================================

def summarize_latency(records):

    df = pd.DataFrame(records)

    successful = df[
        df["success"] == True
    ].copy()

    latency = pd.to_numeric(

        successful["latency_seconds"],

        errors="coerce"

    ).dropna()

    summary = {

        "total_questions": len(df),

        "successful_questions": len(
            successful
        ),

        "valid_latency_measurements": len(
            latency
        ),

        "success_rate": float(
            df["success"].mean()
        ),

        "mean_seconds": float(
            latency.mean()
        ),

        "median_seconds": float(
            latency.median()
        ),

        "std_seconds": float(
            latency.std()
        ),

        "p25_seconds": float(
            latency.quantile(0.25)
        ),

        "p75_seconds": float(
            latency.quantile(0.75)
        ),

        "p95_seconds": float(
            latency.quantile(0.95)
        ),

        "min_seconds": float(
            latency.min()
        ),

        "max_seconds": float(
            latency.max()
        )
    }

    save_json(
        OUTPUT_DIR /
        "chat_latency_summary.json",
        summary
    )

    return summary


# ==================================================
# 8. EXPORT EXCEL
# ==================================================

def excel_safe(df):

    result = df.copy()

    for column in result.columns:

        result[column] = (
            result[column].apply(

                lambda value:

                json.dumps(
                    value,
                    ensure_ascii=False
                )

                if isinstance(
                    value, (list, dict)
                )

                else value
            )
        )

    return result


def safe_mean(df, column):

    if df.empty or column not in df:

        return None

    values = pd.to_numeric(
        df[column],
        errors="coerce"
    ).dropna()

    if values.empty:

        return None

    return float(values.mean())


# ==================================================
# 9. MAIN PIPELINE
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    records = load_jsonl(
        DATASET_PATH
    )

    print("=" * 70)
    print("SYSTEM ROBUSTNESS EVALUATION")
    print("=" * 70)

    config = load_rag_config()

    client = RAGClient(
        config,
        cache_dir=RAW_RESPONSE_DIR,
        previous_requests=10
    )

    print(
        "Initial budget:",
        client.budget_summary()
    )

    try:

        source_df = (
            evaluate_expected_sources(
                records
            )
        )

        consistency_df = (
            evaluate_consistency(
                client, records
            )
        )

        variant_df = (
            evaluate_paraphrases(
                client, records
            )
        )

        missed_df = (
            evaluate_missed_documents(
                client
            )
        )

        unsupported_df = (
            inspect_unsupported(
                records
            )
        )

        latency = summarize_latency(
            records
        )

        budget = client.budget_summary()

    finally:

        client.close()

    summary = {

        "expected_source_hit_at_5": (
            safe_mean(
                source_df,
                "source_hit_at_5"
            )
        ),

        "expected_source_recall_at_5": (
            safe_mean(
                source_df,
                "source_recall_at_5"
            )
        ),

        "all_expected_sources_retrieved": (
            safe_mean(
                source_df,
                "all_sources_retrieved"
            )
        ),

        "consistency_questions": len(
            consistency_df
        ),

        "mean_consistency_jaccard": (
            safe_mean(
                consistency_df,
                "mean_source_jaccard"
            )
        ),

        "query_variant_questions": len(
            variant_df
        ),

        "mean_query_variant_jaccard": (
            safe_mean(
                variant_df,
                "source_jaccard"
            )
        ),

        "mean_source_recall_change": (
            safe_mean(
                variant_df,
                "source_recall_change"
            )
        ),

        "missed_documents_retested": len(
            missed_df
        ),

        "missed_documents_recovered": (

            int(
                missed_df[
                    "recovered_at_5"
                ].fillna(0).sum()
            )

            if not missed_df.empty

            else 0
        ),

        "unsupported_questions": len(
            unsupported_df
        ),

        "chat_latency": latency,

        "final_request_budget": budget
    }

    save_json(

        OUTPUT_DIR /
        "system_summary.json",

        summary
    )

    with pd.ExcelWriter(

        OUTPUT_DIR /
        "system_evaluation.xlsx",

        engine="openpyxl"

    ) as writer:

        excel_safe(source_df).to_excel(

            writer,

            sheet_name="Expected Sources",

            index=False
        )

        excel_safe(consistency_df).to_excel(

            writer,

            sheet_name="Consistency",

            index=False
        )

        excel_safe(variant_df).to_excel(

            writer,

            sheet_name="Query Variants",

            index=False
        )

        excel_safe(missed_df).to_excel(

            writer,

            sheet_name="Missed Documents",

            index=False
        )

        excel_safe(unsupported_df).to_excel(

            writer,

            sheet_name="Unsupported Questions",

            index=False
        )

        pd.DataFrame(

            list(latency.items()),

            columns=["metric", "value"]

        ).to_excel(

            writer,

            sheet_name="Latency",

            index=False
        )

    print("\n" + "=" * 70)
    print("SYSTEM EVALUATION SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nResults:", OUTPUT_DIR)


if __name__ == "__main__":

    main()
