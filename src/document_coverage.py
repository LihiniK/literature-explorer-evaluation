
import argparse
import json
import re
import unicodedata

import pandas as pd

from collections import Counter
from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed
)

from .config import (
    load_rag_config,
    RAW_RESPONSE_DIR,
    PROCESSED_DATA_DIR,
    SYSTEM_RESULTS_DIR
)

from .rag_client import RAGClient


INVENTORY_PATH = (
    PROCESSED_DATA_DIR /
    "document_inventory.json"
)

OUTPUT_DIR = (
    SYSTEM_RESULTS_DIR /
    "document_coverage"
)


# ==================================================
# 1. LOAD DOCUMENT INVENTORY
# ==================================================

def load_inventory():

    with open(
        INVENTORY_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        records = json.load(file)

    return sorted(
        records,
        key=lambda row: row["filename"]
    )


# ==================================================
# 2. NORMALIZE SOURCE FILENAMES
# ==================================================

def normalize_filename(value):

    value = str(value).strip()

    value = value.replace("\\", "/")

    value = value.split("/")[-1]

    value = unicodedata.normalize(
        "NFKC", value
    )

    return value.casefold()


def extract_title(filename):

    title = re.sub(
        r"\.pdf$",
        "",
        filename,
        flags=re.IGNORECASE
    )

    title = re.sub(
        r"^\d+\s*[-–]\s*",
        "",
        title
    )

    return title.strip()


def normalize_title(filename):

    title = extract_title(filename)

    title = unicodedata.normalize(
        "NFKC", title
    ).casefold()

    title = re.sub(
        r"[^\w\s]",
        " ",
        title
    )

    return " ".join(title.split())


# ==================================================
# 3. EXTRACT RETRIEVED CONTEXTS
# ==================================================

def extract_contexts(response):

    if isinstance(response, list):

        return response

    if not isinstance(response, dict):

        raise ValueError(
            "Unexpected response format."
        )

    for key in [
        "contexts",
        "context",
        "retrieved_contexts",
        "results",
        "data"
    ]:

        value = response.get(key)

        if isinstance(value, list):

            return value

        if isinstance(value, dict):

            try:

                return extract_contexts(value)

            except ValueError:

                continue

    raise ValueError(
        "No context list found in response. "
        f"Available fields: {list(response)}"
    )


def extract_source(context):

    if not isinstance(context, dict):

        return None

    for key in [
        "source",
        "filename",
        "file_name",
        "document"
    ]:

        value = context.get(key)

        if isinstance(value, str):

            return value

    metadata = context.get("metadata")

    if isinstance(metadata, dict):

        return extract_source(metadata)

    return None


# ==================================================
# 4. EVALUATE ONE DOCUMENT
# ==================================================

def evaluate_document(client, document):

    filename = document["filename"]

    title = extract_title(filename)

    question = (
        "What is the main contribution of "
        f"the paper '{title}'?"
    )

    record = client.retrieve(
        question,
        use_cache=True
    )

    result = {
        "filename": filename,
        "title": title,
        "query": question,
        "request_id": record.get("request_id"),
        "success": record.get("success", False),
        "cached": record.get("cached", False),
        "status_code": record.get("status_code"),
        "latency_seconds": record.get(
            "latency_seconds"
        ),
        "total_elapsed_seconds": record.get(
            "total_elapsed_seconds"
        ),
        "error": record.get("error"),
        "num_contexts": None,
        "retrieved_sources": [],
        "exact_hit_at_1": None,
        "exact_hit_at_3": None,
        "exact_hit_at_5": None,
        "exact_rank": None,
        "exact_reciprocal_rank": None,
        "title_hit_at_5": None,
        "title_rank": None
    }

    if not result["success"]:

        return result

    try:

        contexts = extract_contexts(
            record["response"]
        )

        sources = [
            extract_source(context)
            for context in contexts
        ]

        if contexts and not any(sources):

            raise ValueError(
                "Context source fields not found."
            )

    except ValueError as exc:

        result["success"] = False

        result["error"] = str(exc)

        return result

    target_filename = normalize_filename(
        filename
    )

    target_title = normalize_title(
        filename
    )

    exact_rank = None
    title_rank = None

    # Preserve the original retrieval rank.
    # Do not remove duplicate sources before
    # calculating hit rate and reciprocal rank.

    for rank, source in enumerate(
        sources[:5],
        start=1
    ):

        if source is None:

            continue

        source_filename = normalize_filename(
            source
        )

        source_title = normalize_title(
            source_filename
        )

        if (
            exact_rank is None
            and source_filename == target_filename
        ):

            exact_rank = rank

        if (
            title_rank is None
            and source_title == target_title
        ):

            title_rank = rank

    result.update({

        "num_contexts": len(contexts),

        "retrieved_sources": sources,

        "exact_rank": exact_rank,

        "exact_hit_at_1": (
            exact_rank == 1
        ),

        "exact_hit_at_3": (
            exact_rank is not None
            and exact_rank <= 3
        ),

        "exact_hit_at_5": (
            exact_rank is not None
            and exact_rank <= 5
        ),

        "exact_reciprocal_rank": (
            1.0 / exact_rank
            if exact_rank is not None
            else 0.0
        ),

        "title_rank": title_rank,

        "title_hit_at_5": (
            title_rank is not None
        )
    })

    return result


# ==================================================
# 5. SAVE RESULTS
# ==================================================

def save_results(results, output_path):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = output_path.with_suffix(
        ".tmp"
    )

    ordered = sorted(
        results,
        key=lambda row: row["filename"]
    )

    with open(
        temporary,
        "w",
        encoding="utf-8"
    ) as file:

        for row in ordered:

            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False
                ) + "\n"
            )

    temporary.replace(output_path)


# ==================================================
# 6. CALCULATE COVERAGE STATISTICS
# ==================================================

def summarize(results, inventory, suffix):

    df = pd.DataFrame(results)

    successful = df[
        df["success"] == True
    ].copy()

    failed = df[
        df["success"] == False
    ].copy()

    n_total = len(df)
    n_success = len(successful)

    summary = {
        "total_collection_files": len(inventory),
        "documents_tested": n_total,
        "successful_tests": n_success,
        "failed_tests": len(failed),
        "unique_queries": df["query"].nunique(),
        "cached_responses": int(
            df["cached"].sum()
        ),
        "success_rate": (
            n_success / n_total
            if n_total else None
        )
    }

    if n_success:

        summary.update({

            "exact_hit_at_1": float(
                successful[
                    "exact_hit_at_1"
                ].mean()
            ),

            "exact_hit_at_3": float(
                successful[
                    "exact_hit_at_3"
                ].mean()
            ),

            "exact_hit_at_5": float(
                successful[
                    "exact_hit_at_5"
                ].mean()
            ),

            "title_hit_at_5": float(
                successful[
                    "title_hit_at_5"
                ].mean()
            ),

            "mrr_at_5": float(
                successful[
                    "exact_reciprocal_rank"
                ].mean()
            )
        })

        hits = int(
            successful[
                "exact_hit_at_5"
            ].sum()
        )

        summary[
            "exact_documents_discovered"
        ] = hits

        summary[
            "end_to_end_hit_at_5"
        ] = hits / n_total

        latency = pd.to_numeric(
            successful["latency_seconds"],
            errors="coerce"
        ).dropna()

        if not latency.empty:

            summary.update({

                "mean_latency_seconds": float(
                    latency.mean()
                ),

                "median_latency_seconds": float(
                    latency.median()
                ),

                "p95_latency_seconds": float(
                    latency.quantile(0.95)
                ),

                "max_latency_seconds": float(
                    latency.max()
                )
            })

    # Identify all supplied filenames observed
    # anywhere across the retrieval responses.

    collection_names = {
        normalize_filename(row["filename"])
        for row in inventory
    }

    observed_names = {
        normalize_filename(source)
        for row in results
        if row["success"]
        for source in row["retrieved_sources"]
        if source
    }

    observed_collection = (
        observed_names & collection_names
    )

    summary[
        "unique_collection_files_observed"
    ] = len(observed_collection)

    summary[
        "collection_observation_rate"
    ] = (
        len(observed_collection)
        / len(collection_names)
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save summary JSON.

    summary_path = (
        OUTPUT_DIR /
        f"coverage_summary_{suffix}.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False
        )

    # Save individual results.

    export_df = df.copy()

    export_df["retrieved_sources"] = (
        export_df["retrieved_sources"]
        .apply(
            lambda value: json.dumps(
                value,
                ensure_ascii=False
            )
        )
    )

    export_df.to_csv(
        OUTPUT_DIR /
        f"coverage_results_{suffix}.csv",
        index=False,
        encoding="utf-8-sig"
    )

    if n_success:

        missed_ids = successful.loc[
            successful["exact_hit_at_5"] == False,
            "filename"
        ]

    else:

        missed_ids = []

    missed = export_df[
        export_df["filename"].isin(
            missed_ids
        )
    ]

    failed_export = export_df[
        export_df["success"] == False
    ]

    unobserved = pd.DataFrame({

        "filename": sorted(
            collection_names
            - observed_collection
        )
    })

    # Save Excel workbook.

    with pd.ExcelWriter(
        OUTPUT_DIR /
        f"coverage_results_{suffix}.xlsx",
        engine="openpyxl"
    ) as writer:

        pd.DataFrame(
            list(summary.items()),
            columns=["metric", "value"]
        ).to_excel(
            writer,
            sheet_name="Summary",
            index=False
        )

        export_df.to_excel(
            writer,
            sheet_name="All Documents",
            index=False
        )

        missed.to_excel(
            writer,
            sheet_name="Missed Documents",
            index=False
        )

        failed_export.to_excel(
            writer,
            sheet_name="Failed Requests",
            index=False
        )

        unobserved.to_excel(
            writer,
            sheet_name="Unobserved Files",
            index=False
        )

    print("\n" + "=" * 70)
    print("DOCUMENT DISCOVERABILITY SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nResults directory:", OUTPUT_DIR)

    return summary


# ==================================================
# 7. MAIN EVALUATION
# ==================================================

def run_coverage(
    limit=None,
    previous_requests=10
):

    inventory = load_inventory()

    selected = inventory

    if limit is not None:

        selected = inventory[:limit]

    if not selected:

        raise ValueError(
            "No documents selected."
        )

    suffix = (
        f"pilot_{limit}"
        if limit is not None
        else "full"
    )

    output_path = (
        OUTPUT_DIR /
        f"coverage_results_{suffix}.jsonl"
    )

    config = load_rag_config()

    client = RAGClient(
        config,
        cache_dir=RAW_RESPONSE_DIR,
        previous_requests=previous_requests
    )

    results = []

    print("=" * 70)
    print("DOCUMENT DISCOVERABILITY EVALUATION")
    print("=" * 70)

    print(
        "Collection files:",
        len(inventory)
    )

    print(
        "Selected files:",
        len(selected)
    )

    print(
        "Initial budget:",
        client.budget_summary()
    )

    try:

        with ThreadPoolExecutor(
            max_workers=2
        ) as executor:

            futures = {

                executor.submit(
                    evaluate_document,
                    client,
                    document
                ): document

                for document in selected
            }

            for index, future in enumerate(
                as_completed(futures),
                start=1
            ):

                result = future.result()

                results.append(result)

                if not result["success"]:

                    status = "FAILED"

                elif result["exact_hit_at_5"]:

                    status = (
                        f"HIT rank="
                        f"{result['exact_rank']}"
                    )

                else:

                    status = "MISS"

                cache_status = (
                    "CACHE"
                    if result["cached"]
                    else "LIVE"
                )

                print(
                    f"[{index}/{len(selected)}] "
                    f"{status} | "
                    f"{cache_status} | "
                    f"{result['filename']}"
                )

                if not result["success"]:

                    print(
                        "  Error:",
                        result["error"]
                    )

                save_results(
                    results,
                    output_path
                )

        print(
            "\nFinal budget:",
            client.budget_summary()
        )

    finally:

        client.close()

    return summarize(
        results,
        inventory,
        suffix
    )


# ==================================================
# 8. COMMAND-LINE INTERFACE
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--previous-requests",
        type=int,
        default=10
    )

    args = parser.parse_args()

    if args.limit is not None:

        if args.limit < 1:

            parser.error(
                "--limit must be positive."
            )

    run_coverage(
        limit=args.limit,
        previous_requests=args.previous_requests
    )


if __name__ == "__main__":

    main()
