
import json
import argparse

from pathlib import Path
from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed
)

from .config import (
    load_rag_config,
    DATA_DIR,
    PROCESSED_DATA_DIR
)

from .rag_client import RAGClient


DATASET_PATH = DATA_DIR / "test_dataset.jsonl"

OUTPUT_PATH = (
    PROCESSED_DATA_DIR / "evaluation_dataset.jsonl"
)


def load_dataset(path: Path) -> list[dict]:
    """Load and validate the evaluation questions."""

    records = []

    with open(path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            record = json.loads(line)

            required_fields = {
                "question_id",
                "category",
                "difficulty",
                "user_input",
                "reference",
                "expected_sources",
                "answerable"
            }

            missing = required_fields - record.keys()

            if missing:

                raise ValueError(
                    f"Line {line_number}: "
                    f"missing fields {missing}"
                )

            if not isinstance(record["user_input"], str):
                raise ValueError(
                    f"Invalid question at line {line_number}"
                )

            if not record["user_input"].strip():
                raise ValueError(
                    f"Empty question at line {line_number}"
                )

            if not isinstance(record["answerable"], bool):
                raise ValueError(
                    f"Invalid answerable field at line {line_number}"
                )

            if record["answerable"]:

                if not isinstance(record["reference"], str):
                    raise ValueError(
                        f"Invalid reference at line {line_number}"
                    )

                if not record["reference"].strip():
                    raise ValueError(
                        f"Missing reference at line {line_number}"
                    )

            records.append(record)

    question_ids = [
        record["question_id"]
        for record in records
    ]

    if len(question_ids) != len(set(question_ids)):

        raise ValueError(
            "Duplicate question IDs detected."
        )

    if not records:
        raise ValueError("The evaluation dataset is empty.")

    return records


def collect_sample(
    client: RAGClient,
    sample: dict
) -> dict:
    """Collect and process one RAG evaluation sample."""

    result = client.chat(
        sample["user_input"],
        use_cache=True
    )

    processed = {
        **sample,

        "request_id": result["request_id"],
        "timestamp_utc": result["timestamp_utc"],
        "success": result["success"],
        "cached": result["cached"],
        "status_code": result["status_code"],

        "latency_seconds": result["latency_seconds"],

        "total_elapsed_seconds": result.get(
            "total_elapsed_seconds"
        ),

        "attempt_count": result.get("attempt_count"),

        "error": result.get("error"),

        "response": None,
        "retrieved_contexts": [],
        "retrieval_metadata": [],

        "retrieved_sources": [],
        "num_contexts": 0,
        "num_unique_sources": 0,

        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,

        "finish_reason": None
    }

    if not result["success"]:
        return processed

    data = result["response"]

    contexts = data.get("contexts", [])
    usage = data.get("usage") or {}

    sources = sorted({
        chunk["source"]
        for chunk in contexts
        if chunk.get("source")
    })

    processed.update({

        "response": (
            data["choices"][0]["message"]["content"]
        ),

        "retrieved_contexts": [
            chunk["text"]
            for chunk in contexts
        ],

        "retrieval_metadata": [
            {
                "rank": rank,
                "source": chunk.get("source"),
                "page": chunk.get("page"),
                "score": chunk.get("score")
            }
            for rank, chunk in enumerate(
                contexts,
                start=1
            )
        ],

        "retrieved_sources": sources,

        "num_contexts": len(contexts),

        "num_unique_sources": len(sources),

        "prompt_tokens": usage.get(
            "prompt_tokens"
        ),

        "completion_tokens": usage.get(
            "completion_tokens"
        ),

        "total_tokens": usage.get(
            "total_tokens"
        ),

        "finish_reason": (
            data["choices"][0].get("finish_reason")
        )
    })

    return processed


def save_jsonl(
    records: list[dict],
    output_path: Path
):
    """Atomically save the processed evaluation dataset."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = output_path.with_suffix(
        ".jsonl.tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    temporary_path.replace(output_path)


def collect_dataset(
    dataset_path: Path = DATASET_PATH,
    output_path: Path = OUTPUT_PATH,
    limit: int | None = None,
    previous_requests: int = 0
):
    """Run the complete data collection pipeline."""

    config = load_rag_config()

    samples = load_dataset(dataset_path)

    if limit is not None:

        if limit <= 0:
            raise ValueError("Limit must be positive.")

        samples = samples[:limit]

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    client = RAGClient(
        config,
        previous_requests=previous_requests
    )

    print("=" * 60)
    print("LiteratureExplorer Data Collection")
    print("=" * 60)

    print("Questions:", len(samples))

    print(
        "Concurrent workers:",
        config.max_concurrent_requests
    )

    print("Initial budget:", client.budget_summary())

    results = []

    try:

        with ThreadPoolExecutor(
            max_workers=config.max_concurrent_requests
        ) as executor:

            futures = {
                executor.submit(
                    collect_sample,
                    client,
                    sample
                ): sample

                for sample in samples
            }

            for completed, future in enumerate(
                as_completed(futures),
                start=1
            ):

                sample = futures[future]

                try:

                    result = future.result()

                except Exception as exc:

                    result = {
                        **sample,
                        "success": False,
                        "error": type(exc).__name__,
                        "response": None,
                        "retrieved_contexts": []
                    }

                results.append(result)

                results.sort(
                    key=lambda item: item["question_id"]
                )

                # Save after each completed sample.
                save_jsonl(results, output_path)

                status = (
                    "SUCCESS"
                    if result["success"]
                    else "FAILED"
                )

                cache_status = (
                    "CACHE"
                    if result.get("cached")
                    else "LIVE"
                )

                latency = result.get(
                    "latency_seconds"
                )

                latency_text = (
                    f"{latency:.3f}s"
                    if latency is not None
                    else "N/A"
                )

                print(
                    f"[{completed}/{len(samples)}] "
                    f"{result['question_id']} | "
                    f"{status} | "
                    f"{cache_status} | "
                    f"{latency_text}"
                )

    finally:

        client.close()

    successful = sum(
        record["success"]
        for record in results
    )

    failed = len(results) - successful

    print("\n" + "=" * 60)
    print("Collection Summary")
    print("=" * 60)

    print("Total questions:", len(results))
    print("Successful:", successful)
    print("Failed:", failed)

    print(
        "Cached responses:",
        sum(
            bool(record.get("cached"))
            for record in results
        )
    )

    print("Final budget:", client.budget_summary())

    print("Output:", output_path)

    return results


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
        required=True
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH
    )

    args = parser.parse_args()

    collect_dataset(
        limit=args.limit,
        previous_requests=args.previous_requests,
        output_path=args.output
    )


if __name__ == "__main__":
    main()
