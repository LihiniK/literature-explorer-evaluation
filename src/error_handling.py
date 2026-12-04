
import json
import time
import requests

from collections import Counter

from .config import (
    load_rag_config,
    SYSTEM_RESULTS_DIR
)


OUTPUT_DIR = (
    SYSTEM_RESULTS_DIR / "error_handling"
)


def build_test_cases(config):

    return [

        {
            "test_id": "ERR001",
            "description": "Empty messages list",
            "url": config.chat_url,
            "payload": {
                "messages": []
            }
        },

        {
            "test_id": "ERR002",
            "description": "Missing messages field",
            "url": config.chat_url,
            "payload": {}
        },

        {
            "test_id": "ERR003",
            "description": "Incorrect messages data type",
            "url": config.chat_url,
            "payload": {
                "messages": "invalid"
            }
        },

        {
            "test_id": "ERR004",
            "description": "Empty retrieval query",
            "url": config.context_url,
            "payload": {
                "query": ""
            }
        },

        {
            "test_id": "ERR005",
            "description": "Missing retrieval query",
            "url": config.context_url,
            "payload": {}
        }
    ]


def save_json(path, data):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )


def execute_test(session, config, case):

    start = time.perf_counter()

    result = {
        "test_id": case["test_id"],
        "description": case["description"],
        "payload": case["payload"],
        "status_code": None,
        "latency_seconds": None,
        "response_body": None,
        "outcome": None
    }

    try:

        response = session.post(

            case["url"],

            headers={
                "Authorization": (
                    f"Bearer {config.api_key}"
                ),
                "Content-Type": "application/json"
            },

            json=case["payload"],

            timeout=(10, 30),

            allow_redirects=False
        )

        result["latency_seconds"] = (
            time.perf_counter() - start
        )

        result["status_code"] = (
            response.status_code
        )

        result["response_body"] = (
            response.text
            .replace(
                config.api_key,
                "[REDACTED_KEY]"
            )
            .replace(
                config.base_url,
                "[REDACTED_URL]"
            )
        )

        status = response.status_code

        if status in {400, 422}:

            result["outcome"] = (
                "Validation error"
            )

        elif 200 <= status < 300:

            result["outcome"] = (
                "Unexpected success status"
            )

        elif status == 429:

            result["outcome"] = (
                "Rate limited"
            )

        elif 400 <= status < 500:

            result["outcome"] = (
                "Other client error"
            )

        elif status >= 500:

            result["outcome"] = (
                "Server error"
            )

        else:

            result["outcome"] = (
                "Unexpected HTTP status"
            )

    except requests.RequestException as exc:

        result["latency_seconds"] = (
            time.perf_counter() - start
        )

        result["outcome"] = (
            "Connection or timeout error"
        )

        result["error_type"] = (
            type(exc).__name__
        )

    return result


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    config = load_rag_config()

    cases = build_test_cases(config)

    results = []

    print("=" * 60)
    print("API ERROR HANDLING EVALUATION")
    print("=" * 60)

    with requests.Session() as session:

        for case in cases:

            result = execute_test(
                session,
                config,
                case
            )

            results.append(result)

            print("\n" + "-" * 60)

            print(
                result["test_id"],
                result["description"]
            )

            print(
                "HTTP status:",
                result["status_code"]
            )

            print(
                "Outcome:",
                result["outcome"]
            )

            print(
                "Response:",
                result["response_body"]
            )

            save_json(
                OUTPUT_DIR /
                "error_handling_results.json",
                results
            )

            if result["status_code"] in {
                429, 502, 503, 504
            }:

                print(
                    "Service limitation detected. "
                    "Stopping remaining tests."
                )

                break

            time.sleep(2)

    counts = Counter(
        row["outcome"]
        for row in results
    )

    summary = {

        "planned_tests": len(cases),

        "executed_tests": len(results),

        "validation_errors": counts[
            "Validation error"
        ],

        "unexpected_successes": counts[
            "Unexpected success status"
        ],

        "server_errors": counts[
            "Server error"
        ],

        "outcome_counts": dict(counts),

        "direct_requests_attempted": len(
            results
        )
    }

    save_json(
        OUTPUT_DIR /
        "error_handling_summary.json",
        summary
    )

    print("\n" + "=" * 60)
    print("ERROR HANDLING SUMMARY")
    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )


if __name__ == "__main__":

    main()
