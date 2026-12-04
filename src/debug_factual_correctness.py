import logging
import traceback

from ragas import EvaluationDataset, evaluate
from ragas.metrics import FactualCorrectness
from ragas.run_config import RunConfig

from .ragas_evaluation import (
    configure_judge,
    load_records,
    prepare_samples
)

from .config import PROCESSED_DATA_DIR


logging.basicConfig(level=logging.INFO)

logging.getLogger("ragas").setLevel(logging.DEBUG)


def main():

    records = load_records(
        PROCESSED_DATA_DIR /
        "evaluation_dataset.jsonl"
    )

    eligible, excluded = prepare_samples(records)

    record = eligible[0]

    print("=" * 60)
    print("FACTUAL CORRECTNESS DIAGNOSTIC")
    print("=" * 60)

    print("\nQuestion ID:")
    print(record["question_id"])

    print("\nQuestion:")
    print(record["user_input"])

    print("\nReference answer:")
    print(record["reference"])

    print("\nGenerated answer:")
    print(record["response"])

    llm, embeddings, model_id, embedding_id = (
        configure_judge()
    )

    print("\nJudge model:", model_id)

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

    config = RunConfig(
        timeout=180,
        max_workers=1,
        max_retries=1,
        seed=42
    )

    try:

        result = evaluate(
            dataset=dataset,
            metrics=[metric],
            llm=llm,
            embeddings=embeddings,
            run_config=config,
            raise_exceptions=True,
            show_progress=True
        )

        print("\nEvaluation result:")
        print(result)

        df = result.to_pandas()

        print("\nDetailed result:")
        print(df[metric.name])

    except Exception as exc:

        print("\nFACTUAL CORRECTNESS FAILED")

        print("Error type:", type(exc).__name__)

        print("Error message:", str(exc))

        traceback.print_exc()


if __name__ == "__main__":
    main()