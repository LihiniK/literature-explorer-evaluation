# LiteratureExplorer: RAG System Evaluation

**AI Engineering – Assignment 2 | University of Oulu | December 2026**

## 1. Introduction

In this assignment, I evaluated LiteratureExplorer, a retrieval-augmented generation (RAG) system that answers questions about scientific literature in AI Engineering. My goal was to understand how well the system retrieves relevant information, generates accurate answers and handles different types of questions.

Since I only had access to the system through its API, I treated it as a black box. I used Ragas for retrieval and answer quality evaluation, and implemented additional Python experiments to study document coverage, latency, retrieval consistency and error handling.

Through this assignment, I wanted to learn how to design a RAG evaluation pipeline, choose suitable metrics and interpret the results critically. I focused on the following questions:

- Does the system retrieve the information needed to answer a question?
- Are the generated answers relevant, grounded and factually correct?
- Can the system retrieve papers from the supplied document collection?
- How does it behave when questions require multiple papers or cannot be answered?
- How reliable is the LLM used to evaluate the answers?

## 2. Tools and models

| Component | Tool or model |
|---|---|
| RAG system | LiteratureExplorer |
| Retrieval embedding model | Amazon Titan Text Embeddings v2 |
| Answer generation model | Amazon Nova Lite v1:0 |
| Evaluation framework | Ragas 0.2.15 |
| Evaluation LLM | Gemma4 26B MoE (Lehmus AI) |
| Evaluation embeddings | Lehmus AI, 1024 dimensions |
| Programming environment | Python 3.11.16, Conda, Windows 11 |
| Main libraries | Requests, Pandas, NumPy, OpenAI, LangChain, PyMuPDF, OpenPyXL and Matplotlib |

The system models are based on the assignment description. I used the university-provided Lehmus AI service for question generation, reference verification and Ragas evaluation.

## 3. Implementation

The following diagram shows the main steps of my evaluation pipeline.

```mermaid
flowchart TD
    A[Excel catalogue and original PDFs] --> B[Extract text and prepare document inventory]
    B --> C[Sample papers and generate test questions]
    C --> D[Verify references and supporting evidence]
    D --> E[Frozen test dataset]
    E --> F[LiteratureExplorer API]
    F --> G[Save answers and retrieved contexts]
    G --> H[Ragas evaluation]
    G --> I[System evaluation]
    B --> I
    H --> J[Analysis and recommendations]
    I --> J
```

I divided the implementation into smaller Python modules so that I could test each stage separately, save intermediate results and avoid repeating API calls. The examples below illustrate the main steps. The complete scripts are available in [`src/`](src/).

### 3.1 Accessing the LiteratureExplorer API

I first tested the two available endpoints: `/v1/chat/completions` for generated answers and `/v1/context` for retrieved context. The chat endpoint also provides retrieval information, so I used it to collect the main evaluation dataset.

```python
from src.config import load_rag_config
from src.rag_client import RAGClient

config = load_rag_config()
client = RAGClient(config, previous_requests=10)

try:
    question = "What is WOLF?"
    chat = client.chat(question, use_cache=True)
    context = client.retrieve(question, use_cache=True)

    print(chat["success"], chat["latency_seconds"])
    print(context["success"], context["latency_seconds"])
finally:
    client.close()
```

I implemented a reusable API client with caching, timeouts, retries and request-budget tracking. This helped avoid sending unnecessary requests during development. The example uses the historical allowance from my original experiment; adjust it to account for actual earlier requests when running new experiments.

Complete implementation: [`src/rag_client.py`](src/rag_client.py) and [`src/config.py`](src/config.py).

### 3.2 Loading the literature collection and extracting PDF text

I used the supplied Excel file to identify paper titles and research categories, and the original PDFs to construct reference answers independently of LiteratureExplorer.

```powershell
python -m src.literature_loader
```

The PDF text was extracted using PyMuPDF, keeping the page numbers so that the supporting evidence could be traced back to the original documents.

```python
import pymupdf
from pathlib import Path

pdf_path = next(Path("data/papers").rglob("*.pdf"))

with pymupdf.open(pdf_path) as document:
    pages = [
        {"page": i + 1, "text": page.get_text("text", sort=True)}
        for i, page in enumerate(document)
    ]

print("Pages:", len(pages))
```

The original paper archive must be extracted locally before running this example.

| Collection statistic | Result |
|---|---:|
| Excel catalogue entries | 183 |
| Unique paper titles | 180 |
| Research categories | 28 |
| Successfully processed PDFs | 183/183 |
| Extracted pages | 6,016 |
| Extracted words | 3,018,149 |
| Documents with at least one empty extracted page | 5 |

Three titles occurred twice in the catalogue. One numeric paper ID was also duplicated. I therefore used PDF filenames for source-level evaluation rather than relying only on the catalogue IDs.

Complete implementation: [`src/literature_loader.py`](src/literature_loader.py) and [`src/pdf_processor.py`](src/pdf_processor.py).

### 3.3 Constructing the test dataset

I used category-aware random sampling with seed 42 to select papers. Lehmus AI generated candidate questions, reference answers and supporting quotations from the extracted passages. The quotations were checked against the source text, and a second LLM call checked whether the evidence supported the reference answer.

I initially planned to generate 40 questions. However, many comparative candidates did not pass the evidence checks. I decided to keep the 34-question dataset rather than accept questions with insufficient supporting evidence. This reduced the size of the comparative category, which I consider a limitation of my evaluation.

| Question type | Planned | Final |
|---|---:|---:|
| Factual | 10 | 10 |
| Technical | 10 | 10 |
| Comparative | 8 | 2 |
| Numerical | 6 | 6 |
| False premise | 3 | 3 |
| Unsupported | 3 | 3 |
| **Total** | **40** | **34** |

A total of 31 out of 110 answerable candidates were accepted, including only two of 40 comparative candidates. The three unsupported questions were added separately. The accepted questions reference 32 distinct PDFs.

The final dataset was saved before collecting LiteratureExplorer's answers. Each answerable record contains the question, reference answer, category, expected PDF filenames and supporting evidence with page numbers.

The dataset can be inspected with Pandas:

```python
import pandas as pd

questions = pd.read_json("data/test_dataset.jsonl", lines=True)
print(questions["category"].value_counts())
print(questions[["question_id", "user_input", "reference"]].head())
```

Complete implementation: [`src/generate_testset.py`](src/generate_testset.py). The final dataset is available in [JSONL](data/test_dataset.jsonl) and [Excel](data/test_dataset.xlsx) formats.

### 3.4 Collecting answers and running Ragas

I sent the 34 questions to LiteratureExplorer and saved its answers, retrieved contexts, source filenames and response times. All 34 requests succeeded. I evaluated the 31 answerable questions using five Ragas metrics. The three unsupported questions were evaluated separately for abstention.

| Metric | What I wanted to measure |
|---|---|
| Context Precision (CP) | Whether relevant chunks are ranked ahead of irrelevant chunks |
| Context Recall (CR) | Whether retrieved information supports the reference answer |
| Faithfulness (FF) | Whether the generated claims are supported by the retrieved context |
| Answer Relevancy (AR) | Whether the generated answer addresses the question |
| Factual Correctness (FC) | Claim-level agreement with the reference answer, using F1 scoring |

Here is a small example of the Ragas implementation using one of the collected samples:

```python
from ragas import EvaluationDataset, evaluate
from ragas.run_config import RunConfig
from src.ragas_evaluation import (
    configure_judge, create_metrics, load_records, prepare_samples
)
from src.config import PROCESSED_DATA_DIR

records = load_records(PROCESSED_DATA_DIR / "evaluation_dataset.jsonl")
eligible, excluded = prepare_samples(records)
row = eligible[0]

sample = EvaluationDataset.from_list([{
    "user_input": row["user_input"],
    "response": row["response"],
    "reference": row["reference"],
    "retrieved_contexts": row["retrieved_contexts"]
}])

llm, embeddings, _, _ = configure_judge()
result = evaluate(
    dataset=sample,
    metrics=create_metrics(),
    llm=llm,
    embeddings=embeddings,
    run_config=RunConfig(max_workers=1),
    raise_exceptions=False
)
print(result.to_pandas())
```

This example requires authorized Lehmus AI access and consumes judge requests. The full script evaluates in batches and saves checkpoints, so completed scores can be reused.

During the first run, I encountered a result-column naming mismatch: Ragas returned `factual_correctness(mode=f1)`, but my code expected `factual_correctness`. I corrected the extraction and recalculated only the missing scores, keeping the other four metrics unchanged.

Complete implementation: [`src/data_collection.py`](src/data_collection.py), [`src/ragas_evaluation.py`](src/ragas_evaluation.py) and [`src/recover_factual_correctness.py`](src/recover_factual_correctness.py).

### 3.5 System-level evaluation

Besides Ragas, I performed the following experiments:

| Experiment | Test design |
|---|---|
| Document discoverability | 183 PDF file tests, using 180 unique title-based queries |
| Expected source retrieval | Compare expected and retrieved PDF filenames for 31 questions |
| Retrieval consistency | Five questions, three fresh retrieval requests each |
| Query formulation sensitivity | Ten questions with added instruction prefixes |
| Missed documents | Retest 11 initially missed files using only their titles |
| Latency | 34 chat responses and 180 unique context queries |
| Abstention | Three unsupported questions |
| Error handling | Three malformed requests (five planned; stopped after HTTP 502) |
| Judge reliability | Five selected questions, three fresh FC evaluations each |

For example, expected source recall measures the fraction of required documents that were retrieved. Jaccard similarity measures how similar two retrieved document sets are.

```python
expected = {"paper_A.pdf", "paper_B.pdf"}
retrieved = {"paper_A.pdf", "paper_C.pdf"}

source_recall = len(expected & retrieved) / len(expected)
print(source_recall)  # 0.5

first = {"paper_A.pdf", "paper_C.pdf"}
second = {"paper_A.pdf", "paper_D.pdf"}
jaccard = len(first & second) / len(first | second)
print(jaccard)  # 0.333...
```

These are illustrative sets, not experimental observations. In the actual implementation, filenames are normalized and the expected source metrics use the top five retrieved contexts.

Complete implementation: [`src/document_coverage.py`](src/document_coverage.py), [`src/system_evaluation.py`](src/system_evaluation.py), [`src/error_handling.py`](src/error_handling.py) and [`src/judge_reliability.py`](src/judge_reliability.py).

I limited LiteratureExplorer concurrency to two workers and Ragas to four concurrent metric jobs. No stress testing was performed. The accounted request total was 263, including an allowance of ten earlier requests and three direct malformed requests.

## 4. Data analysis and results

I used Pandas and Matplotlib to summarize the individual scores, compare question categories and visualize the results. The following example uses the saved results without calling either API.

```python
import pandas as pd
import matplotlib.pyplot as plt

scores = pd.read_csv(
    "results/metrics/ragas_wnofibsjlomanbprgbdp_full.csv"
)

metrics = {
    "llm_context_precision_with_reference": "Context Precision",
    "context_recall": "Context Recall",
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "factual_correctness": "Factual Correctness"
}

summary = scores[list(metrics)].agg(["mean", "median", "std", "count"]).T
print(summary.round(4))
print(scores.groupby("category")[list(metrics)].mean().round(4))

summary["mean"].rename(index=metrics).plot.barh(xlim=(0, 1))
plt.xlabel("Mean Ragas score")
plt.title("Overall RAG quality")
plt.tight_layout()
plt.show()
```

The complete [`results_analysis.py`](src/results_analysis.py) script generates six figures and a consolidated Excel workbook. It also flags questions with missing expected sources or low metric scores for further investigation.

### 4.1 Overall RAG quality

All five metrics were successfully calculated for all 31 answerable questions, resulting in 155 valid scores.

| Metric | Mean | Median | Standard deviation |
|---|---:|---:|---:|
| Context Precision | 0.6948 | 0.8333 | 0.3565 |
| Context Recall | 0.8710 | 1.0000 | 0.3154 |
| Faithfulness | 0.8946 | 1.0000 | 0.2525 |
| Answer Relevancy | 0.8378 | 0.9595 | 0.3284 |
| Factual Correctness | 0.4723 | 0.5000 | 0.3129 |

![Overall Ragas metrics](results/figures/01_overall_ragas_metrics.png)

What surprised me was the difference between Faithfulness (0.8946) and Factual Correctness (0.4723). I learned that an answer can be supported by the retrieved context but still be incomplete or disagree with the reference answer. The difference may also partly reflect judge uncertainty. These scores are metric averages, not percentages of correct answers.

### 4.2 Performance by question type

| Category | n | CP | CR | FF | AR | FC |
|---|---:|---:|---:|---:|---:|---:|
| Factual | 10 | 0.8258 | 1.0000 | 1.0000 | 0.9657 | 0.5110 |
| Technical | 10 | 0.7206 | 0.8500 | 0.9134 | 0.8581 | 0.4150 |
| Comparative | 2 | 0.0000 | 0.2500 | 0.5000 | 0.0000 | 0.0000 |
| Numerical | 6 | 0.5454 | 0.8333 | 0.8333 | 0.8003 | 0.5600 |
| False premise | 3 | 0.9347 | 1.0000 | 0.8667 | 0.9776 | 0.6733 |

![Performance by question type](results/figures/02_category_heatmap.png)

The factual questions performed well in retrieval and grounding, while the comparative questions had the weakest results. Both comparative questions retrieved only one of their two expected papers. This provides evidence of incomplete multi-document retrieval in these cases, although two questions are not enough to generalize this finding.

The distribution of individual scores is shown below.

![Metric score distributions](results/figures/03_metric_distributions.png)

### 4.3 Document discoverability

| Measurement | Result |
|---|---:|
| Exact Hit@1 | 167/183 (91.26%) |
| Exact Hit@3 and Hit@5 | 172/183 (93.99%) |
| MRR@5 | 0.9262 |
| Initially missed files recovered | 3/11 |
| Cumulative targeted discoverability | 175/183 (95.63%) |
| Expected source Hit@5 on scientific questions | 29/31 (93.55%) |
| Mean expected source recall | 0.9032 |
| All expected sources retrieved | 27/31 (87.10%) |

![Document discoverability](results/figures/04_document_coverage.png)

I found that the system was good at retrieving explicitly named papers. When I changed the query to the paper title alone, three initially missed documents, including *Attention Is All You Need*, were recovered. This helped me understand how query formulation can affect retrieval. Eight files remained undiscovered under both targeted formulations, but I cannot conclude that they are absent from the index.

### 4.4 Latency and retrieval consistency

I measured client-side response latency and removed repeated title-query observations from the context latency analysis.

| Endpoint | n | Mean (s) | Median (s) | P25–P75 (s) | P95 (s) |
|---|---:|---:|---:|---:|---:|
| Chat | 34 | 1.1953 | 0.8969 | 0.7451–1.4682 | 2.4565 |
| Context | 180 | 0.2999 | 0.2863 | 0.2676–0.3223 | 0.3793 |

![Endpoint latency](results/figures/05_endpoint_latency.png)

The latency statistics can also be reproduced directly from the saved data:

```python
chat = pd.read_json("data/processed/evaluation_dataset.jsonl", lines=True)
context = pd.read_csv(
    "results/system_tests/document_coverage/coverage_results_full.csv"
).drop_duplicates(subset="query")

for name, frame in [("chat", chat), ("context", context)]:
    latency = frame.loc[frame["success"] == True, "latency_seconds"]
    print(name, latency.describe(percentiles=[0.25, 0.5, 0.75, 0.95]))
```

The repeated-query experiment produced a mean document-set Jaccard similarity of 1.00. Adding instruction prefixes to ten questions produced a mean similarity of 0.98, with no change in expected source recall. These results suggest stable document retrieval under the tested conditions, but they do not establish answer determinism or robustness to substantial semantic paraphrases.

The two latency datasets use different questions, so their difference is not an exact measurement of generation time.

### 4.5 Unsupported questions and API error handling

All three unsupported questions received the response `I don't know.` Although unrelated documents were retrieved, the system did not invent the requested values. This was a useful observation about abstention, but the sample is small.

| Malformed request | Result |
|---|---|
| Empty messages list | HTTP 400, informative validation error |
| Missing messages field | HTTP 400, informative validation error |
| Messages provided as a string | HTTP 502, server error |
| Empty retrieval query | Not tested |
| Missing retrieval query | Not tested |

I stopped the experiment after the HTTP 502 response to avoid unnecessary requests. The result suggests a possible issue with input-type validation, but the internal cause could not be determined without server logs.

### 4.6 Reliability of the LLM judge

I repeated Factual Correctness three times for five selected questions, disabling the local prompt cache. All 15 repeated scores were valid.

| Question | Original | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|---:|
| Q001 | 0.67 | 0.88 | 0.92 | 0.92 |
| Q013 | 0.00 | 0.00 | 0.00 | 0.00 |
| Q021 | 0.00 | 0.00 | 0.00 | 0.00 |
| Q025 | 1.00 | 1.00 | 1.00 | 1.00 |
| Q030 | 0.60 | 0.73 | 0.73 | 0.60 |

![Judge reliability](results/figures/06_judge_reliability.png)

The mean within-question standard deviation was 0.0196. However, Q001 changed from 0.67 in the original evaluation to a mean of 0.9067 in the repeated evaluation. Its generated answer appears to contain the six requested dimensions and correctly identify the five agent-related dimensions. This illustrates why an LLM score should not automatically be treated as ground truth.

The original evaluation was batched and used a local prompt cache, whereas the repeated evaluations were sequential with that cache disabled. I cannot isolate the cause of the variation. I kept the original aggregate score rather than replacing selected scores with more favourable ones.

## 5. Recommendations

Based on the results, I would prioritize the following improvements.

| Priority | Suggested improvement | How to evaluate it |
|---|---|---|
| High | Query decomposition and diversified retrieval for multi-document questions | Expand the comparative dataset and target retrieval of all required sources in at least 80% of cases |
| High | Improve answer completeness and check judge agreement against independent evidence | Increase FC while maintaining Faithfulness; verify judge scores on an independently reviewed subset |
| Medium | Hybrid retrieval and reranking | Improve CP toward 0.80 without reducing CR |
| Medium | Audit ingestion, chunking and metadata | Investigate and retest the eight persistently undiscovered PDFs |
| Medium | Validate request schemas before processing | Return informative HTTP 4xx responses for malformed requests |
| Lower | Detect insufficient or irrelevant evidence | Preserve correct abstention while reducing irrelevant retrieval and incorrect refusals |

These are proposed improvements and evaluation targets, not changes that I implemented in LiteratureExplorer.

## 6. Repository structure

```text
literature-explorer-evaluation/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── src/                         # Evaluation and analysis scripts
├── notebooks/                   # Exploratory experiments
├── data/
│   ├── AI Engineering Literature.xlsx
│   ├── test_dataset.jsonl
│   ├── test_dataset.xlsx
│   ├── raw_responses/            # Original API responses and metadata
│   └── processed/                # Inventories and collected evaluation records
├── results/
│   ├── metrics/                 # Ragas scores
│   ├── system_tests/            # System experiments
│   ├── figures/                 # PNG and PDF figures
│   └── analysis/                # Consolidated analysis workbook
└── report/                      # Assignment report (when added)
```

The original PDF archive, extracted full-text documents, temporary generation cache and private `.env` are excluded from the repository. Source material and excerpts should only be shared as permitted by the course and their respective rights.

## 7. How to reproduce the evaluation

### Step 1 – Set up the environment

```powershell
git clone https://github.com/LihiniK/literature-explorer-evaluation.git
cd literature-explorer-evaluation
conda create -n rag_evaluation python=3.11.16 -y
conda activate rag_evaluation
python -m pip install -r requirements.txt
```

The original experiments used Windows 11 and Ragas 0.2.15. Some dependencies may need adjustment on other operating systems.

### Step 2 – Reproduce the analysis offline

```powershell
Copy-Item .env.example .env
python -m src.results_analysis
```

Run the copy command only if `.env` does not already exist. The saved results and model ID in the template are sufficient for offline analysis; actual API credentials and VPN access are not required. This is the simplest way to reproduce the reported figures and tables.

### Step 3 – Configure API access (for new experiments)

Set the following variables in your local `.env` using authorized course credentials:

```ini
RAG_BASE_URL=
RAG_API_KEY=
JUDGE_BASE_URL=
JUDGE_API_KEY=
JUDGE_LLM_MODEL=wnofibsjlomanbprgbdp
JUDGE_EMBEDDING_MODEL=sxnzyzvwqxurdogkfxoe
```

The Lehmus AI service requires the university network or VPN. The original model availability may change. Keep API credentials private and do not commit `.env`.

### Step 4 – Rebuild the dataset (optional)

Download the original paper archive using the assignment instructions, extract it to `data/papers/` and keep the supplied Excel catalogue in `data/`.

```powershell
python -m src.literature_loader
python -m src.pdf_processor
python -m src.generate_testset
```

The generator refuses to overwrite an existing dataset. Archive the existing JSONL and Excel files first if intentionally rebuilding. A fixed seed controls sampling, but LLM generation can still vary. Use the submitted frozen test set to reproduce the reported experiment.

### Step 5 – Run the evaluations (optional)

```powershell
python -m src.data_collection --previous-requests 10
python -m src.ragas_evaluation
python -m src.document_coverage --previous-requests 10
python -m src.system_evaluation
python -m src.error_handling
python -m src.judge_reliability
python -m src.results_analysis
```

These commands are listed to document the original evaluation sequence. They require authorized API access, consume requests and may overwrite results. Use a separate working copy for new experiments and adjust the historical request allowance to reflect actual untracked calls. The system evaluation script uses a fixed historical allowance of ten; update it if necessary. Direct malformed requests bypass the client budget tracker and should not be repeatedly executed. The factual correctness recovery script is only needed if the original result-column extraction issue occurs.

## 8. Main result files

| File | Description |
|---|---|
| [Test dataset (JSONL)](data/test_dataset.jsonl) | Frozen questions, references and supporting evidence |
| [Test dataset (Excel)](data/test_dataset.xlsx) | Readable version of the test set |
| [Raw responses](data/raw_responses/) | Original API response records |
| [Collected evaluation dataset](data/processed/evaluation_dataset.jsonl) | Answers and retrieved contexts |
| [Ragas results](results/metrics/) | Individual scores and summaries |
| [System results](results/system_tests/) | Discoverability, robustness, errors and judge reliability |
| [Figures](results/figures/) | Six evaluation figures |
| [Final analysis workbook](results/analysis/final_evaluation_analysis.xlsx) | Combined results and question-level details |
| [Failure cases](results/analysis/failure_cases.csv) | 14 cases flagged by exploratory diagnostic criteria |

## 9. Limitations

The test set is small and category-aware rather than statistically representative. In particular, only two comparative and three unsupported questions were included. The same LLM family was used for question generation, reference verification and judging, which may introduce bias. There was no formal human evaluation, and matching quotations against extracted text does not guarantee that the references are complete or correctly interpreted.

PDF extraction and fuzzy title matching may also introduce errors. Eleven eligible documents did not meet the catalogue matching threshold. Title-based discoverability does not prove complete indexing of the source collection, and exact filename matching may penalize retrieval of equivalent duplicate papers.

Finally, the experiments were conducted under a limited workload without internal logs or stress testing. The query variants were simple instruction-prefix modifications, and only three malformed requests were tested. The judge repeatability experiment measured consistency rather than agreement with human judgments.

## 10. Conclusion and what I learned

From this evaluation, I found that LiteratureExplorer is fast and generally effective at retrieving explicitly named scientific papers. It also showed relatively high Faithfulness and stable document retrieval in the repeated-query tests. However, the low Factual Correctness score and the failures on both comparative questions suggest that more work is needed on answer completeness and multi-document retrieval.

I also learned that evaluating a RAG system requires more than a single score. Document-level retrieval, passage relevance, answer grounding and factual agreement measure different aspects of performance. The variability of the LLM judge is another important factor to consider when interpreting the results.

Overall, I would consider LiteratureExplorer useful for initial literature exploration, but I would still verify its answers against the original papers, especially for complex scientific questions.

## 11. Use of AI tools

I used ChatGPT to help with evaluation planning, coding, debugging and writing. I used Lehmus AI for test set generation, reference verification and Ragas evaluation. I ran the experiments locally and reported the measured results.

## References

- University of Oulu (2026). AI Engineering, Assignment 2 instructions and supplied literature catalogue.
- Es, S. et al. (2024). [RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217).
- [Ragas documentation (v0.2.15)](https://docs.ragas.io/en/v0.2.15/).
- [Ragas source code](https://github.com/explodinggradients/ragas).
