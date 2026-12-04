# LiteratureExplorer: RAG System Evaluation

**AI Engineering – Assignment 2 | University of Oulu | December 2026**

## 1. Reproduce the evaluation

This repository accompanies the Assignment 2 report. The submitted dataset and saved responses are the basis of the reported results. **Start with the offline analysis** to reproduce the tables and figures without contacting LiteratureExplorer or Lehmus AI. Fresh API evaluations are optional and can yield different scores.

### 1.1 Set up the environment

The original evaluation was conducted on Windows 11 with Python 3.11.16 and Ragas 0.2.15. Run the following in PowerShell from a machine with Git and Conda installed:

```powershell
git clone https://github.com/LihiniK/literature-explorer-evaluation.git
cd literature-explorer-evaluation
conda create -n rag_evaluation python=3.11.16 -y
conda activate rag_evaluation
python -m pip install -r requirements.txt
python -m pip check
```

The dependency list was exported from the original environment; platform-specific packages may require adjustments on other operating systems. Run all module commands from the repository root.

### 1.2 Reproduce the saved results offline (recommended)

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -m src.results_analysis
```

No API key or VPN is needed for this step. The script reads the model ID from the local configuration to locate the saved metric files. Keep `JUDGE_LLM_MODEL=wnofibsjlomanbprgbdp` when reproducing the submitted results.

Expected checks: 34 dataset records, 31 Ragas-evaluated records, 155 valid metric scores and 14 cases flagged by exploratory diagnostic criteria. Six figures are regenerated in PNG and PDF formats in `results/figures/`; the consolidated workbook and failure-case CSV are written to `results/analysis/`. This reproduces the analysis of saved scores, not the LLM judgments themselves.

### 1.3 Inspect the submitted evidence without API access

| Deliverable | Location |
|---|---|
| Report | Submitted with the assignment; repository copy in `report/` if included |
| Evaluation code | [`src/`](src/) |
| Frozen test set | [`data/test_dataset.jsonl`](data/test_dataset.jsonl) / [`Excel version`](data/test_dataset.xlsx) |
| Raw endpoint responses | [`data/raw_responses/`](data/raw_responses/) |
| Collected answers and contexts | [`data/processed/evaluation_dataset.jsonl`](data/processed/evaluation_dataset.jsonl) |
| Metric and system results | [`results/metrics/`](results/metrics/), [`results/system_tests/`](results/system_tests/) |
| Combined analysis | [`final_evaluation_analysis.xlsx`](results/analysis/final_evaluation_analysis.xlsx) |

Each answerable test record contains `question_id`, `category`, `difficulty`, `user_input`, `reference`, `expected_sources` and supporting evidence with filenames, page numbers and quotations. The `answerable` flag distinguishes the three unsupported questions. The processed evaluation records link the question IDs to the original API request IDs, responses, retrieved contexts and timing metadata. Raw request records are retained under `data/raw_responses/requests/`; the earlier exploratory responses and direct malformed-request results are stored separately. Direct error-test response bodies are in `results/system_tests/error_handling/error_handling_results.json`.

The following offline example checks the question-to-response linkage and prints a selected failure case, including the retrieved passages:

```python
import json
from pathlib import Path

root = Path('.')
def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

questions = read_jsonl(root / 'data/test_dataset.jsonl')
responses = read_jsonl(root / 'data/processed/evaluation_dataset.jsonl')
assert len(questions) == len(responses) == 34
assert len({q['question_id'] for q in questions}) == 34
assert {q['question_id'] for q in questions} == {r['question_id'] for r in responses}
row = next(r for r in responses if r['question_id'] == 'Q021')
for field in ('user_input', 'reference', 'response', 'expected_sources',
              'retrieval_metadata', 'retrieved_contexts', 'request_id'):
    print(field, ':', row.get(field))
raw_path = root / 'data/raw_responses/requests' / f"{row['request_id']}.json"
print('Raw record:', raw_path, 'exists:', raw_path.is_file())
```

### 1.4 Configure authorized API access (optional)

Use a separate working copy for new experiments, since scripts may update caches and overwrite output files. Set the following variables in a private `.env` using course-provided credentials:

```ini
RAG_BASE_URL=
RAG_API_KEY=
JUDGE_BASE_URL=
JUDGE_API_KEY=
JUDGE_LLM_MODEL=wnofibsjlomanbprgbdp
JUDGE_EMBEDDING_MODEL=sxnzyzvwqxurdogkfxoe
JUDGE_TIMEOUT_SECONDS=120
```

Lehmus AI requires the university network or VPN. Model availability can change; using a different judge constitutes a different evaluation. Never commit actual credentials or confidential endpoint URLs. The original paper collection and full extracted text are excluded from the repository; obtain the source archive through the course instructions if rebuilding the dataset.

### 1.5 Run the evaluation scripts

The commands below document the workflow and important parameters. They are **not required** for checking the submitted results.

| Stage | Command (PowerShell) | Purpose |
|---|---|---|
| Catalogue | `python -m src.literature_loader` | Normalize the supplied Excel catalogue |
| PDF extraction | `python -m src.pdf_processor` | Extract page text and inventory from `data/papers/` |
| Test generation | `python -m src.generate_testset` | Generate and filter a new dataset (optional) |
| Collection pilot | `python -m src.data_collection --limit 5 --previous-requests 10 --output data/processed/pilot_dataset.jsonl` | Collect five answers |
| Ragas pilot | `python -m src.ragas_evaluation --input data/processed/pilot_dataset.jsonl --limit 2` | Check judge compatibility |
| Full collection | `python -m src.data_collection --previous-requests 10` | Collect the frozen test set |
| Full Ragas | `python -m src.ragas_evaluation --batch-size 4` | Evaluate answerable samples |
| FC recovery | `python -m src.recover_factual_correctness` | Recover missing FC scores if required |
| Discoverability pilot | `python -m src.document_coverage --limit 5 --previous-requests 10` | Check retrieval parsing |
| Full discoverability | `python -m src.document_coverage --previous-requests 10` | Test all supplied files |
| System tests | `python -m src.system_evaluation` | Source recall, consistency, prefix variants, follow-up, abstention and latency |
| Error handling | `python -m src.error_handling` | Bounded malformed-request test |
| Judge reliability | `python -m src.judge_reliability` | Repeat FC on five selected records |
| Analysis | `python -m src.results_analysis` | Regenerate statistics and figures offline |

For a new dataset, first extract the course paper archive into `data/papers/` and place the catalogue at `data/AI Engineering Literature.xlsx`. The generator refuses to overwrite an existing dataset; archive the existing JSONL and Excel files first. The submitted filtered dataset should be used for reproducing the reported evaluation rather than regenerating questions.

`--limit` selects a subset; `--input` selects a collected JSONL dataset for Ragas; `--output` selects the collection output file; `--batch-size` sets the Ragas batch size; `--model` optionally selects an alternative judge ID. `--previous-requests` is a historical allowance for calls not tracked by the client, not the total number of calls made so far. The value 10 reflects the original experiment. Adjust it for actual untracked calls; `system_evaluation.py` uses a fixed allowance of ten. The three direct error-handling calls bypassed the client counter. Do not repeatedly run malformed-input tests, particularly after server errors.

The original workflow used at most two concurrent LiteratureExplorer requests and four Ragas metric jobs, with caching and checkpoints. Existing cached results may be reused on rerun; an independent fresh experiment requires a separate cache/output state. No stress testing was performed. The saved Factual Correctness scores were recovered after correcting a result-column naming mismatch; successful scores from the other metrics were preserved. Exact numerical reproduction of fresh judge calls is not guaranteed.

## 2. Introduction

This assignment evaluates LiteratureExplorer, a retrieval-augmented generation (RAG) system that answers questions about scientific literature in AI Engineering. The objective was to assess the relevance of retrieved information, the accuracy of generated answers and the system’s performance across different question types.

As access was limited to the API, LiteratureExplorer was evaluated as a black box. Ragas was used to assess retrieval and answer quality, while additional Python experiments were implemented to examine document coverage, latency, retrieval consistency and error handling.

The assignment also provided practical experience in designing a RAG evaluation pipeline, selecting appropriate metrics and critically interpreting experimental results. The evaluation focused on the following questions:

- Does the system retrieve the information needed to answer a question?
- Are the generated answers relevant, grounded and factually correct?
- Can the system retrieve papers from the supplied document collection?
- How does it behave when questions require multiple papers or cannot be answered?
- How reliable is the LLM used to evaluate the answers?

## 3. Tools and models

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

The system models are based on the assignment description. The university-provided Lehmus AI service was used for question generation, reference verification and Ragas evaluation.

## 4. Implementation

The following diagram illustrates the main stages of the evaluation pipeline.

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

The implementation was organized into smaller Python modules to enable independent testing of each stage, preserve intermediate results and minimize repeated API calls. The examples below illustrate the main steps. The complete scripts are available in [`src/`](src/).

### 4.1 Accessing the LiteratureExplorer API

Two available endpoints were initially tested: `/v1/chat/completions` for generated answers and `/v1/context` for retrieved context. As the chat endpoint also provides retrieval information, it was used to collect the main evaluation dataset.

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

A reusable API client was implemented with caching, timeouts, retries and request-budget tracking to minimize unnecessary requests during development. The example uses the historical request allowance from the original experiment; this should be adjusted to account for actual earlier requests when running new experiments.

Complete implementation: [`src/rag_client.py`](src/rag_client.py) and [`src/config.py`](src/config.py).

### 4.2 Loading the literature collection and extracting PDF text

The supplied Excel file was used to identify paper titles and research categories, while the original PDFs were used to construct reference answers independently of LiteratureExplorer.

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

Three titles occurred twice in the catalogue. One numeric paper ID was also duplicated. PDF filenames were therefore used for source-level evaluation rather than relying solely on catalogue IDs.

Complete implementation: [`src/literature_loader.py`](src/literature_loader.py) and [`src/pdf_processor.py`](src/pdf_processor.py).

### 4.3 Constructing the test dataset

Papers were selected through category-aware random sampling with seed 42. Lehmus AI generated candidate questions, reference answers and supporting quotations from the extracted passages. The quotations were checked against the source text, and a second LLM call was used to assess whether the evidence supported the reference answer.

The initial target was 40 questions. However, many comparative candidates did not pass the evidence checks. The final dataset of 34 questions was retained rather than accepting questions with insufficient supporting evidence. The resulting small comparative category is a limitation of the evaluation.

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

To reduce bias toward easy questions, the questions were constructed from the supplied literature before querying LiteratureExplorer, rather than selected using its answers or scores. Technical, numerical, comparative and false-premise questions were intentionally included alongside factual questions. The filter was based on evidence support, not endpoint performance. Nevertheless, LLM-based generation and verification can favour questions that are easier to formulate or verify, and the low comparative acceptance rate leaves an important coverage gap. No claim of an unbiased or representative benchmark is made.

The final dataset was saved before collecting LiteratureExplorer's answers. Each answerable record contains the question, reference answer, category, expected PDF filenames and supporting evidence with page numbers.

The dataset can be inspected with Pandas:

```python
import pandas as pd

questions = pd.read_json("data/test_dataset.jsonl", lines=True)
print(questions["category"].value_counts())
print(questions[["question_id", "user_input", "reference"]].head())
```

Complete implementation: [`src/generate_testset.py`](src/generate_testset.py). The final dataset is available in [JSONL](data/test_dataset.jsonl) and [Excel](data/test_dataset.xlsx) formats.

### 4.4 Collecting answers and running Ragas

The 34 questions were submitted to LiteratureExplorer, and the generated answers, retrieved contexts, source filenames and response times were recorded. All 34 requests succeeded. The 31 answerable questions were evaluated using five Ragas metrics, while the three unsupported questions were assessed separately for abstention.

| Metric | Evaluation objective |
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

During the initial evaluation, a result-column naming mismatch was identified: Ragas returned `factual_correctness(mode=f1)`, whereas the implementation expected `factual_correctness`. The extraction logic was corrected, and only the missing scores were recalculated, preserving the results of the other four metrics.

Complete implementation: [`src/data_collection.py`](src/data_collection.py), [`src/ragas_evaluation.py`](src/ragas_evaluation.py) and [`src/recover_factual_correctness.py`](src/recover_factual_correctness.py).

### 4.5 System-level evaluation

In addition to the Ragas evaluation, the following system-level experiments were conducted:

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

LiteratureExplorer concurrency was limited to two workers, and Ragas evaluation was limited to four concurrent metric jobs. No stress testing was performed. The accounted request total was 263, including an allowance of ten earlier requests and three direct malformed requests.

## 5. Data analysis and results

Pandas and Matplotlib were used to summarize individual scores, compare question categories and visualize the results. The following example uses the saved results without calling either API.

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

### 5.1 Overall RAG quality

All five metrics were successfully calculated for all 31 answerable questions, resulting in 155 valid scores.

| Metric | Mean | Median | Standard deviation |
|---|---:|---:|---:|
| Context Precision | 0.6948 | 0.8333 | 0.3565 |
| Context Recall | 0.8710 | 1.0000 | 0.3154 |
| Faithfulness | 0.8946 | 1.0000 | 0.2525 |
| Answer Relevancy | 0.8378 | 0.9595 | 0.3284 |
| Factual Correctness | 0.4723 | 0.5000 | 0.3129 |

![Overall Ragas metrics](results/figures/01_overall_ragas_metrics.png)

A notable finding was the difference between Faithfulness (0.8946) and Factual Correctness (0.4723). This illustrates that an answer can be supported by retrieved context while remaining incomplete or differing from the reference answer. The difference may also partly reflect judge uncertainty. These scores are metric averages, not percentages of correct answers.

### 5.2 Performance by question type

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

### 5.3 Document discoverability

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

The system showed strong discoverability for explicitly named papers. When the query was reduced to the paper title alone, three initially missed documents, including *Attention Is All You Need*, were recovered. This highlights the influence of query formulation on retrieval. Eight files remained undiscovered under both targeted formulations, although this does not establish that they are absent from the index.

### 5.4 Latency and retrieval consistency

Client-side response latency was measured, and repeated title-query observations were excluded from the context latency analysis.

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

### 5.5 Unsupported questions and API error handling

All three unsupported questions received the response `I don't know.` Although unrelated documents were retrieved, the system did not invent the requested values. This was a useful observation about abstention, but the sample is small.

| Malformed request | Result |
|---|---|
| Empty messages list | HTTP 400, informative validation error |
| Missing messages field | HTTP 400, informative validation error |
| Messages provided as a string | HTTP 502, server error |
| Empty retrieval query | Not tested |
| Missing retrieval query | Not tested |

The experiment was stopped after the HTTP 502 response to avoid unnecessary requests. The result suggests a possible issue with input-type validation, but the internal cause could not be determined without server logs.

### 5.6 Reliability of the LLM judge

Factual Correctness was evaluated three additional times for five selected questions, with the local prompt cache disabled. All 15 repeated scores were valid.

| Question | Original | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|---:|
| Q001 | 0.67 | 0.88 | 0.92 | 0.92 |
| Q013 | 0.00 | 0.00 | 0.00 | 0.00 |
| Q021 | 0.00 | 0.00 | 0.00 | 0.00 |
| Q025 | 1.00 | 1.00 | 1.00 | 1.00 |
| Q030 | 0.60 | 0.73 | 0.73 | 0.60 |

![Judge reliability](results/figures/06_judge_reliability.png)

The mean within-question standard deviation was 0.0196. However, Q001 changed from 0.67 in the original evaluation to a mean of 0.9067 in the repeated evaluation. Its generated answer appears to contain the six requested dimensions and correctly identify the five agent-related dimensions. This illustrates why an LLM score should not automatically be treated as ground truth.

The original evaluation was batched and used a local prompt cache, whereas the repeated evaluations were sequential with that cache disabled. The cause of the variation could not be isolated. The original aggregate score was retained rather than selectively replacing scores with more favourable ones.

## 6. Recommendations

Based on the experimental results, the following improvements are proposed in order of priority.

| Priority | Suggested improvement | How to evaluate it |
|---|---|---|
| High | Query decomposition and diversified retrieval for multi-document questions | Expand the comparative dataset and target retrieval of all required sources in at least 80% of cases |
| High | Improve answer completeness and check judge agreement against independent evidence | Increase FC while maintaining Faithfulness; verify judge scores on an independently reviewed subset |
| Medium | Hybrid retrieval and reranking | Improve CP toward 0.80 without reducing CR |
| Medium | Audit ingestion, chunking and metadata | Investigate and retest the eight persistently undiscovered PDFs |
| Medium | Validate request schemas before processing | Return informative HTTP 4xx responses for malformed requests |
| Lower | Detect insufficient or irrelevant evidence | Preserve correct abstention while reducing irrelevant retrieval and incorrect refusals |

These are proposed improvements and evaluation targets; no corresponding changes were implemented in LiteratureExplorer.

## 7. Repository structure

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

## 10. Conclusion and learning outcomes

The evaluation indicates that LiteratureExplorer is fast and generally effective at retrieving explicitly named scientific papers. Relatively high Faithfulness and stable document retrieval were also observed in the repeated-query tests. However, the low Factual Correctness score and the failures on both comparative questions highlight potential areas for improvement in answer completeness and multi-document retrieval.

A key learning outcome of this assignment was the importance of evaluating RAG systems using multiple complementary metrics rather than relying on a single score. Document-level retrieval, passage relevance, answer grounding and factual agreement capture different aspects of performance. The observed variability of the LLM judge also emphasizes the need for careful interpretation of automated evaluation results.

Overall, LiteratureExplorer appears useful for initial literature exploration. However, verification against the original papers is recommended, particularly for complex scientific questions.

## 11. Use of AI tools

ChatGPT was used to support evaluation planning, coding, debugging and writing. Lehmus AI was used for test set generation, reference verification and Ragas evaluation. The experiments were run locally, and the measured results are reported.

## References

- University of Oulu (2026). AI Engineering, Assignment 2 instructions and supplied literature catalogue.
- Es, S. et al. (2024). [RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217).
- [Ragas documentation (v0.2.15)](https://docs.ragas.io/en/v0.2.15/).
- [Ragas source code](https://github.com/explodinggradients/ragas).
