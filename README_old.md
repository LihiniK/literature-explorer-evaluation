# LiteratureExplorer: RAG System Evaluation

**AI Engineering — Assignment 2 | University of Oulu | December 2026**

## Overview

This project evaluates LiteratureExplorer, an existing retrieval-augmented generation (RAG) system for scientific literature in AI Engineering. The aim is to assess the quality of its retrieval and generated answers, as well as document discoverability, response latency, reliability and error handling.

The system is evaluated as a black box through its API. No changes were made to its internal implementation, and server logs were not available. The evaluation uses Ragas, Lehmus AI and deterministic Python-based system tests.

## Evaluation objectives

- Assess the relevance and completeness of retrieved evidence.
- Evaluate answer grounding, relevance and factual agreement with reference answers.
- Investigate whether the supplied scientific papers can be retrieved.
- Measure latency, retrieval consistency, sensitivity to query formulation and error handling.
- Examine appropriate abstention and the repeatability of the LLM judge.
- Identify practical improvements supported by experimental results.

## System and evaluation tools

| Component | Description |
|---|---|
| System under evaluation | LiteratureExplorer |
| System embedding model | Amazon Titan Text Embeddings v2 (as specified in the assignment) |
| System generation model | Amazon Nova Lite v1:0 (as specified in the assignment) |
| API endpoints | `POST /v1/chat/completions`, `POST /v1/context` |
| Evaluation framework | Ragas 0.2.15 |
| Evaluation LLM | Lehmus AI, Gemma4 26B MoE (`wnofibsjlomanbprgbdp`) |
| Evaluation embeddings | Lehmus AI (`sxnzyzvwqxurdogkfxoe`), 1024 dimensions |
| Environment | Python 3.11.16, Conda, Windows 11 |
| Main libraries | Pandas, NumPy, Requests, OpenAI, LangChain, PyMuPDF, OpenPyXL, Matplotlib |

## Dataset construction

The lecturer supplied an Excel literature catalogue and a ZIP archive of the original scientific papers. The catalogue contains 183 entries, 180 unique titles and 28 research categories. All 183 PDF files were successfully processed, yielding 6,016 pages and 3,018,149 extracted words. Five documents contained at least one empty extracted page.

The evaluation dataset was constructed independently of LiteratureExplorer's answers. A category-aware sampling procedure (seed 42) selected papers from the collection. Candidate questions and reference answers were generated using Lehmus AI from extracted PDF passages. Supporting quotations were checked against the original extracted text, followed by LLM-based semantic verification. The dataset was frozen before collecting the system answers.

| Question type | Target | Accepted |
|---|---:|---:|
| Factual | 10 | 10 |
| Technical | 10 | 10 |
| Comparative | 8 | 2 |
| Numerical | 6 | 6 |
| False premise | 3 | 3 |
| Unsupported | 3 | 3 |
| **Total** | **40** | **34** |

Of 110 generated answerable candidates, 31 passed the checks (28.2%). Comparative candidates had a particularly low acceptance rate (2/40). Three synthetic unsupported questions were added separately. The final dataset references 32 distinct source PDFs.

Each answerable sample includes a question ID, category, difficulty, question, reference answer, expected source filenames, supporting quotations and PDF page numbers. The JSONL file is the machine-readable evaluation input; the Excel file supports inspection.

## Evaluation methodology

```mermaid
flowchart TD
    A[Excel catalogue and original PDFs] --> B[Text extraction and document inventory]
    B --> C[Category-aware document sampling]
    C --> D[Question and reference generation]
    D --> E[Evidence matching and semantic verification]
    E --> F[Frozen test dataset]
    F --> G[LiteratureExplorer API]
    G --> H[Saved responses and retrieved contexts]
    H --> I[Ragas quality evaluation]
    H --> J[System evaluation]
    B --> J
    I --> K[Results and recommendations]
    J --> K
```

### Ragas metrics

| Metric | What it measures |
|---|---|
| Context Precision | Whether relevant retrieved chunks are ranked ahead of irrelevant chunks, using the reference answer |
| Context Recall | Whether retrieved evidence supports the information required by the reference answer |
| Faithfulness | Whether claims in the generated response are supported by the retrieved context |
| Answer Relevancy | How closely the response addresses the question, using an LLM and embeddings |
| Factual Correctness | Claim-level agreement with the reference answer, using F1 scoring |

The five metrics were applied to the 31 answerable questions. Unsupported questions were evaluated separately for abstention. False-premise questions were treated as answerable because the incorrect assumption can be corrected using evidence.

### System evaluation

| Experiment | Test design |
|---|---|
| Document discoverability | 183 source-file tests (180 unique title-based queries), with exact filename Hit@1, Hit@3, Hit@5 and MRR@5 |
| Expected source retrieval | Compare retrieved filenames against expected sources for 31 answerable questions |
| Retrieval consistency | Five questions, three fresh retrieval requests per question; document-set Jaccard similarity |
| Query formulation sensitivity | Ten questions modified with instruction prefixes; compare retrieved source sets and recall |
| Missed document follow-up | Retest 11 initially missed files using their titles alone |
| Latency | 34 chat responses and 180 unique title-query context responses |
| Abstention | Inspect three deliberately unsupported questions |
| Error handling | Three malformed chat requests; stopped after HTTP 502 (five originally planned) |
| Judge repeatability | Five selected questions, three fresh Factual Correctness evaluations each |

Requests were cached where appropriate, and the maximum LiteratureExplorer client concurrency was two. Ragas used up to four concurrent metric jobs. No stress testing was performed. Estimated LiteratureExplorer request usage was 263, including ten historical requests allowed for in the budget and three direct malformed requests.

## Results

### Overall RAG quality

All 34 primary API requests succeeded. All five Ragas metrics were available for all 31 answerable questions (155 valid scores).

| Metric | Mean | Median | Standard deviation |
|---|---:|---:|---:|
| Context Precision | 0.6948 | 0.8333 | 0.3565 |
| Context Recall | 0.8710 | 1.0000 | 0.3154 |
| Faithfulness | 0.8946 | 1.0000 | 0.2525 |
| Answer Relevancy | 0.8378 | 0.9595 | 0.3284 |
| Factual Correctness | 0.4723 | 0.5000 | 0.3129 |

![Overall Ragas metrics](results/figures/01_overall_ragas_metrics.png)

Faithfulness was relatively high, while Factual Correctness was substantially lower. The system can produce answers supported by retrieved context without necessarily covering all required reference facts. Judge uncertainty also contributes to the observed discrepancy. These metric scores are not percentages of correct answers.

### Results by question category

| Category | n | CP | CR | FF | AR | FC |
|---|---:|---:|---:|---:|---:|---:|
| Factual | 10 | 0.8258 | 1.0000 | 1.0000 | 0.9657 | 0.5110 |
| Technical | 10 | 0.7206 | 0.8500 | 0.9134 | 0.8581 | 0.4150 |
| Comparative | 2 | 0.0000 | 0.2500 | 0.5000 | 0.0000 | 0.0000 |
| Numerical | 6 | 0.5454 | 0.8333 | 0.8333 | 0.8003 | 0.5600 |
| False premise | 3 | 0.9347 | 1.0000 | 0.8667 | 0.9776 | 0.6733 |

CP = Context Precision; CR = Context Recall; FF = Faithfulness; AR = Answer Relevancy; FC = Factual Correctness.

![Category-level results](results/figures/02_category_heatmap.png)

Both comparative questions retrieved only one of the two expected papers and received zero Factual Correctness and Answer Relevancy. This suggests a multi-document retrieval weakness in the tested cases, but the sample is too small to generalize confidently.

### Document discoverability and source retrieval

| Measurement | Result |
|---|---:|
| Initial exact Hit@1 | 167/183 (91.26%) |
| Initial exact Hit@5 | 172/183 (93.99%) |
| MRR@5 | 0.9262 |
| Initially missed documents recovered | 3/11 |
| Cumulative targeted discoverability | 175/183 (95.63%) |
| Expected source Hit@5 (answerable questions) | 29/31 (93.55%) |
| Mean expected source recall | 0.9032 |
| All expected sources retrieved | 27/31 (87.10%) |

![Document discoverability](results/figures/04_document_coverage.png)

Eight documents remained undiscovered through both targeted query formulations. This does not establish that they were absent from the index. Title-based discoverability is also different from complete page or chunk coverage.

### Latency and robustness

| Endpoint | n | Mean (s) | Median (s) | P25–P75 (s) | P95 (s) |
|---|---:|---:|---:|---:|---:|
| Chat | 34 | 1.1953 | 0.8969 | 0.7451–1.4682 | 2.4565 |
| Context (unique queries) | 180 | 0.2999 | 0.2863 | 0.2676–0.3223 | 0.3793 |

![Endpoint latency](results/figures/05_endpoint_latency.png)

Repeated retrieval requests had a mean document-set Jaccard similarity of 1.00. Instruction-prefix variants had a mean similarity of 0.98, with no change in expected source recall. These tests establish stability at the document-set level only, not chunk ranking or generated answer determinism. The endpoint latency tests use different queries and their difference is not a direct measurement of generation time.

### Abstention and error handling

All three unsupported questions received the answer `I don't know.` No unsupported numerical values were generated in these cases. Two malformed chat requests returned informative HTTP 400 errors; a request with an incorrect messages data type returned HTTP 502. The two remaining planned tests were not performed after the server error.

### Judge reliability

The Factual Correctness metric was repeated three times on five selected questions, with the local prompt cache disabled. All 15 repeated scores were valid. The mean within-question standard deviation was 0.0196 and the mean score range was 0.0340. Three questions had identical scores across repeats. However, Q001 changed from an original score of 0.67 to a repeated mean of 0.9067. The original batched evaluation and sequential repeat experiment differ in execution conditions, so the exact cause of the variation is uncertain.

![Judge repeatability](results/figures/06_judge_reliability.png)

The original aggregate Factual Correctness score is retained. The repeatability results are reported separately rather than selectively replacing scores.

## Recommendations

| Priority | Improvement | Proposed verification |
|---|---|---|
| High | Query decomposition and diversified multi-document retrieval | Expand the comparative set; retrieve both required sources in at least 80% of cases |
| High | Improve answer completeness and validate the judge against independent evidence | Increase Factual Correctness without reducing Faithfulness; check judge agreement on a reviewed subset |
| Medium | Hybrid retrieval and relevance reranking | Improve Context Precision toward 0.80 while preserving recall |
| Medium | Audit ingestion, metadata, chunking and indexing | Investigate and retest the eight persistently undiscovered PDFs |
| Medium | Request-schema validation | Return informative 4xx responses for malformed requests |
| Lower | Context sufficiency and relevance filtering | Preserve appropriate abstention while reducing irrelevant retrieval and incorrect refusals |

These are proposed future targets, not improvements implemented or measured in this assignment.

## Repository structure

```text
literature-explorer-evaluation/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── src/
│   ├── config.py
│   ├── rag_client.py
│   ├── literature_loader.py
│   ├── pdf_processor.py
│   ├── generate_testset.py
│   ├── data_collection.py
│   ├── ragas_evaluation.py
│   ├── recover_factual_correctness.py
│   ├── debug_factual_correctness.py
│   ├── document_coverage.py
│   ├── system_evaluation.py
│   ├── error_handling.py
│   ├── judge_reliability.py
│   └── results_analysis.py
├── data/
│   ├── AI Engineering Literature.xlsx
│   ├── test_dataset.jsonl
│   ├── test_dataset.xlsx
│   ├── raw_responses/
│   └── processed/
├── notebooks/
├── results/
│   ├── metrics/
│   ├── system_tests/
│   ├── figures/
│   └── analysis/
└── report/
```

The original PDFs, extracted full-text documents, temporary generation cache and private `.env` are excluded. The supplied catalogue and response evidence should be shared only as permitted by the course and source-document conditions.

## Setup and reproduction

### 1. Install dependencies

```powershell
git clone https://github.com/LihiniK/literature-explorer-evaluation.git
cd literature-explorer-evaluation
conda create -n rag_evaluation python=3.11.16 -y
conda activate rag_evaluation
python -m pip install -r requirements.txt
```

The original experiments used Ragas 0.2.15. The requirements file records the local environment; platform-specific packages may require adjustment on another operating system.

### 2. Reproduce the analysis without API access

With the submitted evaluation results and processed dataset present, run:

```powershell
python -m src.results_analysis
```

If the script requires `JUDGE_LLM_MODEL`, copy `.env.example` to `.env` first; actual credentials are not required for offline analysis. This regenerates the figures and consolidated analysis workbook from saved results.

### 3. Configure API access for new experiments

```powershell
Copy-Item .env.example .env
```

Set `RAG_BASE_URL`, `RAG_API_KEY`, `JUDGE_BASE_URL` and `JUDGE_API_KEY` using authorized course credentials. Keep `.env` private. Lehmus AI requires the university network or VPN. The availability of the original evaluation models may change after the course; alternative judges should be documented rather than treated as directly equivalent.

### 4. Prepare source documents (only if rebuilding the dataset)

Obtain the original paper archive from the assignment instructions, extract it to `data/papers/`, and place the supplied Excel catalogue in `data/`.

```powershell
python -m src.literature_loader
python -m src.pdf_processor
python -m src.generate_testset
```

The generator refuses to overwrite an existing test dataset. Archive the existing JSONL and Excel copies before intentionally regenerating. A fixed seed controls document sampling, but LLM generation is not fully deterministic. Use the submitted frozen dataset for comparison with the reported results.

### 5. Run quality and system evaluations (optional)

The following commands require authorized API access and consume requests. Prefer the submitted cached results for reproducing the report. Use a separate working copy for new experiments to avoid overwriting the reported results. Set the historical request allowance to reflect actual untracked calls; the original run used ten before the direct error tests.

```powershell
python -m src.data_collection --previous-requests 10
python -m src.ragas_evaluation
python -m src.document_coverage --previous-requests 10
python -m src.system_evaluation
python -m src.error_handling
python -m src.judge_reliability
python -m src.results_analysis
```

The recovery module was used in the original experiment to correct a Ragas result-column naming mismatch and recalculate only missing Factual Correctness scores. It is not necessary for a successful run of the corrected evaluation module. Do not repeatedly run direct malformed-request tests or bypass the course request limits.

## Main result files

| File or directory | Contents |
|---|---|
| [`data/test_dataset.jsonl`](data/test_dataset.jsonl) | Frozen evaluation questions, references and evidence |
| [`data/test_dataset.xlsx`](data/test_dataset.xlsx) | Excel version of the test set |
| [`data/raw_responses/`](data/raw_responses/) | Recorded API responses and request metadata |
| [`data/processed/evaluation_dataset.jsonl`](data/processed/evaluation_dataset.jsonl) | Collected answers and retrieved contexts |
| [`results/metrics/`](results/metrics/) | Question-level Ragas scores and summaries |
| [`results/system_tests/`](results/system_tests/) | Discoverability, robustness, error handling and judge repeatability |
| [`results/figures/`](results/figures/) | Six figures in PNG and PDF formats |
| [`results/analysis/final_evaluation_analysis.xlsx`](results/analysis/final_evaluation_analysis.xlsx) | Consolidated experimental results |
| [`results/analysis/failure_cases.csv`](results/analysis/failure_cases.csv) | 14 cases flagged by exploratory diagnostic criteria |
| `report/` | Short assignment report, when added |

## Limitations

- The test set is small and category-aware rather than statistically representative. Only two comparative and three unsupported questions were included.
- Questions and references were generated and verified using the same LLM family as the main judge. Quotation matching does not guarantee scientific correctness or complete references.
- PDF extraction and fuzzy catalogue matching may introduce errors. Eleven eligible documents did not meet the catalogue matching threshold.
- LLM-based scores are not human ground truth. Repeatability does not establish judge validity, and individual scores can vary.
- Document discoverability does not establish complete indexing. Filename matching may penalize retrieval of equivalent duplicate papers.
- The API was tested under a small controlled workload, without stress testing or access to server logs. Only three of five planned malformed-input tests were executed.
- The query-variant tests use instruction prefixes rather than full semantic paraphrases.

## Conclusion

LiteratureExplorer demonstrated fast responses, stable document retrieval, strong title-based discoverability and appropriate abstention on the three unsupported questions. However, reference-answer agreement was comparatively weak, and both tested comparative questions lacked one required source. The system appears useful for literature exploration, but its answers should be checked against the original papers, especially for complex scientific synthesis. Multi-document retrieval, relevance ranking, answer completeness and API validation are priorities for improvement.

## Use of AI tools

ChatGPT was used to assist with evaluation planning, Python implementation, troubleshooting, interpretation of results and drafting documentation. Lehmus AI was used for automated question and reference generation, semantic verification and LLM-based evaluation. The numerical results reported here are from the executed experiments, not invented or estimated by ChatGPT (except the explicitly stated historical request allowance). The author should review the code, results and this disclosure before submission.

## References and resources

- AI Engineering, Assignment 2 instructions and supplied scientific literature catalogue, University of Oulu (2026).
- Es, S. et al. (2024). [RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217).
- [Ragas documentation, v0.2.15](https://docs.ragas.io/en/v0.2.15/).
- [Ragas source repository](https://github.com/explodinggradients/ragas).

---

Academic coursework repository. The original papers and third-party material remain subject to their respective rights and conditions. API access credentials are not distributed with this project.
