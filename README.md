# NeuroEval

### A Modular Evaluation Framework for Tool-Augmented Neuroscience AI Agents

NeuroEval is a Python-based research prototype for
building, benchmarking, and diagnosing scientific
AI agents.

The framework integrates large language models,
Model Context Protocol (MCP), deterministic
scientific tools, retrieval-augmented generation
(RAG), and procedural skills within a modular
evaluation pipeline.

Rather than focusing exclusively on answer quality,
NeuroEval evaluates scientific agents across
numerical accuracy, execution behavior, evidence
grounding, inference cost, latency, and evaluator
reliability.

**Version:** v0.1.0  
**Status:** Research prototype

[Technical Report](reports/technical_report.md) |
[Benchmark Tasks](benchmark/tasks.json) |
[Experimental Figures](reports/figures/)


## Highlights

- Configurable multi-model LLM agent architecture.
- MCP-based scientific tool execution.
- Deterministic LTP analysis and statistical testing.
- Embedding-based neuroscience knowledge retrieval.
- Dynamically loaded procedural skills.
- Structured scientific reports and execution traces.
- Deterministic and LLM-based evaluation metrics.
- Controlled component ablation and model comparisons.
- Token-based inference cost and latency analysis.
- Component-level failure diagnostics and judge assessment.


## Key Findings

| Experiment | Observed result |
|---|---|
| Controlled numerical analysis | Numeric accuracy increased from 77.8–81.9% to 100% with scientific tools |
| P-value calculation | Accuracy increased from 0–40% to 100% with tools |
| Cost efficiency | Cost per fully correct numerical task decreased by 16.4–18.9% |
| Model selection | Nano with tools achieved 93.1% lower estimated cost per correct numerical task than GPT-5.4 without tools |
| Query decomposition | Reference evidence coverage increased from 33.3% to 100% under a matched two-query retrieval budget |
| Judge repeatability | Fixed-answer faithfulness evaluations exhibited SDs of 15.3–18.6 percentage points |

These findings are descriptive results from a
small-scale neuroscience benchmark and supplementary
diagnostic experiments. They do not establish
general model rankings or statistical significance.

Cost estimates use recorded candidate-model token
usage and standard API rates, excluding cache
discounts, embedding costs, and judge inference costs.


## System Architecture

![NeuroEval Architecture](reports/figures/fig1_architecture.png)

The configurable agent receives a scientific task,
selects available tools, and iteratively processes
tool execution results before producing a structured
scientific report.

The benchmark runner records candidate reports,
execution trajectories, token usage, and latency.

Deterministic evaluators and LLM-based judges assess
complementary aspects of scientific performance.


## Scientific Tools

| Tool | Function |
|---|---|
| `analyze_ltp` | Calculate group-level LTP statistics |
| `perform_t_test` | Perform statistical hypothesis testing |
| `list_datasets` | Discover available experimental datasets |
| `search_knowledge` | Retrieve relevant neuroscience knowledge |
| `load_skill` | Load task-specific workflow instructions |

Scientific calculations are executed using
deterministic Python functions rather than relying
on the language model to generate numerical results.


## Agent Configurations

| Configuration | Tools | RAG | Skills |
|---|---|---|---|
| `llm_only` | No | No | No |
| `tools_only` | Yes | No | No |
| `tools_rag` | Yes | Yes | No |
| `tools_rag_skills` | Yes | Yes | Yes |

Supported candidate models evaluated in this project:

- GPT-5.4-nano
- GPT-5.4-mini
- GPT-5.4

The agent architecture and evaluation pipeline
support configurable model selection.


## Benchmark Design

The core benchmark contains 12 tasks covering:

- Numerical analysis of LTP datasets.
- Statistical hypothesis testing.
- Scientific interpretation and reasoning.
- Knowledge retrieval and evidence grounding.
- Multi-dataset analysis and dataset discovery.
- Responsible handling of insufficient information.

Reference annotations include numerical ground truth,
scientific evaluation criteria, expected tool calls,
and relevant knowledge chunks.

A supplementary six-task numerical benchmark
controls raw data availability across tool-enabled
and tool-disabled conditions.


## Evaluation Metrics

| Metric | Evaluation method |
|---|---|
| Numeric accuracy | Deterministic reference comparison |
| Scientific rubric | Criterion-based LLM judge |
| Trajectory coverage | Expected tool-call matching |
| Tool-selection F1 | Deterministic tool-set comparison |
| Evidence coverage | Retrieved-reference overlap |
| Faithfulness | Claim-level LLM evidence assessment |
| Citation validity | Explicit citation ID validation |
| Efficiency | Token usage, estimated cost, and latency |


## Experimental Results

### 1. Component Ablation

![Component Ablation](reports/figures/fig2_ablation.png)

Four incremental agent configurations were evaluated
using GPT-5.4-mini over three complete benchmark
runs per configuration, yielding 144 task runs.

Scientific tools and RAG improved task performance.
Adding skills increased token consumption and
inference cost without improving the primary
accuracy metrics in the current benchmark.


### 2. Controlled Numerical Analysis

![Raw Data Control](reports/figures/fig3_raw_data.png)

Identical raw experimental data were supplied to
all three models with and without scientific tools.

All models produced numerical errors without tools,
particularly when calculating p-values.

With scientific tools enabled, all evaluated
numerical tasks received full scores.

Tool augmentation increased the cost per attempt
but reduced the estimated cost per fully correct
numerical task.


### 3. Model Performance and Efficiency

![Model Efficiency](reports/figures/fig4_efficiency.png)

Smaller tool-augmented models achieved the same
numerical, scientific rubric, and trajectory scores
as the larger model in the evaluated full-agent runs,
while using substantially lower estimated inference
costs.


### 4. Failure Analysis and Judge Calibration

![Failure Diagnostics](reports/figures/fig5_diagnostics.png)

Component-level diagnostic experiments identified:

- Retrieval failures associated with broad queries.
- Numerical errors despite direct raw data access.
- Variability in repeated LLM faithfulness judgments.
- Inferred evidence attribution incorrectly treated
  as explicit citation extraction.

A matched-budget retrieval experiment demonstrated
improved reference evidence coverage using manually
decomposed queries for a known failure case.


## Installation

Clone this repository and enter the project directory.

Create and activate a Python virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The command-line examples below assume a macOS
or Linux environment.

For API-based experiments, create a local
environment configuration:

```bash
cp .env.example .env
```

Add your OpenAI API key to `.env`:

```text
OPENAI_API_KEY=your_api_key_here
```

Never commit real API credentials.


## Quick Start

### Reproduce the Report Figures

The published figures can be regenerated without
API access using archived experiment summaries:

```bash
python src/visualize_results.py
```

Generated figures are saved to `reports/figures/`.


### Run an Individual Benchmark Task

```bash
python src/benchmark_runner.py \
    --task NE003 \
    -m gpt-5.4-mini \
    -c tools_only
```

### Run a Complete Numerical-Tool Benchmark

```bash
python src/benchmark_runner.py \
    -m gpt-5.4-mini \
    -c tools_only
```

This evaluates the complete benchmark under the
tools-only configuration.


### Run a Retrieval-Augmented Benchmark

First, build the local knowledge base vector index:

```bash
python src/build_index.py
```

Then run the retrieval-augmented benchmark:

```bash
python src/benchmark_runner.py \
    -m gpt-5.4-mini \
    -c tools_rag
```

The vector index is saved to `outputs/vector_index.json`.
Index construction requires OpenAI API access.


### Run Component Ablation

```bash
python src/ablation_experiment.py \
    -m gpt-5.4-mini \
    --repeats 3 \
    --seed 42
```

### Run the Raw Data Control Experiment

```bash
python src/raw_data_experiment.py \
    --models gpt-5.4-nano gpt-5.4-mini gpt-5.4 \
    --repeats 1
```

API-based experiments generate usage charges.
The raw data control and component ablation
experiments perform multiple model requests.


## Main Entry Points

| Script | Purpose |
|---|---|
| `src/mcp_agent.py` | Configurable MCP-based agent |
| `src/benchmark_runner.py` | Benchmark execution |
| `src/ablation_experiment.py` | Component ablation |
| `src/raw_data_experiment.py` | Controlled numerical analysis |
| `src/experiment_summary.py` | Experiment aggregation |
| `src/efficiency_analysis.py` | Cost and latency analysis |
| `src/failure_analysis.py` | Numerical and citation diagnostics |
| `src/retrieval_diagnostics.py` | Retrieval strategy comparison |
| `src/judge_calibration.py` | Frozen-answer judge assessment |
| `src/visualize_results.py` | Reproducible report figures |


## Reproducibility

The published figures are generated directly from
archived experiment summaries in `reports/data/`.

These snapshots support figure-level reproduction.

Full experimental reproduction requires API access,
the specified language models, the original
benchmark definitions, and the local knowledge index.

Exact model outputs and latency may vary across runs.


## Limitations

NeuroEval currently uses a small benchmark of
12 tasks and two underlying LTP datasets.

Several metrics exhibit ceiling effects.
Multi-model and raw-data comparisons use one
complete run per condition.

LLM-based evaluation has not undergone large-scale
independent expert validation.

The retrieval optimization experiment was performed
on a known failure case using manually designed
queries.

See the [Technical Report](reports/technical_report.md)
for the complete methodology, results, discussion,
and limitations.


## Future Development

- Expand benchmark tasks and dataset diversity.
- Add borderline statistical significance cases.
- Implement adaptive model and capability routing.
- Evaluate automatic query decomposition.
- Separate claim extraction from claim verification.
- Improve deterministic citation validation.
- Develop independent expert-annotated evaluation sets.


## Author

Yuhan Nong

PhD Candidate in Biomedical Engineering,
Columbia University

Research interests: neuroscience, quantitative
modeling, scientific AI agents, and AI evaluation.

NeuroEval was developed as an independent learning
and research project with AI-assisted development.

It is intended for research and educational use,
not clinical decision-making.
