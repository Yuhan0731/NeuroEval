# NeuroEval: A Modular Evaluation Framework for Tool-Augmented Neuroscience AI Agents

**Technical Report | December 2026**

Author: Yuhan Nong

## Abstract

Large language models (LLMs) offer opportunities for
automating scientific reasoning and data analysis.
However, their numerical reliability, evidence grounding,
and computational efficiency remain important concerns.

NeuroEval is a modular evaluation framework developed
to systematically assess tool-augmented neuroscience
AI agents across numerical accuracy, scientific reasoning,
tool execution, retrieval quality, faithfulness, latency,
and inference cost.

Using a 12-task neuroscience benchmark, we conducted
multi-model comparisons, component ablation studies,
controlled numerical analysis experiments, and
evaluator reliability assessments.

When identical raw experimental data were supplied,
deterministic scientific tools increased numerical
accuracy from 77.8–81.9% to 100% across three LLMs.
Tool augmentation also reduced the estimated cost per
fully correct numerical task by 16.4–18.9%.

Retrieval augmentation improved scientific rubric
scores, whereas adding workflow skills increased
computational overhead without improving the primary
task accuracy metrics in the current benchmark.

Diagnostic experiments identified incomplete retrieval,
citation misattribution, and substantial variability
in LLM-based faithfulness evaluation.

These findings illustrate the importance of evaluating
scientific AI agents at both the system and component
levels, while accounting for computational efficiency
and evaluator reliability.


## 1. Introduction

Scientific AI agents must integrate domain knowledge,
numerical computation, external information retrieval,
and evidence-based interpretation.

Although LLMs can generate plausible scientific
explanations, their outputs may contain numerical errors,
unsupported claims, and inaccurate citations.

Agent architectures incorporating deterministic tools,
retrieval-augmented generation (RAG), and procedural
skills may address these limitations. However, additional
components can also increase inference costs, introduce
unnecessary execution steps, and complicate evaluation.

NeuroEval was developed as a small-scale experimental
framework for investigating these trade-offs in
neuroscience-oriented tasks.

The project addresses four research questions:

1. How do scientific tools, retrieval, and skills
   affect agent performance?

2. Do deterministic tools improve numerical accuracy
   when raw data availability is controlled?

3. Can smaller tool-augmented models achieve comparable
   performance at lower computational cost?

4. What failure modes arise in retrieval and
   LLM-based evaluation?


## 2. System Architecture

NeuroEval consists of a configurable LLM agent,
an MCP-based tool interface, a local neuroscience
knowledge base, procedural skills, and a modular
evaluation pipeline.

The agent iteratively selects tools, receives execution
results, and generates structured scientific reports.

Scientific tools perform dataset discovery, LTP
analysis, and statistical hypothesis testing using
deterministic Python functions.

The retrieval system uses embedding-based similarity
search to retrieve relevant knowledge chunks.

Procedural skills provide task-specific workflow
guidance.

The benchmark runner records structured answers,
tool execution traces, token usage, latency, and
evaluation results.

![Figure 1](figures/fig1_architecture.png)

**Figure 1. NeuroEval system architecture.**
The configurable agent accesses scientific tools,
knowledge retrieval, and procedural skills through
an MCP-based interface. Structured reports and execution
records are evaluated using deterministic evaluators
and LLM-based judges.


## 3. Evaluation Methodology

### 3.1 Benchmark Design

The benchmark contains 12 neuroscience-oriented tasks
covering numerical analysis, statistical interpretation,
scientific reasoning, evidence retrieval, dataset
discovery, and responsible handling of insufficient
information.

The tasks use two small LTP datasets and a local
knowledge base covering neuroscience and statistics.

Ground-truth numerical results were established using
deterministic statistical computations. Scientific
rubrics, expected tool calls, and relevant evidence
chunks were manually specified.

### 3.2 Evaluation Metrics

Evaluation was performed using complementary metrics:

- Numerical accuracy: field-level agreement with
  numerical ground truth under predefined tolerances.

- Scientific rubric: criterion-based evaluation of
  scientific interpretation and reasoning.

- Trajectory coverage: successful execution of
  expected tool calls.

- Tool-selection F1: agreement between observed and
  expected tool selections.

- Evidence coverage: fraction of reference evidence
  retrieved by the agent.

- Faithfulness: fraction of extracted scientific
  claims judged to be supported by retrieved evidence.

- Citation evaluation: explicit citation validity
  and evidence support.

- Computational efficiency: token consumption,
  estimated inference cost, and execution latency.

Metrics were evaluated only for tasks to which they
were applicable. Missing outputs and unsuccessful
evaluations were distinguished from incorrect answers.

### 3.3 Component Ablation

Four incremental agent configurations were compared:

A. LLM-only

B. LLM + scientific tools

C. LLM + scientific tools + RAG

D. LLM + scientific tools + RAG + skills

GPT-5.4-mini was used as the candidate model.
Each configuration was evaluated over three complete
benchmark runs, with randomized configuration order
within each repeat.

This experiment comprised 144 task runs.

### 3.4 Multi-model Comparison

GPT-5.4-nano, GPT-5.4-mini, and GPT-5.4 were evaluated
under LLM-only and full-agent configurations.

The benchmark tasks, tool implementations, and
evaluation criteria were held constant.

GPT-5.4-mini was retained as the evaluation model.

Each model/configuration condition was represented
by one complete benchmark run.

### 3.5 Raw Data Control

To distinguish data access from numerical computation,
a supplementary six-task benchmark was constructed.

The raw experimental data were embedded directly in
the user prompt under both experimental conditions:

- Raw data without tools.
- Identical raw data with scientific tools available.

All three candidate models were evaluated, yielding
36 task runs.

The supplementary benchmark retained the original
numerical reference values while excluding retrieval
and dataset discovery requirements where appropriate.

Additional p-value diagnostics quantified numerical
errors using relative error and absolute log10 error.

P-value accuracy was assessed using a relative
tolerance of 5% and an absolute tolerance of 1e-6.

### 3.6 Cost and Latency

Candidate inference costs were estimated using recorded
input and output token counts and standard model-specific
API rates.

Historical cost estimates excluded cache discounts,
embedding costs, and evaluator inference costs.

Cost per fully correct numerical task was calculated
as the estimated candidate inference cost of all
numerical task attempts divided by the number of
fully correct numerical tasks.

Agent latency was distinguished from end-to-end
benchmark latency, which additionally includes
evaluation and other processing overhead.

### 3.7 Failure Analysis and Judge Assessment

A retrieval failure involving task NE010 was examined
using one broad query, two broad queries, and two
manually decomposed queries.

The two-query conditions used the same retrieval
budget of three chunks per query.

Judge repeatability was assessed using two frozen
candidate reports and their original retrieved
evidence. Each report was independently evaluated
three times by each judge.

Four manually labeled anchor cases were additionally
used to test basic faithfulness classification and
explicit citation extraction.


## 4. Results

### 4.1 Component Ablation

![Figure 2](figures/fig2_ablation.png)

**Figure 2. Component ablation and computational
efficiency.**
(a) Numerical, scientific rubric, and trajectory scores.
(b) Evidence coverage and faithfulness.
(c) Estimated candidate inference cost.
(d) Mean and 95th-percentile agent latency.
Performance values in panels a and b represent
mean ± SD across three complete benchmark runs
per configuration.

Adding scientific tools increased numerical accuracy
from 0% to 100% and improved the mean scientific rubric
score from 59.4% to 84.7%.

The numerical baseline lacked access to the underlying
datasets; therefore, this comparison reflects
end-to-end task completion rather than isolated
computational ability.

Adding RAG increased the scientific rubric score to
100%, trajectory coverage to 100%, and reference
evidence coverage to 88.9%.

The estimated candidate inference cost increased from
$2.37 to $2.73 per 1,000 tasks, with a modest increase
in mean agent latency.

Adding skills did not improve numerical accuracy,
scientific rubric scores, trajectory coverage, or
evidence coverage in the current benchmark.

However, skills increased token consumption by 90.7%,
estimated inference cost by 56.5%, and mean latency
by 24.1%.

Observed mean faithfulness decreased from 82.2%
to 68.3%. This difference should be interpreted
cautiously given the judge variability identified
in subsequent diagnostic experiments.


### 4.2 Deterministic Tools Improve Numerical Reliability

![Figure 3](figures/fig3_raw_data.png)

**Figure 3. Controlled numerical analysis.**
(a) Numerical task accuracy with and without tools.
(b) P-value accuracy.
(c) Mean absolute log10 p-value error.
(d) Estimated cost normalized to 1,000 fully
correct numerical tasks.

Without access to calculation tools, the three
models achieved numerical accuracy scores of
77.8%, 77.8%, and 81.9%, respectively.

All three models achieved 100% numerical accuracy
when deterministic scientific tools were available.

The fully correct numerical task rate increased
from 50% to 100% for each model.

P-value-specific analysis revealed substantially
larger differences than the aggregate numerical
scores.

Without tools, p-value accuracy was 0% for Nano,
20% for Mini, and 40% for GPT-5.4.

All three models achieved 100% p-value accuracy
with tools.

For Nano, the largest observed relative p-value
error exceeded 3,000%.

Despite these numerical errors, all three models
correctly classified statistical significance in
the two datasets examined.

The datasets were not close to the predefined
significance threshold, limiting the ability to
evaluate the effect of numerical errors on
borderline statistical decisions.

Tool augmentation increased the estimated cost
per attempted task but reduced the cost per fully
correct task by 16.4–18.9%.

In this controlled setting, Nano with scientific
tools achieved higher numerical accuracy and a
93.1% lower estimated cost per correct task than
GPT-5.4 without tools.


### 4.3 Model Performance and Inference Efficiency

![Figure 4](figures/fig4_efficiency.png)

**Figure 4. Multi-model performance and efficiency.**
(a) Full-agent performance across three models.
(b) Estimated inference cost under LLM-only and
full-agent configurations.
(c) Mean and P95 full-agent latency.
(d) Observed cost–faithfulness trade-off.

All three tool-augmented models achieved 100%
numerical, scientific rubric, and trajectory scores
in their respective full-agent benchmark runs.

Estimated candidate inference costs were $1.01,
$4.13, and $15.59 per 1,000 tasks for Nano, Mini,
and GPT-5.4, respectively.

Mean agent latencies were 4.96, 5.05, and 10.56
seconds, respectively.

Mini achieved the highest observed faithfulness
score in this comparison.

However, single-run model comparisons and variability
in the faithfulness evaluator preclude definitive
model rankings based on these scores.

The results suggest that smaller tool-augmented
models may offer substantial efficiency advantages
for narrowly defined scientific tasks.


### 4.4 Retrieval and Evaluator Failure Modes

![Figure 5](figures/fig5_diagnostics.png)

**Figure 5. Component-level failure diagnostics.**
(a) Reference evidence coverage under three retrieval
strategies.
(b) Repeated faithfulness scores for two fixed
candidate reports; points represent individual
evaluations and diamonds indicate mean ± SD.
(c) Variation in extracted claim counts.
(d) Faithfulness and citation extraction accuracy
across four manually labeled anchor cases.

For task NE010, one broad query retrieved only one
of three reference evidence chunks.

Adding a second broad query produced the same set
of retrieved chunks.

Under the matched two-query retrieval budget,
manually decomposed queries retrieved all three
reference evidence chunks, increasing coverage
from 33.3% to 100%.

This exploratory experiment suggests that query
formulation contributed to the observed retrieval
failure.

Frozen-answer judge evaluations identified substantial
variability in faithfulness scores, with standard
deviations of 15.3 and 18.6 percentage points across
the two candidate reports.

The number of extracted claims also varied across
repeated evaluations of identical reports.

Scientific rubric scores remained at 100% across
these six repeated evaluations.

Anchor testing produced correct faithfulness
classifications in all four cases but correct
citation extraction in only three cases.

Specifically, the judge attributed an explicit
citation to an answer that contained no citation.

This finding reproduced the citation inconsistency
observed in an earlier agent evaluation and
demonstrates the need to distinguish semantic
evidence support from explicit citation extraction.


## 5. Discussion

### 5.1 Deterministic Computation in Scientific Agents

The controlled numerical experiment demonstrates
that tool augmentation provides benefits beyond
external data access.

Even when raw measurements were directly supplied,
LLMs generated inaccurate statistical values.

Deterministic scientific tools eliminated the
observed numerical errors while reducing the
estimated cost per fully correct numerical task.

These findings support separating language-based
reasoning and workflow orchestration from numerical
computation in scientific AI systems.

### 5.2 Architecture Should Be Task-dependent

Additional agent components did not consistently
improve performance.

Scientific tools and retrieval provided measurable
benefits in the current benchmark, whereas skills
increased computational overhead without improving
the primary task accuracy metrics.

A potential future direction is adaptive routing,
in which models activate computational tools,
retrieval, or procedural skills according to task
requirements.

Such routing strategies would require independent
evaluation of routing accuracy and overhead.

### 5.3 Evaluation Systems Require Evaluation

The observed variation in faithfulness scores
highlights a limitation of single-stage LLM judges.

Future evaluators could separate claim extraction
from evidence verification, allowing the extracted
claim set to be fixed during verification experiments.

Explicit citation extraction could be performed
deterministically, while LLM judges assess the
semantic relationship between scientific claims
and cited evidence.

These changes could improve interpretability and
reduce evaluation errors, but their effectiveness
would require validation on independent cases.


## 6. Limitations

First, NeuroEval contains only 12 benchmark tasks
and two small experimental datasets. The current
results cannot establish general performance
across neuroscience or scientific computing.

Second, several metrics exhibited ceiling effects,
limiting the ability to distinguish stronger
agent configurations.

Third, the ablation experiment used three repeated
benchmark runs, while the multi-model and raw-data
experiments used one run per condition.

The results are descriptive rather than
statistical significance claims.

Fourth, repeated tasks and p-value observations
share underlying datasets and should not be treated
as independent samples.

Fifth, the incremental ablation design does not
estimate all possible interactions among tools,
retrieval, and skills.

Sixth, scientific rubric and faithfulness scores
depend on LLM judges. The limited repeatability
and anchor experiments do not constitute full
expert validation.

Seventh, tool-selection F1 may penalize useful
additional tool calls when those calls are absent
from the reference trajectories.

Eighth, cost estimates are based on candidate
input/output token usage and standard API rates,
rather than actual billed amounts.

Finally, query decomposition was manually designed
for a known retrieval failure. Its generalizability
and end-to-end effects remain untested.


## 7. Conclusion

NeuroEval provides a modular framework for
evaluating tool-augmented scientific AI agents
across task accuracy, execution behavior,
evidence grounding, and computational efficiency.

The current experiments demonstrate the value
of deterministic scientific computation under
controlled data-access conditions and illustrate
the potential efficiency advantages of smaller
tool-augmented language models.

Component-level diagnostics further reveal the
importance of evaluating retrieval strategies
and the reliability of LLM-based evaluators.

Future development will focus on larger benchmark
datasets, adaptive agent routing, more robust
retrieval strategies, and independently validated
evaluation methods.


## 8. Reproducibility

The figures in this report were generated from
archived experiment summaries stored in
`reports/data/`.

To regenerate all figures, run the following command
from the repository root:

```bash
python src/visualize_results.py
```

Figure generation requires NumPy, pandas, and
Matplotlib, but does not require API access.

The archived data support reproduction of the
reported figures. Reproduction of the complete
experimental pipeline additionally requires access
to the specified language models and embedding
services.

Exact LLM outputs and execution latency may vary
across repeated experiments because of model
generation variability and infrastructure changes.