---
name: scientific-analysis
description: Analyze neuroscience experimental datasets, choose statistical tests, and produce scientifically rigorous interpretations.
---

# Scientific Analysis Skill

## When to use

Use this skill when the user requests experimental data analysis,
statistical testing, or interpretation of quantitative results.

## Workflow

1. Identify the requested dataset.
   - If the dataset is unspecified, use list_datasets.
   - Never invent experimental data.

2. Inspect descriptive statistics.
   - Use analyze_ltp to obtain group means, mean difference,
     and sample sizes.

3. Determine whether significance testing is required.
   - Do not perform unnecessary statistical tests.
   - For independent groups, prefer Welch's t-test unless
     equal population variances are justified.
   - Use perform_t_test when appropriate.

4. Interpret the statistical results.
   - Distinguish percentage points from relative percent change.
   - Never interpret a p-value as the probability that the
     null hypothesis is true.
   - Do not equate statistical significance with biological importance.
   - Do not interpret a non-significant result as proof of no effect.

5. Retrieve supporting scientific knowledge when needed.
   - Use search_knowledge.
   - Cite relevant retrieved chunk IDs.
   - Do not invent references.

6. Report limitations.
   - Consider sample size, statistical assumptions, and experimental design.
   - Distinguish exploratory from confirmatory analysis.
   - Enhanced LTP alone does not establish improved behavioral memory.

## Final report

Provide a concise summary, statistical conclusion, limitations,
and scientifically justified conclusion.

Clearly distinguish calculated results from scientific interpretation.
