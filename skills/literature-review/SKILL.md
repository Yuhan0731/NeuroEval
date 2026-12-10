---
name: literature-review
description: Retrieve and synthesize neuroscience reference material, compare scientific mechanisms, and answer evidence-based knowledge questions.
---

# Literature Review Skill

## When to use

Use this skill when the user requests scientific background,
reference-based explanations, or comparisons of biological mechanisms.

## Workflow

1. Identify the central scientific question.

2. Formulate a focused search query.

3. Use search_knowledge to retrieve relevant reference chunks.

4. Evaluate whether the retrieved material answers the question.
   - If necessary, reformulate the query and retrieve again.
   - Do not interpret similarity scores as evidence quality.

5. Synthesize the relevant scientific information.
   - Cite the retrieved chunk IDs.
   - Separate established facts from hypotheses.
   - Do not invent literature references.

6. Identify gaps in the available evidence.
   - If the knowledge base is insufficient, state that limitation.

## Final report

Provide an evidence-based explanation with source identifiers
and limitations.

Do not claim to have conducted a comprehensive literature review
using only the local teaching knowledge base.
