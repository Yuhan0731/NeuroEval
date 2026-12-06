# NeuroEval

Benchmarking AI agents on neuroscience data analysis and scientific reasoning.

## Overview

NeuroEval is a Python-based project exploring how large language models can integrate with deterministic scientific tools to analyze and interpret neuroscience experimental data.

The project focuses on scientific accuracy, statistical reasoning, reproducibility, and evaluation of AI-generated conclusions.

## Current Features

- CSV-based experimental data input
- Reusable LTP analysis functions
- Experimental data validation
- OpenAI LLM API integration
- Automated scientific interpretation
- Structured JSON output
- Token usage and latency tracking
- Command-line interface

## Installation

Clone the repository and create the Conda environment:

```bash
conda env create -f environment.yml
conda activate neuroeval
```

Create a local `.env` file based on `.env.example` and configure your OpenAI API key.

## Usage

Run the scientific analysis workflow:

```bash
python src/scientific_workflow.py data/ltp_sample.csv
```

Results are saved as JSON files in the `outputs/` directory.

## Development Roadmap

- [x] Week 1: Python development and LLM fundamentals
- [ ] Week 2: Tool calling and AI agent development
- [ ] Week 3: Scientific benchmarking and evaluation
- [ ] Week 4: Model comparison and project integration

## Data

The current experimental datasets are synthetic and intended for educational and benchmarking purposes.
