# Adding a New Task to Tree of Thoughts

> A step-by-step framework for extending the Tree of Thoughts (ToT) LLM reasoning system with custom benchmark tasks.

## Overview

### What is this?

This repository provides a structured workflow for adding new reasoning tasks to the [Tree of Thoughts](https://github.com/princeton-nlp/tree-of-thought-llm) framework. It includes the core ToT framework (BFS search, LLM interface, task base class) along with a complete working example of adding a new task from scratch.

### Why use this?

The original ToT framework ships with three built-in tasks (Game of 24, Creative Writing, Mini Crosswords), but researchers often need to evaluate ToT on their own domains. Adding a new task requires implementing several interconnected pieces — a task class, prompt templates, data loading, factory registration, and experiment scripts. This repository makes that process repeatable by providing:

- A documented 7-step workflow
- An abstract base class with clear interface contracts
- A complete example task (Number Sorting) built from scratch
- Copy-paste templates for both task and prompt files
- Pre-configured experiment scripts

### When to use this?

Use this workflow when you have a reasoning or generation task that you want to evaluate using Tree of Thoughts search. Your task should have:

- Clearly defined inputs and outputs
- A way to validate correctness (binary or graded)
- A natural decomposition into intermediate reasoning steps

**Example use cases:**
- Evaluating ToT on a new mathematical reasoning problem
- Adding a planning or scheduling task to the framework
- Benchmarking ToT on a domain-specific puzzle (e.g., logic grids, code generation)
- Comparing ToT BFS against IO/CoT baselines on your custom dataset

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (for running experiments)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-princeton-nlp-tree-of-thought-llm-adding-new-task.git
cd workflow-princeton-nlp-tree-of-thought-llm-adding-new-task
pip install -r requirements.txt
```

### Run the Example Task

```bash
# Set your OpenAI API key
export OPENAI_API_KEY="your-key-here"

# Run ToT BFS on the Sorting task (first 5 problems)
python scripts/run_experiment.py \
    --task sorting \
    --task_start_index 0 \
    --task_end_index 5 \
    --method_generate propose \
    --method_evaluate value \
    --method_select greedy \
    --n_evaluate_sample 3 \
    --n_select_sample 5

# Run IO baseline for comparison
python scripts/run_experiment.py \
    --task sorting \
    --task_start_index 0 \
    --task_end_index 5 \
    --naive_run \
    --prompt_sample standard \
    --n_generate_sample 10
```

### Run Tests (no API key needed)

```bash
python tests/test_tasks.py
```

---

## Project Structure

```
workflow-princeton-nlp-tree-of-thought-llm-adding-new-task/
├── README.md
├── requirements.txt
├── pyproject.toml
├── config/
│   └── default.yaml              # Default experiment parameters
├── src/
│   └── tot/
│       ├── __init__.py
│       ├── models.py             # OpenAI API wrapper with retry and usage tracking
│       ├── tasks/
│       │   ├── __init__.py       # Task factory — register new tasks here
│       │   ├── base.py           # Abstract Task base class (the interface contract)
│       │   ├── game24.py         # Reference: Game of 24 (propose + value)
│       │   └── sorting.py        # Example: Number Sorting (propose + value)
│       ├── prompts/
│       │   ├── __init__.py
│       │   ├── game24.py         # Reference: Game of 24 prompt templates
│       │   └── sorting.py        # Example: Sorting prompt templates
│       ├── methods/
│       │   ├── __init__.py
│       │   └── bfs.py            # BFS search algorithm (solve + naive_solve)
│       └── data/
│           ├── 24/
│           │   └── 24.csv        # Game of 24 dataset (sample)
│           └── sorting/
│               └── sorting_100.txt  # Sorting dataset (50 problems)
├── scripts/
│   ├── run_experiment.py         # Main CLI entry point
│   └── sorting/
│       ├── bfs.sh                # ToT BFS experiment
│       ├── standard_sampling.sh  # IO baseline
│       └── cot_sampling.sh       # CoT baseline
├── examples/
│   ├── new_task_template.py      # Copy-paste template for a new task class
│   └── new_prompts_template.py   # Copy-paste template for prompt files
└── tests/
    └── test_tasks.py             # Unit tests (no API calls)
```

**Why this structure?** The repository mirrors the original ToT framework layout (`src/tot/` with `tasks/`, `prompts/`, `methods/`, `data/`) so that concepts transfer directly. The `examples/` directory provides starter templates, and `scripts/` contains both the main entry point and per-task experiment configurations. This makes it clear where each piece goes when adding a new task.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--task` | Task name (must be registered in factory) | *required* |
| `--backend` | OpenAI model (`gpt-4`, `gpt-4o`, `gpt-4o-mini`, `gpt-3.5-turbo`) | `gpt-4o` |
| `--temperature` | Sampling temperature | `0.7` |
| `--task_start_index` | First problem index to run | `0` |
| `--task_end_index` | Last problem index (exclusive) | `10` |
| `--naive_run` | Run IO/CoT baseline (no tree search) | `false` |
| `--prompt_sample` | Prompt type for baselines (`standard` or `cot`) | `standard` |
| `--method_generate` | Generation method (`propose` or `sample`) | `propose` |
| `--method_evaluate` | Evaluation method (`value` or `vote`) | `value` |
| `--method_select` | Selection method (`greedy` or `sample`) | `greedy` |
| `--n_generate_sample` | Number of generation samples | `1` |
| `--n_evaluate_sample` | Number of evaluation samples | `3` |
| `--n_select_sample` | Number of candidates to keep per step | `5` |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | **Required.** Your OpenAI API key |
| `OPENAI_API_BASE` | Optional. Custom API base URL (for Azure or proxies) |

---

## Adding a New Task: Step-by-Step Guide

This is the core workflow. Follow these 7 steps to add your own task.

### Step 1: Design the Task Interface

Decide on your task's characteristics:

| Decision | Options | Guidance |
|----------|---------|----------|
| **Generation strategy** | `propose` or `sample` | Use `propose` when next steps can be enumerated (e.g., math operations). Use `sample` when outputs are open-ended (e.g., creative writing). |
| **Evaluation strategy** | `value` or `vote` | Use `value` when candidates can be scored independently. Use `vote` when candidates need comparative ranking. |
| **Number of steps** | Integer | Match the natural reasoning depth of your task. |
| **Stop tokens** | List of strings or `None` | Use `['\n'] * steps` for line-by-line generation. |

### Step 2: Prepare Task Data

Place your data file in `src/tot/data/{task_name}/`:

```
src/tot/data/my_task/
└── my_data.txt    # or .csv or .json
```

Supported formats:
- **Text file**: One problem per line (used by Sorting)
- **CSV**: Tabular data (used by Game of 24)
- **JSON**: Structured data (used by Crosswords in original repo)

### Step 3: Implement the Task Subclass

Copy the template and implement all methods:

```bash
cp examples/new_task_template.py src/tot/tasks/my_task.py
```

Required methods:

| Method | Purpose |
|--------|---------|
| `__init__(file)` | Load data, set `self.steps`, `self.stops` |
| `__len__()` | Return dataset size |
| `get_input(idx)` | Return input string for problem `idx` |
| `test_output(idx, output)` | Validate solution, return `{'r': score}` |
| `standard_prompt_wrap(x, y)` | Format for IO baseline |
| `cot_prompt_wrap(x, y)` | Format for CoT baseline |

Plus strategy-specific methods (see `src/tot/tasks/base.py` for the full interface).

### Step 4: Create Prompt Templates

Copy the template and fill in few-shot examples:

```bash
cp examples/new_prompts_template.py src/tot/prompts/my_task.py
```

Prompt quality is the single biggest factor in task performance. Invest time in crafting clear, representative examples.

### Step 5: Register the Task

**In `src/tot/tasks/__init__.py`:**

```python
AVAILABLE_TASKS = ["game24", "sorting", "my_task"]  # Add your task name

def get_task(name: str) -> "Task":
    # ... existing branches ...
    elif name == "my_task":
        from tot.tasks.my_task import MyTask
        return MyTask()
```

### Step 6: Create Experiment Scripts

Create shell scripts in `scripts/{task_name}/`:

```bash
mkdir scripts/my_task
```

Create at least three scripts:
- `bfs.sh` — ToT BFS experiment
- `standard_sampling.sh` — IO baseline
- `cot_sampling.sh` — CoT baseline

See `scripts/sorting/` for reference.

### Step 7: Validate with a Test Run

```bash
# Test with a small range to minimize API cost
python scripts/run_experiment.py \
    --task my_task \
    --task_start_index 0 \
    --task_end_index 1 \
    --method_generate propose \
    --method_evaluate value

# Check the log file
cat logs/my_task/*.json
```

Verify:
- Prompts are well-formed (check the log for prompt content)
- LLM outputs are parsed correctly
- `test_output()` correctly identifies valid and invalid solutions
- JSON logs have proper structure

---

## Strategy Reference

### propose + value (Game of 24, Sorting)

```
For each BFS step:
  1. propose_prompt_wrap(x, y)  →  LLM enumerates possible next steps
  2. value_prompt_wrap(x, y)    →  LLM scores each candidate independently
  3. Greedy selection keeps top-k candidates
```

Works well when the space of next steps is enumerable and intermediate states can be evaluated in isolation.

### sample + vote (Creative Writing)

```
For each BFS step:
  1. standard/cot_prompt_wrap(x, y)  →  LLM generates n independent samples
  2. vote_prompt_wrap(x, ys)         →  LLM compares candidates and votes
  3. Selection based on vote counts
```

Works well when outputs are open-ended and quality is best assessed comparatively.

---

## Development

### Running Tests

```bash
python tests/test_tasks.py
```

Tests verify task loading, input/output validation, and prompt formatting without requiring API calls.

### Adding Tests for a New Task

Add test functions to `tests/test_tasks.py` following the pattern of the existing sorting task tests. At minimum, test:
- Data loading (`__len__`, `get_input`)
- Correct output validation (`test_output` returns `{'r': 1}`)
- Incorrect output rejection (`test_output` returns `{'r': 0}`)
- Prompt wrap methods return non-empty strings

---

## References

- [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601) — Yao et al., 2023
- [Original ToT Repository](https://github.com/princeton-nlp/tree-of-thought-llm) — Princeton NLP

---

## License

MIT License. See the [original repository](https://github.com/princeton-nlp/tree-of-thought-llm) for the upstream license.
