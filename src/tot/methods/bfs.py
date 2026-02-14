"""
Breadth-First Search (BFS) method for Tree of Thoughts.

This module implements the core search algorithm that orchestrates:
1. Generation: produce candidate next-thoughts (via propose or sample)
2. Evaluation: score candidates (via value or vote)
3. Selection: keep the best candidates for the next level (via greedy or sample)

It also provides naive_solve() for running IO/CoT baselines without tree search.
"""

import itertools
import logging
from argparse import Namespace
from functools import partial
from typing import Optional

import numpy as np

from tot.models import gpt
from tot.tasks.base import Task

logger = logging.getLogger(__name__)


def get_value(
    task: Task,
    x: str,
    y: str,
    n_evaluate_sample: int,
    cache_value: bool = True,
) -> float:
    """Evaluate a single candidate using value-based scoring."""
    value_prompt = task.value_prompt_wrap(x, y)
    if cache_value and value_prompt in task.value_cache:
        return task.value_cache[value_prompt]
    value_outputs = gpt(value_prompt, n=n_evaluate_sample, stop=None)
    value = task.value_outputs_unwrap(x, y, value_outputs)
    if cache_value:
        task.value_cache[value_prompt] = value
    return value


def get_values(
    task: Task,
    x: str,
    ys: list[str],
    n_evaluate_sample: int,
    cache_value: bool = True,
) -> list[float]:
    """Evaluate all candidates using value-based scoring."""
    values = []
    local_value_cache: dict[str, float] = {}
    for y in ys:
        if y in local_value_cache:
            value = 0
        else:
            value = get_value(task, x, y, n_evaluate_sample, cache_value=cache_value)
            local_value_cache[y] = value
        values.append(value)
    return values


def get_votes(
    task: Task,
    x: str,
    ys: list[str],
    n_evaluate_sample: int,
) -> list[int]:
    """Evaluate candidates using vote-based comparative ranking."""
    vote_prompt = task.vote_prompt_wrap(x, ys)
    vote_outputs = gpt(vote_prompt, n=n_evaluate_sample, stop=None)
    values = task.vote_outputs_unwrap(vote_outputs, len(ys))
    return values


def get_proposals(task: Task, x: str, y: str) -> list[str]:
    """Generate next-step candidates using propose-based enumeration."""
    propose_prompt = task.propose_prompt_wrap(x, y)
    proposals = gpt(propose_prompt, n=1, stop=None)[0].split("\n")
    return [y + _ + "\n" for _ in proposals]


def get_samples(
    task: Task,
    x: str,
    y: str,
    n_generate_sample: int,
    prompt_sample: str,
    stop: Optional[list[str]],
) -> list[str]:
    """Generate next-step candidates using sample-based independent generation."""
    if prompt_sample == "standard":
        prompt = task.standard_prompt_wrap(x, y)
    elif prompt_sample == "cot":
        prompt = task.cot_prompt_wrap(x, y)
    else:
        raise ValueError(f"prompt_sample '{prompt_sample}' not recognized")
    samples = gpt(prompt, n=n_generate_sample, stop=stop)
    return [y + s for s in samples]


def solve(
    args: Namespace,
    task: Task,
    idx: int,
    to_print: bool = True,
) -> tuple[list[str], dict]:
    """
    Run Tree of Thoughts BFS search on a single problem instance.

    Args:
        args: Experiment configuration namespace.
        task: Instantiated task object.
        idx: Problem index.
        to_print: Whether to print intermediate results.

    Returns:
        Tuple of (final_candidates, info_dict).
    """
    global gpt
    gpt = partial(gpt, model=args.backend, temperature=args.temperature)

    x = task.get_input(idx)
    ys = [""]  # start with empty partial solution
    infos = []

    for step in range(task.steps):
        # Generation
        if args.method_generate == "sample":
            new_ys = [
                get_samples(task, x, y, args.n_generate_sample,
                            prompt_sample=args.prompt_sample, stop=task.stops[step])
                for y in ys
            ]
        elif args.method_generate == "propose":
            new_ys = [get_proposals(task, x, y) for y in ys]
        else:
            raise ValueError(f"Unknown method_generate: {args.method_generate}")
        new_ys = list(itertools.chain(*new_ys))
        ids = list(range(len(new_ys)))

        # Evaluation
        if args.method_evaluate == "vote":
            values = get_votes(task, x, new_ys, args.n_evaluate_sample)
        elif args.method_evaluate == "value":
            values = get_values(task, x, new_ys, args.n_evaluate_sample)
        else:
            raise ValueError(f"Unknown method_evaluate: {args.method_evaluate}")

        # Selection
        if args.method_select == "sample":
            ps = np.array(values) / sum(values)
            select_ids = np.random.choice(ids, size=args.n_select_sample, p=ps).tolist()
        elif args.method_select == "greedy":
            select_ids = sorted(ids, key=lambda x: values[x], reverse=True)[
                : args.n_select_sample
            ]
        else:
            raise ValueError(f"Unknown method_select: {args.method_select}")
        select_new_ys = [new_ys[sid] for sid in select_ids]

        if to_print:
            sorted_new_ys, sorted_values = zip(
                *sorted(zip(new_ys, values), key=lambda x: x[1], reverse=True)
            )
            logger.info(
                f"Step {step}: {len(new_ys)} candidates -> {len(select_new_ys)} selected"
            )

        infos.append({
            "step": step,
            "x": x,
            "ys": ys,
            "new_ys": new_ys,
            "values": values,
            "select_new_ys": select_new_ys,
        })
        ys = select_new_ys

    if to_print:
        logger.info(f"Final candidates: {ys}")
    return ys, {"steps": infos}


def naive_solve(
    args: Namespace,
    task: Task,
    idx: int,
    to_print: bool = True,
) -> tuple[list[str], dict]:
    """
    Run naive IO or CoT baseline (no tree search) on a single problem instance.

    Args:
        args: Experiment configuration namespace.
        task: Instantiated task object.
        idx: Problem index.
        to_print: Whether to print results.

    Returns:
        Tuple of (candidate_solutions, empty_info_dict).
    """
    global gpt
    gpt = partial(gpt, model=args.backend, temperature=args.temperature)

    x = task.get_input(idx)
    ys = get_samples(task, x, "", args.n_generate_sample, args.prompt_sample, stop=None)
    return ys, {}
