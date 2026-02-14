#!/usr/bin/env python3
"""
Main entry point for running Tree of Thoughts experiments.

Usage:
    # Run ToT BFS on sorting task
    python scripts/run_experiment.py --task sorting --method_generate propose --method_evaluate value

    # Run naive IO baseline
    python scripts/run_experiment.py --task sorting --naive_run --prompt_sample standard

    # Run with custom config
    python scripts/run_experiment.py --task sorting --config config/default.yaml

    # See all options
    python scripts/run_experiment.py --help
"""

import os
import sys
import json
import argparse
import logging

# Add project root to path so we can import from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tot.tasks import get_task, AVAILABLE_TASKS
from tot.methods.bfs import solve, naive_solve
from tot.models import gpt_usage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run(args: argparse.Namespace) -> None:
    """Execute the experiment loop: solve problems, validate, log results."""
    task = get_task(args.task)
    logs: list[dict] = []
    cnt_avg, cnt_any = 0.0, 0

    # Determine log file path
    if args.naive_run:
        file = (
            f"./logs/{args.task}/{args.backend}_{args.temperature}"
            f"_naive_{args.prompt_sample}_sample_{args.n_generate_sample}"
            f"_start{args.task_start_index}_end{args.task_end_index}.json"
        )
    else:
        file = (
            f"./logs/{args.task}/{args.backend}_{args.temperature}"
            f"_{args.method_generate}{args.n_generate_sample}"
            f"_{args.method_evaluate}{args.n_evaluate_sample}"
            f"_{args.method_select}{args.n_select_sample}"
            f"_start{args.task_start_index}_end{args.task_end_index}.json"
        )
    os.makedirs(os.path.dirname(file), exist_ok=True)

    logger.info(f"Running task '{args.task}' on indices [{args.task_start_index}, {args.task_end_index})")
    logger.info(f"Results will be saved to: {file}")

    for i in range(args.task_start_index, args.task_end_index):
        # Solve
        if args.naive_run:
            ys, info = naive_solve(args, task, i)
        else:
            ys, info = solve(args, task, i)

        # Validate and log
        infos = [task.test_output(i, y) for y in ys]
        info.update({
            "idx": i,
            "ys": ys,
            "infos": infos,
            "usage_so_far": gpt_usage(args.backend),
        })
        logs.append(info)
        with open(file, "w") as f:
            json.dump(logs, f, indent=4)

        # Track metrics
        accs = [info_item["r"] for info_item in infos]
        cnt_avg += sum(accs) / len(accs)
        cnt_any += int(any(accs))
        logger.info(
            f"Problem {i}: sum(accs)={sum(accs):.2f}, "
            f"cnt_avg={cnt_avg:.2f}, cnt_any={cnt_any}"
        )

    n = args.task_end_index - args.task_start_index
    if n > 0:
        logger.info(f"Average accuracy: {cnt_avg / n:.4f}")
        logger.info(f"Any-correct accuracy: {cnt_any / n:.4f}")
    logger.info(f"Token usage: {gpt_usage(args.backend)}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the experiment."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # LLM settings
    parser.add_argument(
        "--backend",
        type=str,
        choices=["gpt-4", "gpt-3.5-turbo", "gpt-4o", "gpt-4o-mini"],
        default="gpt-4o",
        help="OpenAI model to use (default: gpt-4o)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )

    # Task settings
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=AVAILABLE_TASKS,
        help="Task to run",
    )
    parser.add_argument(
        "--task_start_index",
        type=int,
        default=0,
        help="Start index in the dataset (default: 0)",
    )
    parser.add_argument(
        "--task_end_index",
        type=int,
        default=10,
        help="End index in the dataset (default: 10)",
    )

    # Baseline mode
    parser.add_argument(
        "--naive_run",
        action="store_true",
        help="Run IO/CoT baseline instead of ToT BFS",
    )
    parser.add_argument(
        "--prompt_sample",
        type=str,
        choices=["standard", "cot"],
        default="standard",
        help="Prompt type for baselines (default: standard)",
    )

    # ToT BFS settings
    parser.add_argument(
        "--method_generate",
        type=str,
        choices=["sample", "propose"],
        default="propose",
        help="Generation method (default: propose)",
    )
    parser.add_argument(
        "--method_evaluate",
        type=str,
        choices=["value", "vote"],
        default="value",
        help="Evaluation method (default: value)",
    )
    parser.add_argument(
        "--method_select",
        type=str,
        choices=["sample", "greedy"],
        default="greedy",
        help="Selection method (default: greedy)",
    )
    parser.add_argument(
        "--n_generate_sample",
        type=int,
        default=1,
        help="Number of generation samples (default: 1)",
    )
    parser.add_argument(
        "--n_evaluate_sample",
        type=int,
        default=3,
        help="Number of evaluation samples (default: 3)",
    )
    parser.add_argument(
        "--n_select_sample",
        type=int,
        default=5,
        help="Number of candidates to keep per step (default: 5)",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logger.info(f"Configuration: {args}")
    run(args)
