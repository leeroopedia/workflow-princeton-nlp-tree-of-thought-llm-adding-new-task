"""
Number Sorting task implementation (propose + value strategy).

This is a complete example of adding a new task to the ToT framework.
It demonstrates all 7 steps of the "Adding a New Task" workflow:
1. Design Task Interface - chose propose + value strategy
2. Prepare Task Data - text file with number lists
3. Implement Task Subclass - this file
4. Create Prompt Templates - sorting.py in prompts/
5. Register Task in Factory - added to tasks/__init__.py
6. Create Experiment Scripts - scripts/sorting/*.sh
7. Validate with Test Run - run with small index range

Input (x):   A string of 5 space-separated numbers, e.g. "9 3 7 1 5"
Output (y):  A trajectory of swap steps ending with sorted numbers
Reward (r):  0 or 1, depending on whether the final output is correctly sorted
"""

import os
import logging

from tot.tasks.base import Task, DATA_PATH
from tot.prompts.sorting import (
    standard_prompt,
    cot_prompt,
    propose_prompt,
    value_prompt,
    value_last_step_prompt,
)

logger = logging.getLogger(__name__)


def get_current_arrangement(y: str) -> str:
    """
    Extract the current number arrangement from the last line of a partial solution.

    Looks for patterns like "Swap X and Y: 1 2 3 4 5 (unsorted: ...)"
    and extracts the arrangement after the colon.
    """
    if not y.strip():
        return ""
    last_line = y.strip().split("\n")[-1]
    if ":" in last_line and "(" in last_line:
        # Extract arrangement between ":" and "("
        arrangement = last_line.split(":")[1].split("(")[0].strip()
        return arrangement
    # If it's just numbers, return as-is
    return last_line.strip()


class SortingTask(Task):
    """
    Number Sorting: sort 5 numbers in ascending order using swaps.

    Strategy: propose + value
        - propose: enumerate possible swaps of adjacent or non-adjacent elements
        - value: evaluate how close the current arrangement is to sorted

    This task uses 3 BFS steps, since at most ~3 swaps are needed for 5 elements
    in most cases.
    """

    def __init__(self, file: str = "sorting_100.txt") -> None:
        """
        Load sorting problems from a text file.

        Args:
            file: Filename in the data/sorting/ directory.
                  Each line contains space-separated numbers.
        """
        super().__init__()
        path = os.path.join(DATA_PATH, "sorting", file)
        with open(path) as f:
            self.data = [line.strip() for line in f if line.strip()]
        self.value_cache: dict = {}
        self.steps = 3
        self.stops = ["\n"] * 3

    def __len__(self) -> int:
        return len(self.data)

    def get_input(self, idx: int) -> str:
        return self.data[idx]

    def test_output(self, idx: int, output: str) -> dict:
        """
        Check if the final line of the output contains the correctly sorted numbers.

        Args:
            idx: Problem index for ground truth lookup.
            output: Candidate solution string.

        Returns:
            Dict with 'r' key: 1 if correctly sorted, 0 otherwise.
        """
        # Extract the answer from the last line
        last_line = output.strip().split("\n")[-1]
        # Remove "Answer: " prefix if present
        answer = last_line.lower().replace("answer:", "").strip()

        # Parse numbers from the answer
        try:
            answer_numbers = [int(x) for x in answer.split()]
        except ValueError:
            return {"r": 0}

        # Parse numbers from the original problem
        try:
            original_numbers = [int(x) for x in self.data[idx].split()]
        except ValueError:
            return {"r": 0}

        # Check: same numbers, in sorted order
        if sorted(answer_numbers) != sorted(original_numbers):
            return {"r": 0}
        if answer_numbers != sorted(original_numbers):
            return {"r": 0}

        return {"r": 1}

    @staticmethod
    def standard_prompt_wrap(x: str, y: str = "") -> str:
        """Format input for IO baseline prompting."""
        return standard_prompt.format(input=x) + y

    @staticmethod
    def cot_prompt_wrap(x: str, y: str = "") -> str:
        """Format input for Chain-of-Thought baseline prompting."""
        return cot_prompt.format(input=x) + y

    @staticmethod
    def propose_prompt_wrap(x: str, y: str = "") -> str:
        """Format input for propose-based generation (enumerating possible swaps)."""
        current = get_current_arrangement(y) if y.strip() else x
        if not current:
            current = x
        # Check if already sorted
        try:
            nums = [int(n) for n in current.split()]
            if nums == sorted(nums):
                # Already sorted, use cot_prompt for final answer
                return cot_prompt.format(input=x) + "Steps:" + y
        except ValueError:
            pass
        return propose_prompt.format(input=current)

    @staticmethod
    def value_prompt_wrap(x: str, y: str) -> str:
        """Format input for value-based evaluation."""
        last_line = y.strip().split("\n")[-1]
        # Check if this is a final answer step
        if "answer" in last_line.lower():
            ans = last_line.lower().replace("answer:", "").strip()
            return value_last_step_prompt.format(input=x, answer=ans)
        # Otherwise evaluate the current arrangement
        current = get_current_arrangement(y) if y.strip() else x
        if not current:
            current = x
        return value_prompt.format(input=current)

    @staticmethod
    def value_outputs_unwrap(x: str, y: str, value_outputs: list) -> float:
        """
        Parse value evaluation outputs into a numeric score.

        Maps LLM judgements to scores:
            - "sure": 20 (high confidence, close to sorted)
            - "likely": 1 (moderate confidence)
            - "impossible": 0.001 (very unlikely to lead to solution)
        """
        value_names = [output.split("\n")[-1].strip().lower() for output in value_outputs]
        value_map = {"impossible": 0.001, "likely": 1, "sure": 20}
        value = sum(v * value_names.count(name) for name, v in value_map.items())
        return value
