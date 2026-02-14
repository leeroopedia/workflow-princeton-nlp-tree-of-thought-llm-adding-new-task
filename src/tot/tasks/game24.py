"""
Game of 24 task implementation (propose + value strategy).

This is a reference implementation showing the propose + value pattern.
Use this as a template when creating a new task that benefits from
enumerating possible next steps and evaluating intermediate states.

Input (x):   A string of 4 numbers, e.g. "1 2 3 4"
Output (y):  A trajectory of 3 arithmetic steps reaching 24
Reward (r):  0 or 1, depending on whether the final expression equals 24
"""

import os
import re

import pandas as pd
import sympy

from tot.tasks.base import Task, DATA_PATH
from tot.prompts.game24 import (
    standard_prompt,
    cot_prompt,
    propose_prompt,
    value_prompt,
    value_last_step_prompt,
)


def get_current_numbers(y: str) -> str:
    """Extract the remaining numbers from the last line of a partial solution."""
    last_line = y.strip().split("\n")[-1]
    return last_line.split("left: ")[-1].split(")")[0]


class Game24Task(Task):
    """
    Game of 24: combine 4 numbers with arithmetic to make 24.

    Strategy: propose + value
        - propose: enumerate possible arithmetic operations on remaining numbers
        - value: evaluate whether remaining numbers can reach 24 (sure/likely/impossible)

    This task uses 4 BFS steps (one per arithmetic operation, plus a final answer step).
    """

    def __init__(self, file: str = "24.csv") -> None:
        super().__init__()
        path = os.path.join(DATA_PATH, "24", file)
        self.data = list(pd.read_csv(path)["Puzzles"])
        self.value_cache: dict = {}
        self.steps = 4
        self.stops = ["\n"] * 4

    def __len__(self) -> int:
        return len(self.data)

    def get_input(self, idx: int) -> str:
        return self.data[idx]

    def test_output(self, idx: int, output: str) -> dict:
        expression = (
            output.strip().split("\n")[-1].lower().replace("answer: ", "").split("=")[0]
        )
        numbers = re.findall(r"\d+", expression)
        problem_numbers = re.findall(r"\d+", self.data[idx])
        if sorted(numbers) != sorted(problem_numbers):
            return {"r": 0}
        try:
            return {"r": int(sympy.simplify(expression) == 24)}
        except Exception:
            return {"r": 0}

    @staticmethod
    def standard_prompt_wrap(x: str, y: str = "") -> str:
        return standard_prompt.format(input=x) + y

    @staticmethod
    def cot_prompt_wrap(x: str, y: str = "") -> str:
        return cot_prompt.format(input=x) + y

    @staticmethod
    def propose_prompt_wrap(x: str, y: str = "") -> str:
        current_numbers = get_current_numbers(y if y else x)
        if current_numbers == "24":
            prompt = cot_prompt.format(input=x) + "Steps:" + y
        else:
            prompt = propose_prompt.format(input=current_numbers)
        return prompt

    @staticmethod
    def value_prompt_wrap(x: str, y: str) -> str:
        last_line = y.strip().split("\n")[-1]
        if "left: " not in last_line:
            ans = last_line.lower().replace("answer: ", "")
            return value_last_step_prompt.format(input=x, answer=ans)
        current_numbers = get_current_numbers(y)
        return value_prompt.format(input=current_numbers)

    @staticmethod
    def value_outputs_unwrap(x: str, y: str, value_outputs: list) -> float:
        if len(y.strip().split("\n")) == 4 and "answer" not in y.lower():
            return 0
        value_names = [_.split("\n")[-1] for _ in value_outputs]
        value_map = {"impossible": 0.001, "likely": 1, "sure": 20}
        value = sum(v * value_names.count(name) for name, v in value_map.items())
        return value
