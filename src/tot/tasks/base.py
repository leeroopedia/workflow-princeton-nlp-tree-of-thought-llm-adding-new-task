"""
Abstract base class for all Tree of Thoughts tasks.

Every new task must subclass `Task` and implement the required methods.
The base class defines the interface that the BFS search algorithm and
the run loop depend on.
"""

import os
from abc import ABC, abstractmethod

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data")


class Task(ABC):
    """
    Base class for ToT benchmark tasks.

    Subclasses must implement:
        - __init__: Load data, set self.steps and self.stops
        - __len__: Return dataset size
        - get_input(idx): Return the input string for problem at index idx
        - test_output(idx, output): Validate a candidate solution

    Subclasses must also implement prompt wrap methods depending on the
    chosen generation/evaluation strategy:

    For propose + value strategy:
        - propose_prompt_wrap(x, y)
        - value_prompt_wrap(x, y)
        - value_outputs_unwrap(x, y, outputs)

    For sample + vote strategy:
        - standard_prompt_wrap(x, y)
        - cot_prompt_wrap(x, y)
        - vote_prompt_wrap(x, ys)
        - vote_outputs_unwrap(outputs, n_candidates)

    Attributes:
        data: The loaded dataset.
        steps: Number of BFS depth levels (reasoning steps).
        stops: List of stop token strings per step, or [None] * steps.
        value_cache: Cache dict for value evaluations (if using value strategy).
    """

    def __init__(self) -> None:
        self.data = []
        self.steps: int = 1
        self.stops: list = [None]
        self.value_cache: dict = {}

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of problem instances in the dataset."""
        ...

    @abstractmethod
    def get_input(self, idx: int) -> str:
        """Return the input string for problem at index idx."""
        ...

    @abstractmethod
    def test_output(self, idx: int, output: str) -> dict:
        """
        Validate a candidate solution.

        Args:
            idx: Problem index for ground truth lookup.
            output: Candidate solution string.

        Returns:
            Dict with at least key 'r' containing a reward score
            (0 or 1 for binary tasks, or a float for graded tasks).
        """
        ...

    def standard_prompt_wrap(self, x: str, y: str = "") -> str:
        """Format input for IO baseline prompting."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement standard_prompt_wrap. "
            "This is required for sample-based generation and naive baselines."
        )

    def cot_prompt_wrap(self, x: str, y: str = "") -> str:
        """Format input for Chain-of-Thought baseline prompting."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement cot_prompt_wrap. "
            "This is required for CoT baselines."
        )

    def propose_prompt_wrap(self, x: str, y: str = "") -> str:
        """Format input for propose-based generation (enumerating next steps)."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement propose_prompt_wrap. "
            "This is required for propose-based generation."
        )

    def value_prompt_wrap(self, x: str, y: str) -> str:
        """Format input for value-based evaluation (independent scoring)."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement value_prompt_wrap. "
            "This is required for value-based evaluation."
        )

    def value_outputs_unwrap(self, x: str, y: str, value_outputs: list) -> float:
        """Parse value evaluation outputs into a numeric score."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement value_outputs_unwrap. "
            "This is required for value-based evaluation."
        )

    def vote_prompt_wrap(self, x: str, ys: list) -> str:
        """Format input for vote-based evaluation (comparative ranking)."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement vote_prompt_wrap. "
            "This is required for vote-based evaluation."
        )

    def vote_outputs_unwrap(self, vote_outputs: list, n_candidates: int) -> list:
        """Parse vote evaluation outputs into a list of vote counts."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement vote_outputs_unwrap. "
            "This is required for vote-based evaluation."
        )
