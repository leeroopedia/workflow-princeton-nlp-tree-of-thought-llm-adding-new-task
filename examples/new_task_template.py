"""
Template for adding a new task to the Tree of Thoughts framework.

Copy this file to src/tot/tasks/{your_task_name}.py and implement all methods.
See the Sorting task (src/tot/tasks/sorting.py) for a complete example.

WORKFLOW STEPS:
1. Copy this template to src/tot/tasks/{task_name}.py
2. Create prompt templates in src/tot/prompts/{task_name}.py
3. Place your data file in src/tot/data/{task_name}/
4. Register the task in src/tot/tasks/__init__.py
5. Add the task name to AVAILABLE_TASKS in src/tot/tasks/__init__.py
6. Create experiment scripts in scripts/{task_name}/
7. Run a test: python scripts/run_experiment.py --task {task_name} --task_start_index 0 --task_end_index 1
"""

import os
import logging

from tot.tasks.base import Task, DATA_PATH

# Import your prompt templates:
# from tot.prompts.{task_name} import (
#     standard_prompt,
#     cot_prompt,
#     propose_prompt,      # if using propose strategy
#     value_prompt,         # if using value strategy
#     value_last_step_prompt,  # if using value strategy
# )

logger = logging.getLogger(__name__)


class NewTask(Task):
    """
    {Task description}

    Strategy: {propose/sample} + {value/vote}

    Input (x):   {description of input format}
    Output (y):  {description of expected output}
    Reward (r):  {0/1 or a float score}
    """

    def __init__(self, file: str = "your_data_file.txt") -> None:
        """
        Load task data.

        Args:
            file: Data filename in src/tot/data/{task_name}/.
        """
        super().__init__()
        path = os.path.join(DATA_PATH, "your_task_name", file)

        # Load your data. Examples:
        # self.data = list(pd.read_csv(path)['column_name'])  # CSV
        # self.data = json.load(open(path))                    # JSON
        # self.data = open(path).readlines()                   # Text
        self.data = [line.strip() for line in open(path) if line.strip()]

        self.value_cache: dict = {}

        # Number of BFS depth levels (reasoning steps)
        self.steps = 3

        # Stop tokens per step (use ['\n'] * steps for line-by-line generation)
        self.stops = ["\n"] * self.steps

    def __len__(self) -> int:
        return len(self.data)

    def get_input(self, idx: int) -> str:
        return self.data[idx]

    def test_output(self, idx: int, output: str) -> dict:
        """
        Validate whether the output is correct.

        MUST return a dict with at least key 'r':
        - Binary tasks: {'r': 0} or {'r': 1}
        - Graded tasks: {'r': float_score}
        """
        # TODO: Implement your validation logic
        # Example: check if output matches expected answer
        raise NotImplementedError("Implement test_output for your task")

    # --- Prompt wrap methods ---
    # Implement the methods needed for your chosen strategy.
    # At minimum, implement standard_prompt_wrap and cot_prompt_wrap for baselines.

    @staticmethod
    def standard_prompt_wrap(x: str, y: str = "") -> str:
        """Format input for IO baseline."""
        raise NotImplementedError("Implement standard_prompt_wrap")
        # return standard_prompt.format(input=x) + y

    @staticmethod
    def cot_prompt_wrap(x: str, y: str = "") -> str:
        """Format input for CoT baseline."""
        raise NotImplementedError("Implement cot_prompt_wrap")
        # return cot_prompt.format(input=x) + y

    # --- For propose + value strategy ---

    @staticmethod
    def propose_prompt_wrap(x: str, y: str = "") -> str:
        """Format input for propose-based generation."""
        raise NotImplementedError("Implement propose_prompt_wrap")
        # current_state = extract_current_state(y) if y else x
        # return propose_prompt.format(input=current_state)

    @staticmethod
    def value_prompt_wrap(x: str, y: str) -> str:
        """Format input for value-based evaluation."""
        raise NotImplementedError("Implement value_prompt_wrap")
        # return value_prompt.format(input=current_state)

    @staticmethod
    def value_outputs_unwrap(x: str, y: str, value_outputs: list) -> float:
        """Parse value outputs into a numeric score."""
        raise NotImplementedError("Implement value_outputs_unwrap")
        # value_names = [o.split('\n')[-1].strip().lower() for o in value_outputs]
        # value_map = {'impossible': 0.001, 'likely': 1, 'sure': 20}
        # return sum(v * value_names.count(n) for n, v in value_map.items())

    # --- For sample + vote strategy (uncomment if using) ---

    # @staticmethod
    # def vote_prompt_wrap(x: str, ys: list) -> str:
    #     """Format input for vote-based evaluation."""
    #     prompt = vote_prompt
    #     for i, y in enumerate(ys, 1):
    #         prompt += f'Choice {i}:\n{y}\n'
    #     return prompt

    # @staticmethod
    # def vote_outputs_unwrap(vote_outputs: list, n_candidates: int) -> list:
    #     """Parse vote outputs into a list of vote counts."""
    #     vote_results = [0] * n_candidates
    #     for vote_output in vote_outputs:
    #         pattern = r".*best choice is .*(\d+).*"
    #         match = re.match(pattern, vote_output, re.DOTALL)
    #         if match:
    #             vote = int(match.groups()[0]) - 1
    #             if vote in range(n_candidates):
    #                 vote_results[vote] += 1
    #     return vote_results
