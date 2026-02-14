"""
Task factory for the Tree of Thoughts framework.

To register a new task:
1. Create your task class in src/tot/tasks/{task_name}.py
2. Add an elif branch below mapping the task name to your class
3. Add the task name to AVAILABLE_TASKS
4. Add the task name to the --task choices in scripts/run_experiment.py
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tot.tasks.base import Task

AVAILABLE_TASKS = ["game24", "sorting"]


def get_task(name: str) -> "Task":
    """
    Instantiate and return a task by name.

    Args:
        name: Task identifier string.

    Returns:
        An instance of the requested Task subclass.

    Raises:
        ValueError: If the task name is not recognized.
    """
    if name == "game24":
        from tot.tasks.game24 import Game24Task
        return Game24Task()
    elif name == "sorting":
        from tot.tasks.sorting import SortingTask
        return SortingTask()
    else:
        raise ValueError(
            f"Unknown task '{name}'. Available tasks: {AVAILABLE_TASKS}. "
            f"See the README for instructions on adding a new task."
        )
