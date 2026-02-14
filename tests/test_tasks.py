"""Tests for task implementations (no API calls required)."""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tot.tasks import get_task, AVAILABLE_TASKS
from tot.tasks.sorting import SortingTask


def test_available_tasks():
    """Verify that all listed tasks can be instantiated."""
    for task_name in AVAILABLE_TASKS:
        task = get_task(task_name)
        assert len(task) > 0, f"Task '{task_name}' has no data"
        assert task.steps >= 1, f"Task '{task_name}' has invalid steps"
        assert len(task.stops) == task.steps, f"Task '{task_name}' stops/steps mismatch"


def test_sorting_task_basics():
    """Test SortingTask data loading and basic interface."""
    task = SortingTask()
    assert len(task) == 50
    assert task.steps == 3
    assert task.stops == ["\n"] * 3

    # Check first input
    first_input = task.get_input(0)
    assert len(first_input.split()) == 5, "Expected 5 numbers per input"


def test_sorting_task_test_output_correct():
    """Test that correct sorted output is accepted."""
    task = SortingTask()
    # First problem: "9 3 7 1 5" -> sorted is "1 3 5 7 9"
    result = task.test_output(0, "Answer: 1 3 5 7 9")
    assert result["r"] == 1


def test_sorting_task_test_output_wrong():
    """Test that incorrect output is rejected."""
    task = SortingTask()
    # Wrong order
    result = task.test_output(0, "Answer: 9 7 5 3 1")
    assert result["r"] == 0


def test_sorting_task_test_output_missing_numbers():
    """Test that output with missing/extra numbers is rejected."""
    task = SortingTask()
    result = task.test_output(0, "Answer: 1 3 5 7")
    assert result["r"] == 0


def test_sorting_task_prompt_wraps():
    """Test that prompt wrap methods return non-empty strings."""
    task = SortingTask()
    x = task.get_input(0)

    standard = task.standard_prompt_wrap(x)
    assert len(standard) > 0
    assert x in standard

    cot = task.cot_prompt_wrap(x)
    assert len(cot) > 0
    assert x in cot

    propose = task.propose_prompt_wrap(x)
    assert len(propose) > 0


def test_sorting_value_outputs_unwrap():
    """Test value output parsing."""
    task = SortingTask()
    # Simulate LLM outputs
    outputs_sure = ["Only one swap needed.\nsure", "Almost sorted.\nsure"]
    value = task.value_outputs_unwrap("", "", outputs_sure)
    assert value == 40  # 20 * 2

    outputs_impossible = ["Completely reversed.\nimpossible"]
    value = task.value_outputs_unwrap("", "", outputs_impossible)
    assert value == 0.001


def test_get_task_invalid_name():
    """Test that requesting an unknown task raises ValueError."""
    try:
        get_task("nonexistent_task")
        assert False, "Expected ValueError"
    except ValueError as e:
        assert "nonexistent_task" in str(e)


if __name__ == "__main__":
    test_available_tasks()
    test_sorting_task_basics()
    test_sorting_task_test_output_correct()
    test_sorting_task_test_output_wrong()
    test_sorting_task_test_output_missing_numbers()
    test_sorting_task_prompt_wraps()
    test_sorting_value_outputs_unwrap()
    test_get_task_invalid_name()
    print("All tests passed!")
