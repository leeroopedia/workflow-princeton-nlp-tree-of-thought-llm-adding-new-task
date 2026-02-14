"""
Prompt templates for the Sorting task.

This is an example of creating prompt templates for a new task.
The Sorting task asks the LLM to sort a list of 5 numbers in ascending order,
performing one swap at a time.

Templates included:
- standard_prompt: Direct IO baseline (3-shot)
- cot_prompt: Chain-of-Thought with step-by-step swaps (3-shot)
- propose_prompt: Enumerate possible swaps at each step (1-shot)
- value_prompt: Evaluate if current arrangement is close to sorted (few-shot)
- value_last_step_prompt: Verify if final arrangement is correctly sorted (3-shot)
"""

# 3-shot direct IO prompt
standard_prompt = """Sort the following numbers in ascending order.
Input: 5 2 8 1 4
Answer: 1 2 4 5 8
Input: 9 3 7 6 1
Answer: 1 3 6 7 9
Input: 4 8 2 6 0
Answer: 0 2 4 6 8
Input: {input}
"""

# 3-shot chain-of-thought prompt
cot_prompt = """Sort the following numbers in ascending order by performing swaps one at a time. Show each swap step.
Input: 5 2 8 1 4
Steps:
Swap 5 and 1: 1 2 8 5 4 (unsorted: 8 5 4)
Swap 8 and 4: 1 2 4 5 8 (unsorted: none)
Answer: 1 2 4 5 8
Input: 9 3 7 6 1
Steps:
Swap 9 and 1: 1 3 7 6 9 (unsorted: 7 6)
Swap 7 and 6: 1 3 6 7 9 (unsorted: none)
Answer: 1 3 6 7 9
Input: 4 8 2 6 0
Steps:
Swap 4 and 0: 0 8 2 6 4 (unsorted: 8 2 6 4)
Swap 8 and 2: 0 2 8 6 4 (unsorted: 8 6 4)
Swap 8 and 4: 0 2 4 6 8 (unsorted: none)
Answer: 0 2 4 6 8
Input: {input}
"""

# 1-shot propose prompt for enumerating possible swaps
propose_prompt = """Given a list of numbers, enumerate the possible swaps that move toward sorting in ascending order.
Input: 8 3 5 1
Possible next steps:
Swap 8 and 1: 1 3 5 8 (unsorted: none)
Swap 8 and 3: 3 8 5 1 (unsorted: 8 5 1)
Swap 8 and 5: 5 3 8 1 (unsorted: 5 3, 8 1)
Swap 5 and 1: 8 3 1 5 (unsorted: 8 3 1)
Swap 5 and 3: 8 5 3 1 (unsorted: 8 5 3 1)
Swap 3 and 1: 8 1 5 3 (unsorted: 8, 5 3)
Input: {input}
Possible next steps:
"""

# Few-shot value evaluation prompt
value_prompt = """Evaluate if the given arrangement of numbers is close to being sorted in ascending order (sure/likely/impossible).
"sure" means the numbers are already sorted or need at most 1 swap.
"likely" means the numbers need 2-3 swaps to be sorted.
"impossible" means the numbers need more than 3 swaps or are far from sorted.

1 2 3 5 4
Only 5 and 4 need to be swapped.
sure
5 4 3 2 1
This is completely reversed, needs many swaps.
impossible
1 3 2 4 5
Only 3 and 2 need to be swapped.
sure
8 1 3 5 7
8 needs to move to the end, requires several swaps.
likely
4 3 2 1 5
First four numbers are reversed, needs several swaps.
impossible
2 1 4 3 5
Two adjacent pairs need swapping.
likely
{input}
"""

# 3-shot final answer verification prompt
value_last_step_prompt = """Given a list of numbers, verify if they are correctly sorted in ascending order.
Answer "sure" if sorted correctly, "impossible" if not.
Input: 9 3 7 1 5
Answer: 1 3 5 7 9
Judge:
sure
Input: 4 8 2 6 0
Answer: 0 2 4 8 6
Judge:
impossible
Input: 15 3 9 12 7
Answer: 3 7 9 12 15
Judge:
sure
Input: {input}
Answer: {answer}
Judge:"""
