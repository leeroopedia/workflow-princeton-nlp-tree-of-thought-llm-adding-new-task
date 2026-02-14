"""
Template for creating prompt templates for a new ToT task.

Copy this file to src/tot/prompts/{your_task_name}.py and fill in the templates.
See src/tot/prompts/sorting.py for a complete example.

GUIDELINES:
- Each template uses {input} as the placeholder for the problem input.
- Few-shot examples should be clear and demonstrate the expected format.
- More examples generally improves quality (3-5 for standard/cot, 1+ for propose).
- value_prompt should show the LLM how to assess intermediate states.
- Prompt quality is the single biggest factor in task performance.
"""

# Direct IO baseline prompt (3-5 shot)
# Shows input-output pairs without intermediate reasoning
standard_prompt = """Solve the following problem.
Input: {example_input_1}
Answer: {example_output_1}
Input: {example_input_2}
Answer: {example_output_2}
Input: {example_input_3}
Answer: {example_output_3}
Input: {input}
"""

# Chain-of-Thought prompt (3-5 shot)
# Shows step-by-step reasoning leading to the answer
cot_prompt = """Solve the following problem step by step.
Input: {example_input_1}
Steps:
{example_reasoning_1}
Answer: {example_output_1}
Input: {example_input_2}
Steps:
{example_reasoning_2}
Answer: {example_output_2}
Input: {input}
"""

# Propose prompt (1+ shot)
# Shows how to enumerate possible next steps from a state
propose_prompt = """Given the current state, enumerate possible next steps.
Input: {example_state}
Possible next steps:
{example_next_steps}
Input: {input}
Possible next steps:
"""

# Value evaluation prompt (4-8 shot)
# Shows how to assess intermediate states as sure/likely/impossible
value_prompt = """Evaluate if the current state can lead to a correct solution (sure/likely/impossible).
{example_evaluations}
{input}
"""

# Final answer verification prompt (3-6 shot)
# Shows how to verify if a final answer is correct
value_last_step_prompt = """Given an input and an answer, verify if the answer is correct.
Answer "sure" if correct, "impossible" if not.
Input: {example_input_1}
Answer: {example_answer_1}
Judge:
{example_judgement_1}
Input: {input}
Answer: {answer}
Judge:"""
