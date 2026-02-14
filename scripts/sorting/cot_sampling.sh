#!/bin/bash
# Run Chain-of-Thought baseline on the Sorting task

python scripts/run_experiment.py \
    --task sorting \
    --task_start_index 0 \
    --task_end_index 50 \
    --naive_run \
    --prompt_sample cot \
    --n_generate_sample 10 \
    ${@}
