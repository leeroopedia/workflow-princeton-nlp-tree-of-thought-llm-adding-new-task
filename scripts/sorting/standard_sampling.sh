#!/bin/bash
# Run IO baseline on the Sorting task (direct prompting, no tree search)

python scripts/run_experiment.py \
    --task sorting \
    --task_start_index 0 \
    --task_end_index 50 \
    --naive_run \
    --prompt_sample standard \
    --n_generate_sample 10 \
    ${@}
