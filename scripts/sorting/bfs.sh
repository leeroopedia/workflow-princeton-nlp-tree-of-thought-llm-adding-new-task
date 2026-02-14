#!/bin/bash
# Run Tree of Thoughts BFS on the Sorting task
# Uses propose + value strategy with greedy selection

python scripts/run_experiment.py \
    --task sorting \
    --task_start_index 0 \
    --task_end_index 50 \
    --method_generate propose \
    --method_evaluate value \
    --method_select greedy \
    --n_evaluate_sample 3 \
    --n_select_sample 5 \
    ${@}
