# gnequip-charge-embedding

Analysis scripts.

- `eval_by_charge/evaluate_charge.py` — predicts energies and forces of a NequIP checkpoint on an extxyz set, using the total charge of each frame (`--charge-override Q` gives every frame charge Q).
- `eval_by_charge/summarize_by_charge.py` — force MAE and per-atom energy MAE by total charge (neutral / +1 / -1).
- `eval_by_charge/run_eval_by_charge.slurm` — Slurm job that runs the evaluation.
