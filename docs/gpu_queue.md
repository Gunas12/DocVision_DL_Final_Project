# M1 validation ablation queue

Agil prepared the configs. Ali runs them on the training GPU with the same CORD data and Python environment used for M1. All jobs use the official train and validation splits. Start with one seed for each variant so every comparison gets a result before spending GPU time on repetitions.

| Order | Seeds | Command from repo root | Status at handoff |
|---|---|---|---|
| 1 | 13 | `bash scripts/run_ablations.sh 13` | Queued |
| 2 | 42, 2024 | `bash scripts/run_ablations.sh 42 2024` | Queued |

On Windows, activate the training environment and run the commands in Git Bash. Each variant and seed writes to its own folder under `checkpoints/ablations/`. Repeating the command asks the trainer to resume from its last checkpoint. With no seed arguments the script schedules all nine jobs. The compute plan estimates 14–20 minutes per run. Actual durations belong in the run profiles.

Each config inherits the M1 config. The launcher matches the recorded full M1 runs on precision (bf16), gradient checkpointing and checkpoint interval (25 optimizer steps). The other training settings are inherited. The no-layout variant zeroes word boxes and retains page images. The no-image variant retains boxes and removes the visual input. Frozen-lower uses the existing model switch with six of twelve encoder blocks frozen. The switch also freezes the backbone parameters outside the encoder, including embeddings.

Return each completed run's metrics.jsonl, config.yaml and profile.json, retain its best checkpoint, and record the training commit. Compare best validation F1 with full M1 for the same seed. Report individual deltas for one-seed results. Compute a mean and sample standard deviation only when multiple seeds finish. The heuristic-versus-learned relation comparison is a separate inference experiment.
