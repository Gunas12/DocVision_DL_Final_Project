# Reproduce the headline LiLT validation result

Extract the three CORD LiLT checkpoint archives supplied to the team under `checkpoints/`, or set `DOCVISION_CHECKPOINTS_DIR` to their parent directory. The script accepts the archive folder names and the training layout `lilt_seed<seed>/best/`. It verifies each weights file against the SHA-256 in `runs/m2_validation.json` before loading a model.

With project dependencies installed, run `make reproduce` from the repository root. This re-scores published LiLT checkpoints and retrains B1. For LiLT alone run `bash scripts/reproduce.sh lilt`. Both accept prepared CORD data at the default location. To use another copy for the LiLT-only run, append `--data-root PATH`. When the default data folder is absent, the scripts fetch pinned train/validation annotations; evaluation uses only the official validation split.

The verifier runs CPU inference for each of the 100 validation receipts per seed. It compares the complete field-score dictionary (pooled counts, per-field scores and document tag exact match) to each published result. A checksum or score mismatch fails the command. The checked-in JSON records the three verified scores and their sample standard deviation.
