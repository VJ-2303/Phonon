# Working on PHONON

Run commands from the project root on Linux. Start with [README.md](README.md).
The [blueprint](phonon_omega_master_blueprint.md) describes the design and
includes historical code samples. Check the live implementation and
[model choices](docs/experiments.md) before applying a snippet.

## Where to edit

| Area | Files |
|---|---|
| CLI, scheduling and resume settings | `train_phonon_linux.py` |
| Run lock, atomic saves, retention, logs and thermal clock | `phonon/run_safety.py` |
| Model presets, architecture and loss | `phonon/config.py`, `phonon/model.py` |
| Optimizers and optional FP8 | `phonon/optimizer.py` |
| Checkpoint loading, precision and weight transfer | `phonon/runtime.py` |
| Corpus preparation, filtering and verification | `prepare_dialogue.py`, `build_pilot.py`, `build_corpus.py`, `verify_dialogue.py`, `phonon/data.py` |
| Validation and generation | `phonon/validation.py`, `phonon/decoding.py` |
| Evaluation and interactive entry points | `evaluate.py`, `chat_phonon_cli.py` |
| GPU environment and measurements | `env_setup_linux.sh`, `bench_silicon_gate.py` |
| Diagnostic experiments and warm start | `overfit_tiny.py`, `memory_experiment.py`, `generate_nca.py`, `compare_warmstart.py` |

Keep shared functions in the package so CLI scripts can evolve independently.
Keep `phonon/__init__.py` lightweight. Data preparation, training help and
recovery tests run without PyTorch.

## Check a change

- `make check` runs unit tests, syntax checks and CLI help. Check the skip
  count. Missing PyTorch skips the model suite.
- `make smoke` requires PyTorch. It uses a temporary directory and compares a
  resumed tiny CPU run with uninterrupted training.
- For GPU changes, follow [the profiling guide](docs/training.md). Record
  hardware, phase, batch size, throughput and peak memory with any results.
- `make clean` removes local Python bytecode only. Keep private exports, shards,
  checkpoints, logs and active lock files out of source cleanup.

## Compatibility

- Preserve root CLI commands and checkpoint keys when reorganizing code.
  If settings change, review `training_settings`, `restore_options` and
  `tests/test_run_safety.py` together. Operational options can change on resume.
- Commit training state at completed optimizer updates. Keep model, optimizer,
  sample position, random generators and thermal timer consistent.
- Keep the binary entry layout and control bytes aligned with
  [the data guide](docs/data.md) and `tests/test_data.py`.
- Keep the 196M parameter-count test and the tiny CPU preset useful when
  changing model geometry. Update the corresponding tests and docs with changes.
