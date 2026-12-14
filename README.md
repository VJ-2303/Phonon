# PHONON-Ω on Linux

A single-GPU conversational model with 195,861,040 parameters. It reads UTF-8
in four-byte patches and generates replies by unmasking patches in parallel.
Training data and weights are supplied separately.

See the [progress report](docs/progress.md), [open corpus guide](docs/corpus.md)
and [Step 7 report](docs/step7.md) for verified results, open issues and next steps.

## Setup

Run from the project root with uv and a CUDA-compatible PyTorch build.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
source env_setup_linux.sh
make check
make smoke
```

## Workflow

1. [Prepare dialogue shards](docs/data.md) from UTF-8 exports or build the [open multi-tier corpus](docs/corpus.md).
2. [Profile, train and resume](docs/training.md) on the RTX 2000 Ada.
3. [Evaluate and chat](docs/training.md#evaluate-and-chat) with the final weights.

See [AGENTS.md](AGENTS.md) for the code map and tests. The
[design notes](docs/experiments.md) explain where the implementation differs
from the [original blueprint](phonon_omega_master_blueprint.md).
