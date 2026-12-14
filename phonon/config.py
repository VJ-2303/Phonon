"""Model shapes shared by the training CLI and tests."""

CONFIGS = {
    "tiny": dict(d_model=64, n_layers=2, d_mem=16, chunk_size=8),
    "196m": dict(d_model=1024, n_layers=12, d_mem=256, chunk_size=64),
}
