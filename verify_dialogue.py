"""Check every prepared session and index entry without loading PyTorch."""
import argparse
import json

from phonon.data import verify_shards


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    print(json.dumps(verify_shards(parser.parse_args().data), indent=2))
