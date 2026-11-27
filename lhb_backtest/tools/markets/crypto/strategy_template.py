"""Print a complete, synthetic crypto simulation design."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.cryptoresearch.contracts import example_design


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(example_design(), ensure_ascii=False, indent=2))
