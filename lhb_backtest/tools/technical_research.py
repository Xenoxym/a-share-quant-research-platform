"""Compatibility entry for the market-specific A-share command."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.markets.ashare.technical_research import main


if __name__ == "__main__":
    main()
