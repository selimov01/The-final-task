"""Entry point for the variant 14 radar calculations."""
from pathlib import Path
import sys


if __name__ == "__main__":
    source_directory = Path(__file__).resolve().parent / "src"
    sys.path.insert(0, str(source_directory))

    from radar_variant14.main import main

    main()
