"""PyCharm run configuration entry point."""

from pathlib import Path
from run import main, MODES
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("audit.py")), run_name="__main__")
    main(MODES)
    runpy.run_path(str(Path(__file__).with_name("report.py")), run_name="__main__")
