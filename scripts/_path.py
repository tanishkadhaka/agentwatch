# lets the scripts import the project packages when run as `python scripts/xxx.py`
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
