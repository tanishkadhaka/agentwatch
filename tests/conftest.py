import os
import sys
import tempfile
from pathlib import Path

# use a throwaway database and the offline mock LLM for every test
os.environ["AGENTWATCH_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["USE_MOCK_LLM"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
