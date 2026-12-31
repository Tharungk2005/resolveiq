"""Shared set-up: tests use their own empty database and no LLM."""
import os
import sys
import tempfile
from pathlib import Path

os.environ["SQLITE_FILE"] = str(Path(tempfile.mkdtemp()) / "test.db")
for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "MYSQL_HOST", "API_KEY"):
    os.environ[key] = ""
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
