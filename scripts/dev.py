"""Dev server: python scripts/dev.py [--port 8000] [--open]

- Backend auto-reloads when separator/*.py changes.
- Frontend (static/) needs no build; it is served uncached and the page reloads itself when a file in static/ changes.
"""
import argparse
import os
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
os.environ["SEPARATOR_DEV"] = "1"
os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")  # reload worker must import `separator`
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--open", action="store_true", help="open the browser")
    a = ap.parse_args()
    try:
        import uvicorn
    except ImportError:
        sys.exit("uvicorn missing: pip install -r requirements.txt")
    if a.open:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{a.port}")).start()
    uvicorn.run("separator.server:app", host=a.host, port=a.port, reload=True,
                reload_dirs=[str(ROOT / "separator")], log_level="info")
