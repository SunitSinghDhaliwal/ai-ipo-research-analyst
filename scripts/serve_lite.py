"""Runs the Vercel version locally: same API, same UI, no PyTorch or vector store. http://localhost:8001"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))

import uvicorn
from fastapi.staticfiles import StaticFiles
from index import app

app.mount("/", StaticFiles(directory=ROOT / "static", html=True))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
