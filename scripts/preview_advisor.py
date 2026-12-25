"""Serve the built interface and the project's FastAPI routes on one loopback port."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4173)
    args = parser.parse_args()
    web = ROOT / "dist"
    if not (web / "index.html").is_file():
        parser.error("Run npm run build first.")
    sys.path.insert(0, str(ROOT))
    import uvicorn
    from fastapi.staticfiles import StaticFiles
    from backend.main import app

    # Route order matters: /api/* must continue to use FastAPI.
    app.mount("/", StaticFiles(directory=web, html=True), name="local-ui")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
