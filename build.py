"""Build this checkout with the companion Host's shared model library and packaging rules."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    engine = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the engine ZIP and SHA256SUMS")
    parser.add_argument("--host", type=Path, default=engine.parent, help="voice-changer source checkout")
    args = parser.parse_args()
    host = args.host.resolve()
    builder = host / "scripts/build_offline.py"
    python = host / ".venv/Scripts/python.exe"
    if not builder.is_file() or not python.is_file():
        parser.error("Provide a prepared Windows voice-changer checkout via --host")
    return subprocess.call([python, "-E", "-s", "-B", builder, "hybrid", args.output.resolve(),
                            "--hybrid-source", engine], cwd=host)


if __name__ == "__main__":
    sys.exit(main())
