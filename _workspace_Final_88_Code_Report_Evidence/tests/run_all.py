#!/usr/bin/env python3
"""Run every automated check in the submission pack.

Usage:
    python tests/run_all.py

Exit code 0 means every check passed.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUITES = [
    ("Evidence pack", ROOT / "tests" / "test_evidence_pack.py"),
    ("Streamlit artefact", ROOT / "tests" / "test_streamlit_app.py"),
]


def main():
    total_failures = 0
    for label, script in SUITES:
        print("=" * 70)
        print(f"{label}  ->  {script.name}")
        print("=" * 70)
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        output = result.stdout + result.stderr
        for line in output.splitlines():
            if line.startswith("PASS") or line.startswith("FAIL") or line.startswith("ERROR"):
                print(line)
            elif "checks passed" in line:
                print(line)
        if result.returncode != 0:
            total_failures += 1
            print("\n--- full output ---")
            print(output)
        print()

    print("=" * 70)
    if total_failures:
        print(f"RESULT: {total_failures} suite(s) failed")
    else:
        print("RESULT: all suites passed")
    print("=" * 70)
    return 1 if total_failures else 0


if __name__ == "__main__":
    sys.exit(main())
