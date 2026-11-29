"""
run_all.py  -  Task T1 (runs the whole pipeline in README order)

Run from anywhere:
    python src/run_all.py

Reads the script list from README.md section 1 ("python src/XX.py" lines), runs each
one in order with the same Python interpreter, skips scripts that do not exist yet,
stops on the first error, and prints PASS / FAIL / SKIPPED per script plus total time.
"""
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"


def scripts_from_readme():
    """Return script paths listed in README section 1, in order, without duplicates."""
    text = README.read_text(encoding="utf-8")
    # keep only section 1 (up to the next "## " heading)
    m = re.search(r"## 1\..*?(?=\n## )", text, flags=re.S)
    section = m.group(0) if m else text
    found = re.findall(r"python\s+(src/[\w\-]+\.py)", section)
    ordered = []
    for s in found:
        if s not in ordered and not s.endswith("run_all.py"):
            ordered.append(s)
    return ordered


def main():
    scripts = scripts_from_readme()
    if not scripts:
        print("No scripts found in README section 1. Stopping.")
        sys.exit(1)

    print(f"Python: {sys.executable}")
    print(f"Project root: {ROOT}")
    print(f"{len(scripts)} scripts listed in README section 1\n")

    results = []
    t_start = time.time()
    failed = False

    for rel in scripts:
        path = ROOT / rel
        if not path.exists():
            print(f"[SKIPPED] {rel} (not written yet)")
            results.append((rel, "SKIPPED", 0.0))
            continue

        print(f"\n===== Running {rel} =====", flush=True)
        t0 = time.time()
        proc = subprocess.run([sys.executable, str(path)], cwd=ROOT)
        dt = time.time() - t0
        status = "PASS" if proc.returncode == 0 else "FAIL"
        results.append((rel, status, dt))
        print(f"[{status}] {rel} ({dt:.1f} s)", flush=True)
        if status == "FAIL":
            print(f"\nStopped: {rel} exited with code {proc.returncode}. "
                  "Fix it before running later scripts.")
            failed = True
            break

    total = time.time() - t_start
    print("\n===== Summary =====")
    for rel, status, dt in results:
        print(f"{status:<8} {rel:<36} {dt:6.1f} s")
    not_run = [s for s in scripts if s not in [r[0] for r in results]]
    for rel in not_run:
        print(f"{'NOT RUN':<8} {rel}")
    print(f"\nTotal run time: {total:.1f} s")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
