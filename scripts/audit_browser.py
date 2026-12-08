"""Run browser-only audit after UI changes, without repeating model evaluation."""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/audit_20261207"


def main():
    url = "http://127.0.0.1:8798"
    with (OUT / "browser_app_log.txt").open("w") as log:
        app = subprocess.Popen([sys.executable, "app/server.py", "--no-browser", "--port", "8798"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(60):
                if app.poll() is not None: raise RuntimeError("App failed to start; see browser_app_log.txt")
                try:
                    with urllib.request.urlopen(url + "/api/health", timeout=2) as response:
                        assert json.load(response)["status"] == "ok"
                    break
                except OSError:
                    time.sleep(1)
            else: raise TimeoutError("App startup timed out")
            command = [sys.executable, "tests/ui_screenshots.py", "--url", url, "--out", str(OUT / "ui")]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            (OUT / "ui_test_log.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
            print(result.stdout); print(result.stderr)
            if result.returncode: raise RuntimeError("Browser checks failed")
        finally:
            app.terminate(); app.wait(timeout=15)


if __name__ == "__main__":
    main()
