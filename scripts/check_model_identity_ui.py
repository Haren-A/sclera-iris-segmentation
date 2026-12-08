"""Browser checks for baseline versus override result attribution, using mocked metadata."""
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/robustness_20261208/model_identity_ui"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    errors, checks = [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            for width, height in ((1440, 1000), (390, 844)):
                for override in (False, True):
                    page = browser.new_page(viewport={"width": width, "height": height})
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
                    if override:
                        def metadata(route):
                            response = route.fetch()
                            payload = response.json()
                            payload.update(baseline_results_match_active_checkpoint=False,
                                           model="Candidate preview", checkpoint="experiment/seed0/best.pt")
                            route.fulfill(response=response, json=payload)
                        page.route("**/api/model-info", metadata)
                    page.goto("http://127.0.0.1:8798/#/results", wait_until="networkidle")
                    page.get_by_role("heading", name="Ablation: five models", exact=True).wait_for()
                    notice = page.get_by_role("heading", name="Active model and published results", exact=True)
                    assert notice.count() == int(override)
                    assert "baseline study mean IoU" in page.locator(".hero").text_content()
                    if override:
                        assert page.get_by_text("A different checkpoint is currently loaded in the demo.", exact=False).count()
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
                    file = f"{'override_metadata' if override else 'baseline'}_{width}.png"
                    page.screenshot(path=str(OUT / file), full_page=False)
                    checks.append({"width": width, "mocked_override_metadata": override, "screenshot": file})
                    page.close()
        finally:
            browser.close()
    report = {"checks": checks, "browser_errors": errors,
              "scope": "Real baseline server; overridden model-info responses exercise the attribution UI. "
                       "This does not test candidate inference or deploy a candidate."}
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    assert not errors, errors
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
