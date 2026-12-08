"""UI quality loop + end-to-end test with Playwright (headless Chromium).

python tests/ui_screenshots.py --url http://127.0.0.1:8000 [--out figures/ui]
Screenshots: 3 viewports x 2 themes x states (empty, loading, results, error, results page, about).
E2E: upload a real UBIPr test image through the file input, wait for results, assert no console errors.
"""
import argparse
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
VIEWPORTS = {"desktop": (1440, 900), "laptop": (1024, 768), "phone": (390, 844)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default=str(ROOT / "figures" / "ui"))
    ap.add_argument("--only", default=None, help="comma list of viewports")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    test_stem = (ROOT / "data" / "splits" / "test.txt").read_text().split()[100]
    test_img = ROOT / "ubipr1" / "single_eye" / f"{test_stem}.jpg"
    bad_file = ROOT / "results" / "gpu_check.txt"
    errors, report = [], {"screenshots": [], "e2e": None}

    with sync_playwright() as p:
        browser = p.chromium.launch()
        vps = a.only.split(",") if a.only else list(VIEWPORTS)
        for vp in vps:
            w, h = VIEWPORTS[vp]
            for theme in ("light", "dark"):
                ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=1, reduced_motion="reduce")
                ctx.add_init_script(f"localStorage.setItem('theme', '{theme}')")
                page = ctx.new_page()
                page.on("console", lambda m: m.type == "error" and errors.append(f"{vp}/{theme}: {m.text}"))
                page.on("pageerror", lambda e: errors.append(f"{vp}/{theme}: pageerror {e}"))
                def shot(name, full=True):
                    page.evaluate("window.scrollTo({top: 0, behavior: 'instant'})")
                    page.wait_for_timeout(250)
                    page.screenshot(path=str(out / f"{vp}_{theme}_{name}.png"), full_page=full, animations="disabled")
                    report["screenshots"].append(f"{vp}_{theme}_{name}.png")
                page.goto(a.url + "/#/segment"); page.wait_for_selector(".thumb img"); page.wait_for_timeout(500)
                shot("1_empty")
                # loading: hold the request
                page.route("**/api/segment", lambda route: (page.wait_for_timeout(1500), route.continue_()))
                page.locator(".thumb").first.click()
                page.wait_for_selector("#progress:not([hidden])"); page.wait_for_timeout(300)
                shot("2_loading")
                page.wait_for_selector("#progress", state="hidden", timeout=30000); page.wait_for_timeout(400)
                page.unroute("**/api/segment")
                shot("3_results")
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), f"Horizontal overflow: {vp}/{theme}"
                page.locator("#errorTab").click()
                assert "Magenta" in page.locator("#viewCaption").inner_text()
                if vp == "desktop" and theme == "light":
                    shot("3c_errors")
                    page.locator("#measurementTab").click(); shot("3d_measured_sclera")
                    page.locator("#viewTabs button[data-view=preprocessed]").click()
                    assert "Preview only" in page.locator("#viewCaption").inner_text()
                    page.locator(".model-comparison summary").click()
                    page.locator("#compareModelBtn").click()
                    page.wait_for_selector("#modelComparison img", timeout=60000)
                    assert page.locator("#modelComparison img").count() == 2
                    shot("3e_model_comparison")
                page.locator("#viewTabs button[data-view=compare]").click(); page.wait_for_timeout(200)
                shot("3b_compare", full=False)
                # error
                page.locator("#newBtn").click()
                page.set_input_files("#fileInput", str(bad_file))
                page.wait_for_selector("#errorCard:not([hidden])"); page.wait_for_timeout(200)
                shot("4_error")
                page.goto(a.url + "/#/results"); page.wait_for_selector("#resultsBody table, #resultsBody .empty-note"); page.wait_for_timeout(800)
                shot("5_model_results")
                page.goto(a.url + "/#/segment"); page.wait_for_function("document.querySelector('#heroTag').textContent.startsWith('Live')", timeout=30000)
                page.wait_for_timeout(1800)
                shot("0_hero", full=False)
                ctx.close()

        # ---------- end-to-end: real image through the browser ----------
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        page = ctx.new_page(); e2e_err = []
        external_requests = []
        def local_only(route):
            if route.request.url.startswith(a.url + "/"):
                route.continue_()
            else:
                external_requests.append(route.request.url); route.abort()
        page.route("**/*", local_only)
        page.on("console", lambda m: m.type == "error" and e2e_err.append(m.text))
        page.on("pageerror", lambda e: e2e_err.append(str(e)))
        page.goto(a.url + "/#/segment"); page.wait_for_selector(".thumb img")
        page.set_input_files("#fileInput", str(test_img))
        page.wait_for_selector("#results:not([hidden])"); page.wait_for_selector("#progress", state="hidden", timeout=30000)
        sclera = page.locator(".region__val").first.inner_text()
        rt = page.locator("#runInfo").inner_text()
        assert page.locator("#gtTab").is_hidden(), "Uploads must not acquire sample ground truth"
        page.locator("#opacity").fill("30"); page.locator("#opacity").dispatch_event("input")
        assert page.locator("#opacityOut").inner_text() == "30%"
        toggle = page.locator(".legend__item[data-cls='1']"); toggle.click()
        assert toggle.get_attribute("aria-pressed") == "false"
        toggle.click()
        for button, suffix in (("dlMask", ".png"), ("dlOverlay", ".jpg"), ("dlJson", ".json"), ("dlCrop", ".png")):
            with page.expect_download() as event:
                page.locator("#" + button).click()
            download = event.value
            destination = out / (button + suffix); download.save_as(destination)
            assert destination.stat().st_size > 20
            if suffix == ".json":
                saved = json.loads(destination.read_text())
                assert "redness" in saved and "images" not in saved
            else:
                from PIL import Image
                with Image.open(destination) as image:
                    image.verify()
        # Exercise the actual drop and paste handlers, using a real locally supplied image.
        import base64
        encoded = base64.b64encode(test_img.read_bytes()).decode()
        for kind in ("drop", "paste"):
            page.locator("#newBtn").click()
            with page.expect_response(lambda r: r.url.endswith("/api/segment") and r.request.method == "POST", timeout=30000) as response:
                page.evaluate("""({encoded, kind}) => {
                    const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
                    const file = new File([bytes], 'gesture.jpg', {type: 'image/jpeg'});
                    const transfer = new DataTransfer(); transfer.items.add(file);
                    if (kind === 'drop') document.querySelector('#drop').dispatchEvent(new DragEvent('drop', {dataTransfer: transfer, bubbles: true, cancelable: true}));
                    else document.dispatchEvent(new ClipboardEvent('paste', {clipboardData: transfer, bubbles: true, cancelable: true}));
                }""", {"encoded": encoded, "kind": kind})
            assert response.value.status == 200
            page.wait_for_selector("#progress", state="hidden", timeout=30000)
            assert page.locator("#gtTab").is_hidden()
        assert not external_requests, external_requests
        ok = "%" in sclera and "ms" in rt and not e2e_err
        report["e2e"] = {"image": test_img.name, "sclera_area_text": sclera, "run_info": rt.replace("\n", " | "),
                         "console_errors": e2e_err, "passed": ok, "drop_and_paste": True,
                         "external_requests": external_requests, "external_network_blocked": True, "downloads_verified": 4}
        ctx.close(); browser.close()
    report["console_errors_all"] = errors
    (out / "ui_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "screenshots"}, indent=1))
    print(len(report["screenshots"]), "screenshots in", out)
    sys.exit(0 if report["e2e"]["passed"] and not errors else 1)


if __name__ == "__main__":
    main()
