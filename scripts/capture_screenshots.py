#!/usr/bin/env python3
"""Capture live Playwright screenshots of docs/index.html after exercising interactive widgets."""

from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
HTML_URL = (ROOT / "docs" / "index.html").as_uri()
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

def main():
    with sync_playwright() as p:
        # Prefer system Chromium/Playwright binary; fallback to msedge channel if needed
        try:
            browser = p.chromium.launch(headless=True)
        except Exception:
            browser = p.chromium.launch(channel="msedge", headless=True)

        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
        page.goto(HTML_URL, wait_until="networkidle")
        page.wait_for_timeout(400)

        # 1. Hero screenshot
        page.screenshot(path=str(ASSETS / "screenshot_showcase_hero.png"))

        # 2. Interactive SU(4) Lab 01 + switch slider to eps=0.200 (index 2) and Pareto to T=2
        page.locator("#lab-su4").scroll_into_view_if_needed()
        page.locator("#eps-slider").evaluate("el => { el.value = 2; el.dispatchEvent(new Event('input')); }")
        page.locator(".pareto-btn").first.click()
        page.wait_for_timeout(250)
        page.screenshot(path=str(ASSETS / "screenshot_showcase_su4_lab.png"))

        # 3. Interactive Live BigInt Freivalds Lab 02 after injecting forgery + running 100 trials
        page.locator("#lab-freivalds").scroll_into_view_if_needed()
        page.locator("#btn-forge").click()
        page.locator("#btn-trial100").click()
        page.wait_for_timeout(300)
        page.screenshot(path=str(ASSETS / "screenshot_showcase_interactive.png"))

        # 4. Plate 07 Breakthroughs Gallery (instant scroll clearing sticky nav)
        page.locator("figure[data-src='assets/fig7_breakthrough_laws.png']").evaluate(
            "el => { el.scrollIntoView({behavior: 'instant', block: 'start'}); window.scrollBy({top: -76, behavior: 'instant'}); }"
        )
        page.wait_for_timeout(300)
        page.screenshot(path=str(ASSETS / "screenshot_showcase_breakthroughs.png"))

        # 5. Honest Operational Envelope Table
        page.locator("#envelope").scroll_into_view_if_needed()
        page.wait_for_timeout(250)
        page.screenshot(path=str(ASSETS / "screenshot_showcase_envelope.png"))

        # Print live simulator readouts to prove JS executed cleanly
        print("Sim bin:", page.locator("#stat-bin").inner_text(),
              "fp:", page.locator("#stat-fp").inner_text())
        print("Errors?", page.locator("#kpi-grid").inner_text()[:80].replace("\n", " "))
        browser.close()

    print("Saved 4 showcase screenshots in", ASSETS)

if __name__ == "__main__":
    main()
