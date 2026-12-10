"""Optional real-browser smoke test (not collected by pytest).

Starts nothing by itself: run the app first, then this script.

    pip install playwright && playwright install chromium
    streamlit run dashboard/app.py --server.port 8765 --server.headless true      # terminal 1
    python tests/browser_smoke.py http://localhost:8765                              # terminal 2

It opens every page, clicks every tab, counts Streamlit exception boxes and browser JavaScript errors, and saves a
full-page screenshot of each page to ./screenshots/.
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501").rstrip("/")
PAGES = {"Overview": "", "Revenue": "revenue", "Customers": "customers", "Products": "products",
         "Segmentation": "segmentation", "Predictions": "predictions"}
OUT = Path("screenshots")
OUT.mkdir(exist_ok=True)

problems = 0
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_context(viewport={"width": 1400, "height": 900}).new_page()
    js_errors = []
    page.on("pageerror", lambda e: js_errors.append(str(e)[:200]))
    for name, path in PAGES.items():
        page.goto(f"{BASE}/{path}", wait_until="domcontentloaded")
        page.wait_for_selector('[data-testid="stMetric"]', timeout=180_000)
        page.wait_for_timeout(2500)
        exceptions = page.locator('[data-testid="stException"]').count()
        tabs = page.locator('[role="tab"]')
        for i in range(tabs.count()):
            tabs.nth(i).click()
            page.wait_for_timeout(1500)
            exceptions += page.locator('[data-testid="stException"]').count()
        page.screenshot(path=str(OUT / f"{name.lower()}.png"), full_page=True)
        print(f"{name:13} tabs={tabs.count()} exceptions={exceptions}")
        problems += exceptions
    browser.close()
print("JavaScript errors:", js_errors or "none")
sys.exit(1 if problems or js_errors else 0)
