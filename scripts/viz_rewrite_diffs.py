import time, sys
from playwright.sync_api import sync_playwright
kn, step_name = sys.argv[1], sys.argv[2]
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1800, "height": 1000})
    pg.goto("http://127.0.0.1:8000/"); time.sleep(3)
    pg.get_by_text(kn, exact=True).first.click(); time.sleep(2)
    pg.get_by_text(step_name).first.click(); time.sleep(5)
    n = int(step_name.split(" - ")[1])
    for i in range(1, n + 1):
        pg.keyboard.press("ArrowRight"); time.sleep(0.4)
        links = [l for l in pg.locator("a").all_inner_texts() if ".py:" in l]
        if any("divandmod" in l for l in links):
            time.sleep(1.5)
            pres = pg.locator("pre").all_inner_texts()
            diff = [l for l in pres[-1].splitlines() if l[:1] in "+-"]
            print(f"--- step {i} {links[-1]}"); print("\n".join(diff))
    b.close()
