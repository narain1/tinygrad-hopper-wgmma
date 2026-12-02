import time
from playwright.sync_api import sync_playwright
JS = """([needle, idx, win]) => {
  const tr = [...data.tracks.entries()].find(([k]) => k.startsWith('TINY'))[1];
  const hits = tr.shapes.filter(s => (Array.isArray(s.label) ? s.label.map(c => c.st).join('') : String(s.label||'')).includes(needle));
  const e = hits[Math.min(idx, hits.length-1)];
  const st = e.x - 20000, et = st + win;
  const xscale = timelineScale(), x1 = canvasDims()[0];
  const k = x1/(xscale(et)-xscale(st));
  d3.select('#timeline').call(canvasZoom.transform, d3.zoomIdentity.translate(-xscale(st)*k, 0).scale(k));
  return e.width;
}"""
shots = [("overview", None), ("flame-hilbert", "do_to_program for hopper_4096_ws_c2_s3_n256_sm128_g16x8_tmast_hil"),
         ("flame-stages4", "do_to_program for hopper_4096_ws_c2_s4_n256_sm128_g16x8_tmast_csn128_hil"), ("flame-final", "_pk0_pn")]
with sync_playwright() as p:
    b = p.chromium.launch()
    for tag, needle in shots:
        pg = b.new_page(viewport={"width": 1800, "height": 980}, device_scale_factor=2)
        pg.goto("http://127.0.0.1:8000/"); time.sleep(3)
        pg.get_by_text("Profiler", exact=True).first.click(); time.sleep(6)
        pg.locator("button").first.click(); time.sleep(3)
        if needle:
            needle_exact = needle if needle != "do_to_program for hopper_4096_ws_c2_s4_n256_sm128_g16x8_tmast_csn128_hil" else needle
            print(tag, pg.evaluate(JS, [needle, 1, 1700000])); time.sleep(2)
        pg.screenshot(path=f"/tmp/vizshots/{tag}.png", clip={"x": 0, "y": 60, "width": 1800, "height": 900})
        pg.close()
    b.close()
