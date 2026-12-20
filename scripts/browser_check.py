from pathlib import Path

from playwright.sync_api import sync_playwright

out = Path("docs/screenshots")
out.mkdir(exist_ok=True, parents=True)
with sync_playwright() as pw:
    b = pw.chromium.launch(headless=True)
    p = b.new_page(viewport={"width": 1440, "height": 900})
    p.goto("http://127.0.0.1:8527")
    radios = p.get_by_role("radiogroup").locator("label")
    radios.first.wait_for()
    for i in range(10):
        item = radios.nth(i)
        name = item.inner_text().strip()
        print(i, name, flush=True)
        print(f"::notice::Opening page {i} {name}", flush=True)
        item.click()
        p.locator("h1").filter(has_text=name).last.wait_for()
        p.wait_for_timeout(1500)
        if i == 0:
            p.get_by_text("Filtreler", exact=True).first.click()
            p.get_by_role("combobox").first.fill("Two year")
            p.keyboard.press("Enter")
            p.wait_for_timeout(1200)
            p.get_by_role("combobox").first.press("Backspace")
            p.get_by_text("Filtreler", exact=True).first.click()
        if i == 6:
            p.get_by_text("Yüksek risk örneği").click()
            p.wait_for_timeout(800)
            p.get_by_text("Tahmin Et", exact=True).click()
            p.get_by_text("Riski en çok artıran alan", exact=False).first.wait_for()
        if i == 7:
            with p.expect_download():
                p.get_by_text("Şablonu indir").click()
            p.locator("input[type=file]").set_input_files("examples/sample_customers.csv")
            with p.expect_download():
                p.get_by_text("Sonuçları indir").click()
        assert not p.locator("[data-testid=stException],[data-testid=stAlertContainer]").count(), (
            p.locator("body").inner_text()[-500:]
        )
        if i != 1:
            p.screenshot(path=str(out / f"page{i}.png"), full_page=True)
    for w, h in [(1920, 1080), (1366, 768), (390, 844)]:
        p.set_viewport_size({"width": w, "height": h})
        p.wait_for_timeout(500)
        assert p.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
    b.close()
