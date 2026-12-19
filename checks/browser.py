"""Open the generated files in Chrome and compare both directions with JSON."""

import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def check(page, path):
    errors, remote = [], []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("request", lambda r: remote.append(r.url) if not r.url.startswith("file:") else None)
    report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    page.goto(path.as_uri())
    base, candidate = page.locator("#base"), page.locator("#candidate")
    models = [r["model"] for r in report["leaderboard"]]
    expect(page.locator("#models tr")).to_have_count(len(models))
    expect(page.locator("#groups tr")).to_have_count(len(report["slice_sizes"]))
    if report["source"] == "csv":
        expect(page.locator("#bt")).to_be_hidden()
        expect(page.locator("#delta")).to_have_text("+20.00 pp")
        expect(page.locator("#detail")).to_contain_text("priority")
        expect(page.locator("#groups tr").first.locator("td")).to_have_text(
            ["priority", "2", "100.0%", "0.0%", "-100.00 pp", "0", "2"]
        )
    else:
        expect(page.locator("#bt")).to_be_visible()
        expect(page.locator("#delta")).to_have_text("+3.33 pp")
        expect(page.locator("#summary")).to_contain_text("fixed 38 and lost 18")

    def pp(n):
        return f"{n * 100:+.2f}" if n else "0.00"

    for pair in report["pairwise_tests"]:
        a, b = models.index(pair["model_a"]), models.index(pair["model_b"])
        base.select_option(str(b))
        candidate.select_option(str(a))
        counts = pair["outcomes"]["overall"]
        lo, hi = pair["ci"]
        for direction in (1, -1):
            wins, losses = counts["a_only"], counts["b_only"]
            start, end = lo, hi
            if direction < 0:
                wins, losses = losses, wins
                start, end = -hi, -lo
            expect(base).to_have_value(str(b if direction == 1 else a))
            expect(candidate).to_have_value(str(a if direction == 1 else b))
            delta = (wins - losses) / report["n_queries"]
            expect(page.locator("#delta")).to_have_text(f"{pp(delta)} pp")
            expect(page.locator("#summary")).to_contain_text(f"fixed {wins} and lost {losses}")
            expect(page.locator("#stats")).to_contain_text(f"{pp(start)} to {pp(end)} pp")
            expect(page.locator("#stats")).to_contain_text(f"{pair['holm_p']:.5f}")
            expect(page.locator("#legend strong")).to_have_text(
                [str(counts["both_correct"]), str(wins), str(losses), str(counts["both_wrong"])]
            )
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.get_by_role("button", name="Swap models").click()

    # Selecting the opposite model in the other dropdown is also a swap.
    previous = base.input_value(), candidate.input_value()
    base.select_option(previous[1])
    assert (base.input_value(), candidate.input_value()) == previous[::-1]
    page.locator("summary").click()
    expect(page.locator("details tbody tr")).to_have_count(len(report["pairwise_tests"]))
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors and not remote, (errors, remote)
    print(path.name, page.viewport_size, len(report["pairwise_tests"]) * 2, "directions passed")


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "reports"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        for width, height in [(390, 844), (1440, 960)]:
            for name in ["arena_report.html", "routing.html"]:
                page = browser.new_page(viewport={"width": width, "height": height})
                check(page, folder / name)
                page.close()
        browser.close()
