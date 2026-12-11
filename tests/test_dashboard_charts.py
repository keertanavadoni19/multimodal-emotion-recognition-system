"""Chart sizing regression tests (dashboard graphs must stay compact)."""

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES = os.path.join(ROOT, "templates")


def _canvases():
    for name in sorted(os.listdir(TEMPLATES)):
        html = open(os.path.join(TEMPLATES, name)).read()
        for m in re.finditer(r"<canvas\b[^>]*>", html):
            yield name, html, m


def test_every_canvas_has_a_dedicated_sized_container():
    """Charts use maintainAspectRatio:false, so Chart.js sizes the canvas from
    its parent; a canvas directly inside a card grew to 9000+ px."""
    found = 0
    for name, html, m in _canvases():
        found += 1
        before = html[:m.start()]
        parent_open = before[before.rfind("<div"):]
        assert re.search(r'class="[^"]*\b(chart-box|chart-container)\b', parent_open), \
            f"{name}: {m.group(0)} is not wrapped in a .chart-box container"
        assert "height=" not in m.group(0), f"{name}: canvas height attribute fights Chart.js sizing"
    assert found >= 6


def test_chart_css_gives_containers_fixed_height_and_leaves_canvas_alone():
    css = open(os.path.join(ROOT, "static", "css", "components.css")).read()
    block = re.search(r"\.chart-box,\s*\.chart-container\s*\{([^}]*)\}", css)
    assert block, "missing .chart-box/.chart-container rule"
    body = block.group(1)
    assert "position: relative" in body and re.search(r"height:\s*\d+px", body)
    assert not re.search(r"\.chart-(box|container)\s+canvas", css), "canvas must be sized by Chart.js, not CSS"


def test_all_charts_are_responsive_without_fixed_aspect_ratio():
    js = open(os.path.join(ROOT, "static", "js", "charts.js")).read()
    assert js.count("new Chart(") == js.count("maintainAspectRatio: false") == js.count("responsive: true")
