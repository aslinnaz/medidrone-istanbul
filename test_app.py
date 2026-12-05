"""
test_app.py - headless tests of the Streamlit app (needs streamlit installed).

Run:  python test_app.py

"""

import os
import subprocess
import sys
import tempfile
import time
import urllib.request

from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.abspath(__file__))
PAGES = ["page_overview", "page_live", "page_explorer", "page_compare", "page_complexity",
         "page_bosphorus", "page_results"]


def script(page, results_dir=None):
    override = f"app.RESULTS = {results_dir!r}; app.FIGURES = {os.path.join(results_dir, 'figures')!r}\n" if results_dir else ""
    return (f"import sys, os\nos.chdir({ROOT!r})\nsys.path.insert(0, {ROOT!r})\n"
            f"import app\n{override}app.sidebar()\napp.{page}()\n")


def render(page, results_dir=None):
    at = AppTest.from_string(script(page, results_dir), default_timeout=180)
    at.run()
    return at


def test_every_page_renders():
    for page in PAGES:
        at = render(page)
        assert not at.exception, (page, [e.value for e in at.exception])


def test_pages_render_without_results():
    empty = tempfile.mkdtemp()
    for page in PAGES:
        at = render(page, empty)
        assert not at.exception, (page, [e.value for e in at.exception])


def test_live_optimization_runs_and_validates():
    at = render("page_live")
    at.selectbox(key="live_dataset").set_value("tiny-n7")
    at.selectbox(key="live_alg").set_value("TS")
    at.run()
    at.slider(key="live_budget").set_value(1)
    at.button[0].click()            # the form submit button
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert "Independently validated: FEASIBLE" in text
    assert at.session_state["live"]["feasible"] is True
    # a rerun without pressing the button must not start a new optimization
    first = at.session_state["live"]["time"]
    at.run()
    assert at.session_state["live"]["time"] == first


def test_live_comparison_runs_all_algorithms():
    at = render("page_compare")
    at.selectbox(key="cmp_live_dataset").set_value("tiny-n8")
    at.slider(key="cmp_live_budget").set_value(1)
    submit = [b for b in at.button if "Run all four" in b.label]
    submit[0].click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    results = at.session_state["compare_live"]["results"]
    assert set(results) == {"CW", "GA", "MGA", "TS"}
    assert all(r["feasible"] for r in results.values())


def test_route_explorer_shows_live_run():
    source = (f"import sys, os\nos.chdir({ROOT!r})\nsys.path.insert(0, {ROOT!r})\nimport app\n"
              "if 'live' not in app.st.session_state:\n"
              "    app.st.session_state['live'] = app.run_algorithm('medidrone', 'TS', 1, 1.0, app.saved_tuned_params())\n"
              "app.page_explorer()\n")
    explorer = AppTest.from_string(source, default_timeout=120)
    explorer.run()
    assert explorer.session_state["live"]["feasible"]
    assert not explorer.exception, [e.value for e in explorer.exception]
    explorer.selectbox(key="ex_pick").set_value("Drone 1")
    explorer.run()
    assert not explorer.exception


def test_server_starts():
    port = "8599"
    process = subprocess.Popen([sys.executable, "-m", "streamlit", "run", os.path.join(ROOT, "app.py"),
                                "--server.headless", "true", "--server.port", port],
                               cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=2) as r:
                    if r.read().decode().strip() == "ok":
                        return
            except Exception:
                time.sleep(0.5)
        raise AssertionError("streamlit server did not become healthy")
    finally:
        process.terminate()
        process.wait(timeout=10)


if __name__ == "__main__":
    tests = [(name, f) for name, f in list(globals().items()) if name.startswith("test_") and callable(f)]
    passed = failed = 0
    for name, f in tests:
        try:
            f()
            print("PASS ", name)
            passed += 1
        except Exception as error:
            print("FAIL ", name, "-", type(error).__name__, str(error)[:500])
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
