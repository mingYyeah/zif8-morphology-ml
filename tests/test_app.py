from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_and_reacts_to_inputs():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    before = app.metric[0].value
    app.number_input[1].set_value(2.0).run()
    assert not app.exception
    assert app.metric[0].value != before


def test_app_warns_when_extrapolating():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.number_input[1].set_value(900.0)
    app.slider[0].set_value(150).run()
    assert not app.exception
    assert app.warning
