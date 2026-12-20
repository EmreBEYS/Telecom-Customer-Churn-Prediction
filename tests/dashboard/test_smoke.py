from streamlit.testing.v1 import AppTest

from telecom_churn.config import ROOT


def test_menu():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert len(app.radio[0].options) == 10
    for page in app.radio[0].options:
        app.radio[0].set_value(page).run()
        assert not app.exception
        if (ROOT / "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv").exists():
            assert not app.error
