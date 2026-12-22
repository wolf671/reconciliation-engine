"""Click through the Streamlit app with Streamlit's AppTest (no browser needed).

Uploads the demo files, saves a profile, runs matching, reviews 10 lines
(accept, pick another record, reject) and checks the downloads are offered.
"""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from recon.demo import write_demo

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("RECON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("RECON_DECISIONS_PATH", str(tmp_path / "decisions.parquet"))
    paths = write_demo(tmp_path / "demo")
    at = AppTest.from_file(APP, default_timeout=300).run()
    at.file_uploader(key="bank_file").upload("bank_statement.csv", paths["bank"].read_bytes(), "text/csv")
    at.file_uploader(key="ledger_file").upload("ledger.xlsx", paths["ledger"].read_bytes(), XLSX)
    return at.run(), tmp_path


def _metrics(at) -> dict:
    return {m.label: m.value for m in at.metric}


def test_app_full_review_flow(app):
    at, tmp_path = app
    assert not at.exception and not at.warning              # the guessed mappings are complete

    at.text_input(key="bank_New mapping_name").set_value("Demo bank")
    at.button(key="bank_save").click().run()
    assert (tmp_path / "config" / "column_maps.json").exists()

    next(b for b in at.button if b.label == "Run matching").click().run()
    assert not at.exception
    before = _metrics(at)
    assert before["Bank lines"] == "300"

    for i in range(10):
        if i == 1:                                          # choose another record than the suggestion
            radio = at.radio[0]
            if len(radio.options) > 1:
                radio.set_value(radio.options[1]).run()
        prefix = "reject_" if i % 4 == 3 else "accept_"
        key = next(b.key for b in at.button if b.key and b.key.startswith(prefix))
        at.button(key=key).click().run()
        assert not at.exception

    decisions = pd.read_parquet(tmp_path / "decisions.parquet")
    assert len(decisions) == 10 and decisions["txn_id"].is_unique
    assert set(decisions["action"]) <= {"accept", "pick", "reject"} and "reject" in set(decisions["action"])
    after = _metrics(at)
    assert int(after["Unmatched bank lines"]) == int(before["Unmatched bank lines"]) + 2
    labels = [b.label for b in at.get("download_button")]
    assert any("Excel" in l for l in labels) and any("CSV" in l for l in labels)


def test_saved_profile_is_found_next_time(app):
    at, tmp_path = app
    at.text_input(key="bank_New mapping_name").set_value("Demo bank")
    at.button(key="bank_save").click().run()
    fresh = AppTest.from_file(APP, default_timeout=300).run()          # a new visit to the app
    bank = (tmp_path / "demo" / "bank_statement.csv").read_bytes()
    fresh.file_uploader(key="bank_file").upload("bank_statement.csv", bank, "text/csv")
    fresh.file_uploader(key="ledger_file").upload("ledger.xlsx", (tmp_path / "demo" / "ledger.xlsx").read_bytes(),
                                                  XLSX)
    fresh.run()
    assert fresh.selectbox(key="bank_profile").value == "Demo bank"
