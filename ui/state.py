"""Session state and prediction history for OncoLens AI."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

HISTORY_KEY = "prediction_history"
CURRENT_RESULT_KEY = "current_result"
PATIENT_KEY = "patient_info"


def init_session_state() -> None:
    import streamlit as st

    if HISTORY_KEY not in st.session_state:
        st.session_state[HISTORY_KEY] = []
    if CURRENT_RESULT_KEY not in st.session_state:
        st.session_state[CURRENT_RESULT_KEY] = None
    if PATIENT_KEY not in st.session_state:
        st.session_state[PATIENT_KEY] = default_patient_info()


def default_patient_info() -> dict[str, Any]:
    return {
        "patient_id": "",
        "patient_name": "",
        "age": None,
        "gender": "Not specified",
        "body_site": "Breast",
        "study_date": datetime.now().date(),
        "referring_physician": "",
        "clinical_notes": "",
    }


def add_to_history(record: dict[str, Any]) -> None:
    import streamlit as st

    record = {**record, "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    st.session_state[HISTORY_KEY].insert(0, record)
    if len(st.session_state[HISTORY_KEY]) > 50:
        st.session_state[HISTORY_KEY] = st.session_state[HISTORY_KEY][:50]


def get_history() -> list[dict[str, Any]]:
    import streamlit as st

    return st.session_state.get(HISTORY_KEY, [])


def clear_history() -> None:
    import streamlit as st

    st.session_state[HISTORY_KEY] = []


def history_to_dataframe(records: list[dict[str, Any]] | None = None) -> pd.DataFrame:
    records = records or get_history()
    if not records:
        return pd.DataFrame()

    columns = [
        "recorded_at",
        "patient_id",
        "patient_name",
        "prediction",
        "confidence",
        "prob_benign",
        "prob_malignant",
        "body_site",
        "architecture",
        "filename",
    ]
    rows = []
    for r in records:
        rows.append({col: r.get(col, "") for col in columns})
    return pd.DataFrame(rows)


def export_history_csv(output_path: Path) -> Path:
    df = history_to_dataframe()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def export_history_json(output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(get_history(), f, indent=2, default=str)
    return output_path
