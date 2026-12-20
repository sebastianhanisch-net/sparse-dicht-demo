"""Gemeinsame Pfade und Fixtures. BLAS-Threads stehen vor dem ersten numpy-Import auf 1 (Setzen danach wirkt nicht)."""

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

KURZ_OBERGRENZE = 120     # Episoden der Oberflächentests (statt 2000): geprüft werden Bedienung und Darstellung, keine Zahlen


@pytest.fixture
def kleine_rechnung(monkeypatch):
    """Oberflächentests bedienen dieselbe App, aber jeder Live-Lauf hat höchstens KURZ_OBERGRENZE Episoden. Die Zahlen prüfen die übrigen Tests; der teuerste Fall in voller Größe läuft
    in test_app.py ohne diese Fixture. Der Zwischenspeicher der App wird davor und danach geleert."""
    import streamlit as st

    import sdn_constants as C

    monkeypatch.setattr(C, "LIVE_OBERGRENZE", KURZ_OBERGRENZE)
    st.cache_resource.clear()
    yield KURZ_OBERGRENZE
    st.cache_resource.clear()
