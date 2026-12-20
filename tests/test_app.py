"""Die App als Ganzes (AppTest): Aufbau, Abschnitte, Expander (per Titel, nicht per Index) und die Laufzeit mit allen Reglern am Maximum in voller Größe (Obergrenze 2000 Episoden, keine Kurzfassung)."""

import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import sdn_constants as C

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _lauf(**query):
    at = AppTest.from_file(APP, default_timeout=600)
    for k, v in query.items():
        at.query_params[k] = v
    t, w = time.process_time(), time.perf_counter()
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at, time.process_time() - t, time.perf_counter() - w


@pytest.fixture(scope="module")
def standard():
    import streamlit as st
    st.cache_resource.clear()
    return _lauf()


def test_aufbau_und_abschnitte(standard):
    at, _, _ = standard
    assert "Belohnung" in at.title[0].value
    ueberschriften = [m.value for m in at.markdown if m.value.startswith("## ")] + [s.value for s in at.subheader]
    for teil in ("1️⃣ Der Versuch", "Was der Roboter nach k Episoden weiß", "Wie schnell wird die Route gut", "Der Anfangswert entscheidet", "Warum das Raster zählt", "Schrittwert statt Schalter", "Wo die Annahmen enden"):
        assert any(teil in u for u in ueberschriften), teil


def test_expander_per_titel(standard):
    at, _, _ = standard
    titel = [e.label for e in at.expander]
    for teil in ("So ist die Demo aufgebaut", "Zahlen zum Versuch", "Beispiel von Hand", "Mathematische Formulierung", "Mehr einstellen"):
        assert any(teil in t for t in titel), teil


def test_standard_zeigt_beide_entwuerfe_in_der_tabelle(standard):
    at, _, _ = standard
    df = at.dataframe[0].value
    assert list(df["Entwurf"]) == [C.ENTWURF_NAMEN["spaerlich"], C.ENTWURF_NAMEN["dicht"]]


def test_alle_regler_am_maximum_unter_zwei_minuten():
    """Raster 10 × 10, 10 Läufe (Maximum), Rutschen 0,2, ε 0,3, α 1,0, Schrittwert 0,05 (Falle, läuft bis zur Obergrenze): die teuerste Einstellung."""
    import streamlit as st
    st.cache_resource.clear()
    at, cpu, wand = _lauf(n="10", l="10", p="0.2", e="0.3", a="1.0", r="0.05", g="eigen", q0="-3")
    assert cpu < 120, f"CPU {cpu:.0f} s, Wanduhr {wand:.0f} s"            # Rechenzeit des Prozesses (unabhängig von der Last anderer Prozesse); Wanduhr nur zur Anzeige
    assert at.dataframe


def test_alle_regler_am_maximum_mit_optimistischem_start_unter_zwei_minuten():
    import streamlit as st
    st.cache_resource.clear()
    at, cpu, wand = _lauf(n="10", l="10", p="0.2", e="0.05", a="0.1", g="null")
    assert cpu < 120, f"CPU {cpu:.0f} s, Wanduhr {wand:.0f} s"
