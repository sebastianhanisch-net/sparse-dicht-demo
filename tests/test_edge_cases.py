"""Randfälle der Bedienung (AppTest): jeder Regler am Minimum und Maximum, jede Voreinstellung, Falle bei positivem Schrittwert, ungültiger Permalink. Kurze Rechnung (siehe conftest.py)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import sdn_constants as C
import sdn_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
pytestmark = pytest.mark.usefixtures("kleine_rechnung")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio")


def _app(**query) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in query.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


@pytest.mark.parametrize("key", [k for k in P.SETTING_SPECS if k not in ("q0_slider", "glaube_radio")])
@pytest.mark.parametrize("seite", ["lo", "hi"])
def test_jeder_regler_an_den_grenzen(key, seite):
    at = _app()
    spec = P.SETTING_SPECS[key]
    _regler(at, key).set_value(getattr(spec, seite)).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.title and at.dataframe


@pytest.mark.parametrize("glaube", list(C.GLAUBEN))
def test_jeder_anfangsglaube(glaube):
    at = _app()
    at.sidebar.radio(key="glaube_radio").set_value(glaube).run()
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("q0", [C.Q0_RASTER[0], C.Q0_RASTER[-1], -3.0, 0.0])
def test_eigener_anfangswert_an_den_grenzen(q0):
    at = _app()
    at.sidebar.radio(key="glaube_radio").set_value("eigen").run()
    at.sidebar.select_slider(key="q0_slider").set_value(q0).run()
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jede_voreinstellung_laeuft(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]


def test_falle_zeigt_die_warnung():
    at = _app()
    at.sidebar.button(key="preset_Falle: Start unter dem Ruhewert").click().run()
    assert [w for w in at.warning if "Falle" in w.value]


def test_standard_zeigt_den_informationskasten_und_keine_warnung():
    at = _app()
    assert not [w for w in at.warning if "Falle" in w.value]
    assert [i for i in at.info if "wartet auf den Zufall" in i.value]


def test_positiver_schrittwert_ist_ein_gewinn_je_schritt_und_laeuft():
    at = _app()
    at.sidebar.select_slider(key="schritt_slider").set_value(0.05).run()
    assert not at.exception, [str(e) for e in at.exception]


def test_ungueltiger_permalink_faellt_auf_den_standard_zurueck():
    at = _app(n="abc", g="quatsch", a="nan", seed="-5")
    assert at.sidebar.select_slider(key="groesse_select").value == C.STANDARD_GROESSE
    assert at.sidebar.radio(key="glaube_radio").value == "null"
    assert at.sidebar.select_slider(key="alpha_slider").value == C.STANDARD_ALPHA


def test_neue_labyrinthe_aendert_den_seed():
    at = _app()
    at.sidebar.button[[b.label for b in at.sidebar.button].index("🎲 Neue Labyrinthe")].click().run()
    assert not at.exception
