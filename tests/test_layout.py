"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben, ausblendbarer Regler behält seinen Wert."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import sdn_constants as C
import sdn_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
pytestmark = pytest.mark.usefixtures("kleine_rechnung")     # Bedienung und Darstellung, keine Zahlen (siehe conftest.py)
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "multiselect", "radio", "toggle", "checkbox", "text_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def _anderer_wert(key, regler):
    if key == "glaube_radio":
        return "pessimistisch"           # „optimistisch“ allein ist selbst eine Voreinstellung
    if key == "groesse_select":
        return 8                         # 6 mit sonst gleichen Werten ist „Kleines Raster“
    spec = P.SETTING_SPECS[key]
    return spec.hi if regler.value != spec.hi else spec.lo


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beim_start_ist_genau_das_erste_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    assert not at.exception


def test_jeder_regler_der_seitenleiste_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
    fehlt = schluessel - set(P.SETTING_SPECS)
    assert not fehlt, f"Regler {sorted(fehlt)} fehlen in SETTING_SPECS"
    assert set(P.SETTING_SPECS) - {"q0_slider"} <= schluessel, "beim Start stehen alle Regler da, außer dem eigenen Anfangswert (nur bei Glaube „eigener Wert“)"
    assert "q0_slider" not in schluessel


@pytest.mark.parametrize("state_key", [k for k in P.SETTING_SPECS if k != "q0_slider"])
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    regler = _regler(at, state_key)
    regler.set_value(_anderer_wert(state_key, regler)).run()
    assert not at.exception
    assert "primary" not in _typen(at).values()
    name = next(iter(C.PRESETS))
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


def test_eigener_anfangswert_erscheint_nur_bei_eigen_und_behaelt_seinen_wert():
    at = _app()
    at.sidebar.radio(key="glaube_radio").set_value("eigen").run()
    assert not at.exception
    at.sidebar.select_slider(key="q0_slider").set_value(-20.0).run()
    at.sidebar.radio(key="glaube_radio").set_value("null").run()
    assert not [w for w in at.sidebar.select_slider if w.key == "q0_slider"]
    at.sidebar.radio(key="glaube_radio").set_value("eigen").run()
    assert at.sidebar.select_slider(key="q0_slider").value == -20.0


def test_permalink_setzt_die_regler():
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in {"n": "8", "g": "eigen", "q0": "-3", "a": "0.1", "p": "0.1", "e": "0.3", "l": "10", "r": "-0.01", "seed": "11"}.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception
    assert at.sidebar.select_slider(key="groesse_select").value == 8
    assert at.sidebar.radio(key="glaube_radio").value == "eigen"
    assert at.sidebar.select_slider(key="q0_slider").value == -3.0
    assert at.sidebar.select_slider(key="alpha_slider").value == 0.1
    assert at.sidebar.select_slider(key="rutschen_slider").value == 0.1
    assert at.sidebar.select_slider(key="eps_slider").value == 0.3
    assert at.sidebar.select_slider(key="laeufe_slider").value == 10
    assert at.sidebar.select_slider(key="schritt_slider").value == -0.01
    assert at.sidebar.number_input(key="seed_input").value == 11
