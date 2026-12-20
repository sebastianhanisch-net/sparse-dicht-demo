"""Presets, Permalink (Begrenzen, Einrasten) und das KEPT-Muster des ausblendbaren Reglers."""

import pytest
from streamlit.testing.v1 import AppTest

import sdn_constants as C
import sdn_evaluation as E
import sdn_presets as P


def test_jedes_preset_setzt_jeden_regler_in_den_grenzen():
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert name in C.PRESET_HELP
        assert preset["groesse"] in C.GROESSEN_LIVE and preset["glaube"] in C.GLAUBEN and preset["q0_eigen"] in C.Q0_RASTER
        assert preset["alpha"] in C.ALPHAS and preset["rutschen"] in C.RUTSCHEN and preset["eps"] in C.EPSILONS and preset["laeufe"] in C.LAEUFE
        assert preset["schritt"] in C.SCHRITTABZUEGE and 0 <= preset["seed"] <= C.SEED_MAX


def test_die_presets_sind_verschieden():
    werte = [tuple(sorted((k, str(v)) for k, v in p.items())) for p in C.PRESETS.values()]
    assert len(set(werte)) == len(werte)


def test_voreinstellungen_haben_die_erwartete_lage_der_anfangswerte():
    """Jede Voreinstellung zeigt ihren Fall (exakt bestimmt, kein Messwert)."""
    erwartet = {
        "Standard: Null für alles": ("auf", "ueber"),
        "Ein wenig optimistisch": ("ueber", "ueber"),
        "Falle: Start unter dem Ruhewert": ("unter", "ueber"),
        "Kleiner Schrittabzug": ("auf", "ueber"),
        "Kleines Raster": ("auf", "ueber"),
        "Kleines α": ("auf", "ueber"),
    }
    assert set(erwartet) == set(C.PRESETS)
    for name, (s, d) in erwartet.items():
        p = C.PRESETS[name]
        e = E.Einstellung(n=p["groesse"], p=p["rutschen"], alpha=p["alpha"], eps=p["eps"], laeufe=p["laeufe"], seed=p["seed"], schritt=p["schritt"], glaube=p["glaube"], q0_eigen=p["q0_eigen"])
        ent = E.entwuerfe(e)
        assert (ent["spaerlich"].art, ent["dicht"].art) == (s, d), name


@pytest.mark.parametrize("roh,soll", [("7", 6), ("9", 8), ("11", 10), ("999", 10), ("1", 6)])
def test_groesse_rastet_ein(roh, soll):
    assert P.SETTING_SPECS["groesse_select"].caster(roh) == soll


@pytest.mark.parametrize("roh,soll", [("-102", -103.0), ("-99", -100.0), ("0.4", 0.0), ("1000", 40.0), ("-1000", -110.0)])
def test_anfangswert_rastet_auf_das_gitter_ein(roh, soll):
    spec = P.SETTING_SPECS["q0_slider"]
    assert min(spec.hi, max(spec.lo, spec.caster(roh))) == soll


def test_unsinnige_werte_werden_abgelehnt():
    for key in ("groesse_select", "q0_slider", "alpha_slider", "rutschen_slider", "eps_slider", "laeufe_slider", "schritt_slider"):
        for roh in ("abc", "nan", "inf"):
            with pytest.raises(ValueError):
                P.SETTING_SPECS[key].caster(roh)
    with pytest.raises(ValueError):
        P.SETTING_SPECS["glaube_radio"].caster("vielleicht")


def _lade(erg):
    import streamlit as st

    import sdn_presets as P

    P.load_permalink_settings()
    st.session_state["stale"] = sorted(k for k in P.KEPT if k in st.session_state)
    st.session_state["kept"] = sorted(v for v in P.KEPT.values() if v in st.session_state)
    for k in P.KEPT:
        P.seed_widget(k)
    st.session_state["geseedet"] = [st.session_state[k] == st.session_state[v] for k, v in P.KEPT.items()]


def test_permalink_legt_ausblendbare_regler_nur_in_kept_ab():
    at = AppTest.from_function(_lade, args=(None,))
    at.query_params["q0"] = "-20"
    at.run()
    assert not at.exception
    assert at.session_state["stale"] == []
    assert at.session_state["kept"] == sorted(P.KEPT.values())
    assert all(at.session_state["geseedet"])
    assert at.session_state["q0_slider"] == -20.0


def _preset(name):
    import streamlit as st

    import sdn_presets as P

    P.apply_preset(name)
    st.session_state["stale"] = sorted(k for k in P.KEPT if k in st.session_state)
    for k in P.KEPT:
        P.seed_widget(k)
    st.session_state["geseedet"] = [st.session_state[k] == st.session_state[v] for k, v in P.KEPT.items()]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_legt_ausblendbare_regler_nur_in_kept_ab(name):
    at = AppTest.from_function(_preset, args=(name,))
    at.run()
    assert not at.exception
    assert at.session_state["stale"] == []
    assert all(at.session_state["geseedet"])
