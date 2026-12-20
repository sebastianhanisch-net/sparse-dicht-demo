"""Permalink (Begrenzen), Voreinstellungen und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Der Regler „eigener Anfangswert“ steht nur da, wenn der Glaube „eigener Wert“ gewählt ist. Für ihn gilt das KEPT-Muster (DEMO-PLAYBOOK §3): Permalink und Voreinstellung schreiben den Wert nur
in einen Ablageschlüssel, der Regler liest ihn unmittelbar vor dem Zeichnen (`seed_widget`)."""

import math
import random
from dataclasses import dataclass
from typing import Callable

import streamlit as st

import sdn_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object
    lo: float | None = None
    hi: float | None = None


def _naechster(werte):
    """Auf den nächsten erlaubten Wert einrasten (kleinerer Wert bei Gleichstand)."""
    def cast(value):
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(value)
        return min(werte, key=lambda w: (abs(w - x), w))
    return cast


def _wahl(namen):
    def cast(value):
        s = str(value)
        if s not in namen:
            raise ValueError(value)
        return s
    return cast


SETTING_SPECS = {
    "groesse_select": SettingSpec("n", _naechster(C.GROESSEN_LIVE), C.STANDARD_GROESSE, C.GROESSEN_LIVE[0], C.GROESSEN_LIVE[-1]),
    "glaube_radio": SettingSpec("g", _wahl(C.GLAUBEN), "null"),
    "q0_slider": SettingSpec("q0", _naechster(C.Q0_RASTER), C.STANDARD_Q0_EIGEN, C.Q0_RASTER[0], C.Q0_RASTER[-1]),
    "seed_input": SettingSpec("seed", int, C.STANDARD_SEED, 0, C.SEED_MAX),
    "alpha_slider": SettingSpec("a", _naechster(C.ALPHAS), C.STANDARD_ALPHA, C.ALPHAS[0], C.ALPHAS[-1]),
    "rutschen_slider": SettingSpec("p", _naechster(C.RUTSCHEN), C.STANDARD_RUTSCHEN, C.RUTSCHEN[0], C.RUTSCHEN[-1]),
    "eps_slider": SettingSpec("e", _naechster(C.EPSILONS), C.STANDARD_EPSILON, C.EPSILONS[0], C.EPSILONS[-1]),
    "laeufe_slider": SettingSpec("l", _naechster(C.LAEUFE), C.STANDARD_LAEUFE, C.LAEUFE[0], C.LAEUFE[-1]),
    "schritt_slider": SettingSpec("r", _naechster(C.SCHRITTABZUEGE), C.STANDARD_SCHRITT, min(C.SCHRITTABZUEGE), max(C.SCHRITTABZUEGE)),
}
PRESET_KEYS = {"groesse": "groesse_select", "glaube": "glaube_radio", "q0_eigen": "q0_slider", "seed": "seed_input", "alpha": "alpha_slider", "rutschen": "rutschen_slider",
               "eps": "eps_slider", "laeufe": "laeufe_slider", "schritt": "schritt_slider"}
# Regler, die je nach Glaube ausgeblendet sind: der zuletzt gewählte Wert bleibt in KEPT erhalten
KEPT = {"q0_slider": "_kept_q0_slider"}


def _standard(state_key):
    return SETTING_SPECS[state_key].default


def wert(state_key):
    """Aktueller Wert eines Reglers, auch wenn er gerade ausgeblendet ist."""
    if state_key in st.session_state:
        return st.session_state[state_key]
    if state_key in KEPT and KEPT[state_key] in st.session_state:
        return st.session_state[KEPT[state_key]]
    return _standard(state_key)


def init_session_state_defaults():
    for state_key in SETTING_SPECS:
        if state_key not in KEPT and state_key not in st.session_state:
            st.session_state[state_key] = _standard(state_key)


def seed_widget(state_key):
    """Vor dem Zeichnen eines ausblendbaren Reglers: fehlt sein Zustand, kommt der zuletzt gewählte (oder der Standard-)Wert."""
    if state_key not in st.session_state:
        st.session_state[state_key] = st.session_state.get(KEPT[state_key], _standard(state_key))


def merke(state_key, value):
    st.session_state[KEPT[state_key]] = value


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt und auf erlaubte Werte eingerastet."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            st.session_state[KEPT.get(state_key, state_key)] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler (auch ausgeblendete, dort über KEPT)."""
    for key, state_key in PRESET_KEYS.items():
        value = C.PRESETS[name][key]
        if state_key in KEPT:
            st.session_state[KEPT[state_key]] = value
            st.session_state.pop(state_key, None)
        else:
            st.session_state[state_key] = value


def aktives_preset():
    """Name der Voreinstellung, deren Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos, über alle sichtbaren Regler aus SETTING_SPECS).
    Der eigene Anfangswert zählt nur, wenn der Glaube „eigener Wert“ gewählt ist."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        gleich = True
        for state_key in SETTING_SPECS:
            if state_key == "q0_slider" and wert("glaube_radio") != "eigen":
                continue
            if wert(state_key) != preset[preset_key_of[state_key]]:
                gleich = False
                break
        if gleich:
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; die aktive Voreinstellung ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}", type="primary" if aktiv == name else "secondary")


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
