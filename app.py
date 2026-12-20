"""Spärlich oder dicht? Lernt der Roboter langsamer, wenn es nur am Ziel eine Belohnung gibt? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Zweites Stück der Reihe „Reward Design: Die Belohnung ist die Stellschraube“. Ein Lagerroboter lernt per Q-Learning den Weg durch ein Labyrinth aus Regalen; die Belohnung ist spärlich (nur am Ziel) oder dicht (Abzug je Schritt).

Lauffähig mit: streamlit run app.py
"""

import os

# BLAS auf einen Thread: vor dem ersten numpy-Import setzen (danach wirkt es nicht mehr). Der Löser der Messlatte ist bei Überbuchung der Kerne sonst um ein Vielfaches langsamer.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

from dataclasses import astuple, replace  # noqa: E402

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

import sdn_constants as C  # noqa: E402
import sdn_evaluation as E  # noqa: E402
import sdn_precomputed as P  # noqa: E402
import sdn_urteile as U  # noqa: E402
import sdn_visualization as V  # noqa: E402
from sdn_layout import dunkles_design, kopf_css  # noqa: E402
from sdn_presets import (  # noqa: E402
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    merke,
    randomize_seed,
    seed_widget,
    sidebar_presets,
    sync_query_params,
    wert,
)

st.set_page_config(page_title="Spärlich oder dicht? – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=24)
def _live(felder: tuple, name: str):
    return E.lerne_live(E.Einstellung(*felder), name)


@st.cache_resource(show_spinner=False, max_entries=24)
def _karte(felder: tuple, name: str, k: int):
    return E.wertkarte(E.Einstellung(*felder), name, k)


def _zahl_regler(v):
    return U.minus(v, 0 if float(v).is_integer() else 2)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in sdn_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🎯 Lernt der Roboter langsamer, wenn es nur am Ziel eine Belohnung gibt?")
st.markdown(
    """
Ein Lagerroboter lernt durch Ausprobieren den Weg durch ein Labyrinth aus Regalen (tabellarisches **Q-Learning**). Die Belohnung kann **spärlich** sein (+10 nur am Ziel) oder **dicht** (zusätzlich −1 für jeden Schritt).
Beide bestellen dieselbe beste Route; gefragt ist nur, **wie schnell** der Roboter sie findet. Die Antwort hängt an etwas, das gar nicht zur Belohnung gehört: **was der Roboter anfangs von jedem Feld glaubt.**
Entscheidend ist, ob dieser **Anfangswert** über, genau auf oder unter dem **Ruhewert** liegt, dem Wert, bei dem sich ohne Zieltreffer nichts ändert.
„Median“ heißt hier: die mittlere Zahl, die Hälfte der Läufe war schneller, die andere Hälfte langsamer.

Weiter unten: **Wertkarten**, die **Güte-Kurve**, **der Anfangswert entscheidet**, **das Raster**, der **Schrittwert**, ein **🧮 Beispiel von Hand**, **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

with st.expander("So ist die Demo aufgebaut", expanded=True):
    st.markdown(
        f"""
1. **Das Labyrinth:** quadratisches Raster (6 × 6 bis 10 × 10 live, 12 × 12 nur vorgerechnet), rund {round(100 * C.REGALANTEIL)} % Regale, Start unten links, Ziel oben rechts. Der Roboter wählt Norden, Osten, Süden oder Westen.
2. **Zwei Entwürfe, dieselbe Aufgabe:** **spärlich** (Ziel +{round(C.ZIELWERT)}, sonst 0) und **dicht** (Ziel +{round(C.ZIELWERT)}, jeder Schritt −1; in „Mehr einstellen“ auch kleinere Abzüge). Beide haben dieselbe beste Route. Gemessen wird für beide gleich: Der Roboter hat
   gelernt, sobald seine **gierige Politik** (in jedem Feld die Aktion mit dem größten Wert) mindestens {round(100 * C.MESSLATTE)} % des Optimums erreicht, gerechnet mit der Messbelohnung „nur Ziel +{round(C.ZIELWERT)}“ (γ = {U.zahl(C.GAMMA, 2)}), exakt, nicht per Stichprobe.
3. **Der Anfangswert:** Q-Learning beginnt mit einer Zahl für jedes Feld und jede Aktion. Der **Ruhewert** ist F = Schrittwert / (1 − γ): spärlich 0, dicht −100. Liegt der Anfangswert genau darauf, ändert sich ohne Zieltreffer nichts.
4. **Zwei Rechenwege:** Abschnitte 1 bis 3 rechnen **live** ({C.LIVE_OBERGRENZE} Episoden Obergrenze, danach „nicht erreicht“); Abschnitte 4 bis 6 zeigen eine **vorgerechnete Tabelle** (100 Läufe je Zelle: 20 Labyrinthe × 5 Wiederholungen).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, die aktive Voreinstellung ist hervorgehoben
    st.header("🤖 Der Versuch")
    n = st.select_slider("Rastergröße", options=list(C.GROESSEN_LIVE), format_func=lambda v: f"{v} × {v}", key="groesse_select",
                         help="Je größer das Raster, desto länger dauert der Weg zum ersten Zufallstreffer (Abschnitt 5). 12 × 12 gibt es nur vorgerechnet.")
    glaube = st.radio("Was der Roboter anfangs von jedem Feld glaubt", options=list(C.GLAUBEN), format_func=lambda g: C.GLAUBE_NAMEN[g], key="glaube_radio", help=C.GLAUBE_HILFE)
    if glaube == "eigen":
        seed_widget("q0_slider")
        q0_eigen = st.select_slider("Anfangswert (dieselbe Zahl für beide Entwürfe)", options=list(C.Q0_RASTER), format_func=_zahl_regler, key="q0_slider",
                                    help="Spärlich hat den Ruhewert 0, dicht −100. Die Zahlen liegen auf einem Raster, nie dicht um den Ruhewert: ganz knapp darüber (unter etwa 10⁻⁷) wirkt der Anfangswert wegen der Gleichstandstoleranz noch wie der Ruhewert (Grenzen: Befund 3).")
        merke("q0_slider", q0_eigen)
    else:
        q0_eigen = wert("q0_slider")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1, help="Wählt die Labyrinthe und die Würfe des Lerners.")
    st.button("🎲 Neue Labyrinthe", width="stretch", on_click=randomize_seed)
    with st.expander("Mehr einstellen"):
        alpha = st.select_slider("Schrittweite α", options=list(C.ALPHAS), format_func=lambda v: U.zahl(v, 2), key="alpha_slider",
                                 help="Wie stark ein neuer Eindruck den Wert eines Eintrags verschiebt. Bei kleinem α kann der Unterschied zwischen spärlich und dicht verschwinden oder sich sogar umkehren (Abschnitt 5).")
        rutschen = st.select_slider("Rutschen p", options=list(C.RUTSCHEN), format_func=lambda v: U.zahl(v, 1), key="rutschen_slider",
                                    help="Mit Wahrscheinlichkeit p läuft der Roboter statt der gewählten Richtung in eine der beiden Querrichtungen (je p/2).")
        eps = st.select_slider("Zufallsanteil ε", options=list(C.EPSILONS), format_func=lambda v: U.zahl(v, 2), key="eps_slider", help="Anteil der Schritte, die zufällig gewählt werden.")
        laeufe = st.select_slider("Läufe", options=list(C.LAEUFE), key="laeufe_slider", help="Wie viele Labyrinthe (je ein Lauf) der Live-Versuch rechnet. Mehr Läufe geben ein stabileres Mittel, brauchen aber länger.")
        schritt = st.select_slider("Schrittwert des dichten Entwurfs", options=list(C.SCHRITTABZUEGE), format_func=lambda v: U.minus(v, 2 if abs(v) < 0.1 else 1 if abs(v) < 1 else 0),
                                   key="schritt_slider", help="Der spärliche Entwurf hat 0. Negativ ist ein Abzug je Schritt; ein positiver Wert ist ein Gewinn je Schritt (die Falle des Abschnitts 6).")

sync_query_params({"groesse_select": int(n), "glaube_radio": glaube, "q0_slider": float(q0_eigen), "seed_input": int(seed), "alpha_slider": float(alpha), "rutschen_slider": float(rutschen),
                   "eps_slider": float(eps), "laeufe_slider": int(laeufe), "schritt_slider": float(schritt)})

e = E.Einstellung(n=int(n), p=float(rutschen), alpha=float(alpha), eps=float(eps), laeufe=int(laeufe), seed=int(seed), schritt=float(schritt), glaube=glaube, q0_eigen=float(q0_eigen))
d = E.entwuerfe(e)
felder = astuple(e)

# --- 1. Der Versuch (live) ---------------------------------------------------------------------------------------------------------------------------

st.markdown("## 1️⃣ Der Versuch: spärlich gegen dicht")
with st.spinner("Der Roboter lernt …"):
    res = {name: _live(felder, name) for name in E.ENTWUERFE}
kenn = {name: E.kennzahlen(res[name]) for name in E.ENTWUERFE}
ref = U.referenz(e, d)
st.markdown(f"**Antwort: {U.antwort_satz(d, ref, kenn)}**")

with st.expander("📊 Zahlen zum Versuch"):
    m1, m2, m3, m4 = st.columns(4)
    for spalte, name in ((m1, "spaerlich"), (m2, "dicht")):
        kk = kenn[name]
        spalte.metric(f"Episoden bis zur Messlatte, {C.ENTWURF_KURZ[name]}", U.zahl_episoden(kk),
                      delta=(f"{kk['abbrueche']} von {kk['laeufe']} nicht erreicht" if kk["abbrueche"] else f"Median über {kk['laeufe']} Läufe"), delta_color="off")
    if kenn["spaerlich"]["abbrueche"] == 0 and kenn["dicht"]["abbrueche"] == 0:
        m3.metric("Verhältnis spärlich / dicht", U.zahl(kenn["spaerlich"]["median"] / kenn["dicht"]["median"], 1), delta="Verhältnis der Mediane", delta_color="off")
    else:
        m3.metric("Verhältnis spärlich / dicht", "–", delta="mit Abbrüchen nicht angegeben", delta_color="off")
    m4.metric("Erster Zieltreffer, spärlich", U.zahl_erst(kenn["spaerlich"]), delta="Episode (Median)", delta_color="off")

    tabelle = []
    for name in E.ENTWUERFE:
        dd, kk = d[name], kenn[name]
        tabelle.append({"Entwurf": C.ENTWURF_NAMEN[name], "Schrittwert": U.minus(dd.schritt, 2 if abs(dd.schritt) < 0.1 else 1 if abs(dd.schritt) < 1 else 0), "Ruhewert": U.minus(dd.ruhe), "Anfangswert": U.minus(dd.q0),
                        "Lage": {"auf": "genau darauf", "ueber": "darüber", "unter": "darunter"}[dd.art], "Episoden bis zur Messlatte (Median)": U.zahl_episoden(kk),
                        "nicht erreicht": f"{kk['abbrueche']} von {kk['laeufe']}", "erster Zieltreffer (Median)": U.zahl_erst(kk)})
    st.dataframe(tabelle, hide_index=True, width="stretch")
    st.caption(f"Live-Versuch: {e.laeufe} Läufe, je ein eigenes Labyrinth, Raster {e.n} × {e.n}, α = {U.zahl(e.alpha, 2)}, ε = {U.zahl(e.eps, 2)}, Rutschen p = {U.zahl(e.p, 1)}, Obergrenze {U.zahl(C.LIVE_OBERGRENZE)} Episoden. "
               "Beide Entwürfe sehen dieselben Labyrinthe und dieselben Würfe.")
art, text = U.verdikt_versuch(e, d, kenn, ref)
getattr(st, art)(text)
st.caption(U.referenz_text(ref))
st.caption(U.streuung_text())

st.markdown("---")

# --- 2. Wertkarten ----------------------------------------------------------------------------------------------------------------------------------

st.subheader("🗺️ Was der Roboter nach k Episoden weiß")
k_ep = st.radio("Episoden", options=[0, 10, 30, 100], index=2, horizontal=True, key="k_radio", help="Wie lange der Roboter im ersten Labyrinth (gleich für beide Entwürfe) gelernt hat.")
karten = {name: _karte(felder, name, int(k_ep)) for name in E.ENTWUERFE}
c1, c2 = st.columns(2)
for spalte, name in ((c1, "spaerlich"), (c2, "dicht")):
    kt = karten[name]
    with spalte:
        st.plotly_chart(V.build_wertkarte(kt, f"{C.ENTWURF_NAMEN[name]}, nach {k_ep} Episoden"), width="stretch", key=f"karte_{name}")
        st.caption(U.karten_text(kt))
st.caption("Grau: der Wert des Feldes ist noch genau der Anfangswert. Orange: der Wert ist gesunken, türkis: gestiegen. Ein Feld zählt als „neuer Wert“, wenn sich mindestens einer der vier Einträge geändert hat. "
           "Start (S) unten links, Ziel (Z) oben rechts, Regale dunkelgrau.")

st.markdown("---")

# --- 3. Güte-Kurve ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("📈 Wie schnell wird die Route gut?")
raster = E.guete_raster(C.LIVE_OBERGRENZE)
serien = {C.ENTWURF_NAMEN[name]: dict(kurven=E.guete_kurven(res[name], raster), farbe=C.COLOR_SPAERLICH if name == "spaerlich" else C.COLOR_DICHT) for name in E.ENTWUERFE}
if glaube != "optimistisch":
    e_opt = replace(e, glaube="optimistisch")
    with st.spinner("Rechne die Vergleichslinie …"):
        r_opt = _live(astuple(e_opt), "spaerlich")
    serien["spärlich, ein wenig optimistisch (Vergleich)"] = dict(kurven=E.guete_kurven(r_opt, raster), farbe=C.COLOR_OPTIMISTISCH, gestrichelt=True)
else:
    r_opt = None
st.plotly_chart(V.build_guete(raster, serien, C.LIVE_OBERGRENZE), width="stretch", key="guete")
st.caption("Dünn: einzelne Läufe, kräftig: Median über die Läufe. Die Güte ist der Anteil des Optimums, den die gierige Politik erreichen würde (exakt gerechnet); die Kurve zeigt den bisher höchsten erreichten Anteil. "
           f"Die gestrichelte Linie bei {round(100 * C.MESSLATTE)} % ist die Messlatte. " + U.guete_text(kenn, r_opt, e))

st.markdown("---")

# --- 4. Anfangswert (vorgerechnet) -----------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Der Anfangswert entscheidet")
reihe = P.q0_reihe(10, 0.0)
st.caption(f"Vorgerechnete Tabelle: Raster 10 × 10, α = 0,5, ε = 0,1, kein Rutschen, 100 Läufe je Punkt, Obergrenze {U.zahl(C.Q0_SERIE_OBERGRENZE)} Episoden. Kreuze am oberen Rand: die meisten Läufe erreichten die Messlatte nicht, die Zahl ist die Zahl der Abbrüche.")
st.plotly_chart(V.build_q0_kurve(reihe, C.Q0_SERIE_OBERGRENZE), width="stretch", key="q0kurve")
st.info(U.verdikt_q0(reihe))
st.dataframe(U.q0_tabelle(reihe), hide_index=True, width="stretch", height=420)

st.markdown("---")

# --- 5. Raster und Wartezeit (vorgerechnet) --------------------------------------------------------------------------------------------------------

st.subheader("📏 Warum das Raster zählt")
st.caption(f"Vorgerechnete Tabelle: α = 0,5, ε = 0,1, Rutschen p = {U.zahl(e.p, 1)} (wie in der Seitenleiste), 100 Läufe je Zelle. Band: 95 % aus 2 000 Ziehungen von 20 Labyrinthen mit Zurücklegen.")
zeilen = U.raster_zeilen(e.p)
st.plotly_chart(V.build_raster(zeilen), width="stretch", key="raster")
st.info(U.verdikt_raster(zeilen, e.p))
st.dataframe(U.raster_tabelle(e.p), hide_index=True, width="stretch")
st.markdown("**Und die Schrittweite α?** Bei kleinem α verschwindet der Unterschied:")
st.dataframe(U.alpha_tabelle(), hide_index=True, width="stretch")
st.caption(U.alpha_text())

st.markdown("---")

# --- 6. Schrittwert -------------------------------------------------------------------------------------------------------------------------------

st.subheader("⚖️ Schrittwert statt Schalter „spärlich oder dicht“")
st.caption(f"Vorgerechnete Tabelle: Raster 10 × 10, α = 0,5, ε = 0,1, Anfangswert 0 für alles, Ziel +{round(C.ZIELWERT)}, 100 Läufe je Zeile, Obergrenze {U.zahl(C.Q0_SERIE_OBERGRENZE)} Episoden.")
st.dataframe(U.schritt_tabelle(), hide_index=True, width="stretch")
st.info(U.verdikt_schritt())

st.markdown("---")

with st.expander("🧮 Beispiel von Hand: ein Raster mit 2 × 2 Feldern"):
    st.markdown(C.HANDBEISPIEL_MARKDOWN)

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(C.GRENZEN_MARKDOWN)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(C.MATHE_MARKDOWN)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
