"""Aussagen: jede Zahl der README steht hier, nachgerechnet über dieselben Funktionen wie die App (`sdn_precomputed`, `sdn_urteile`), und die Stichproben der vorgerechneten Tabelle werden neu gerechnet.

Die Tabelle `sdn_tabellen.json` ist vorgerechnet; dieser Test rechnet Zellen mit demselben Lerner, denselben Labyrinthen und denselben Zufalls-Seeds nach und vergleicht bitweise. Die README-Zahlen
werden aus der Tabelle gebildet und im Text der README gesucht. Keine Zahl steht nur im Text."""

import re
from pathlib import Path

import numpy as np
import pytest

import sdn_constants as C
import sdn_evaluation as E
import sdn_precomputed as P
import sdn_urteile as U
from sdn_ersttreffer import lerne_mit_ersttreffer
from sdn_welt import Belohnung

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8").replace("\u00a0", " ")
PS = (6, 8, 10, 12)


def _z(x, n=1):
    return U.zahl(x, n).replace("\u00a0", " ")


def _enthaelt(text, teil):
    assert teil in text, f"nicht in der README: {teil!r}"


# --- Stichproben der Tabelle neu gerechnet -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("schluessel", [
    "verh|n6|p0.0|spärlich Q0=0", "verh|n6|p0.0|dicht Q0=0", "verh|n6|p0.0|spärlich optimistisch", "verh|n6|p0.0|dicht optimistisch", "verh|n6|p0.0|dicht Q0=-100",
    "verh|n8|p0.1|dicht Q0=0", "q0fein|n10|p0.0|spärlich | Q0=0.01", "schritt|n10|p0.0|Schritt=-0.01 | Q0=0",
])
def test_zelle_der_tabelle_wird_bitgleich_nachgerechnet(schluessel):
    z = P.zelle(schluessel)
    assert z is not None, schluessel
    ws = [E.labyrinth(z["n"], j, 0, z["p"]) for j in range(20)] * 5
    anteile = tuple(z["anteile"]) if "anteile" in z else (0.5, 0.8, 0.9, 0.95)
    r = lerne_mit_ersttreffer(ws, Belohnung(schritt=z["r"], ziel=10.0), seed=z["seed"], q0=z["q0"], alpha=z["alpha"], eps=z["eps"], max_episoden=z["cap"], anteile=anteile)
    assert r["episoden"][-1].tolist() == z["eps95"]
    assert r["ersttreffer"].tolist() == z["ersttreffer"]
    assert [bool(x) for x in r["zensiert"]] == z["zens"]


def test_orakel_der_tabelle_gegen_neu_gerechnetes_q():
    for n in (6, 8):
        z = P.zelle(f"orakel|n{n}|p0.0")
        assert np.allclose([E.q_zufallsweg(E.labyrinth(n, j, 0, 0.0)) for j in range(20)], z["q"], rtol=0, atol=1e-12)


def test_goldene_zahlen_6x6():
    namen = ("spärlich Q0=0", "dicht Q0=0", "spärlich optimistisch", "dicht optimistisch", "dicht Q0=-100")
    assert [P.median(P.verh_zelle(6, 0.0, n)) for n in namen] == [42.0, 22.0, 35.0, 35.0, 40.5]


def test_tabelle_hat_je_zelle_100_laeufe_und_die_erwarteten_reihen():
    zellen = P.tabelle()["zellen"].values()
    assert {z["reihe"] for z in zellen} >= {"verh", "alpha", "eps", "q0", "q0fein", "q0eps", "q0pess", "schritt", "orakel"}
    assert all(len(z["eps95"]) == 100 for z in zellen if z["reihe"] != "orakel")


# --- Befund 1: Verhältnis nach Raster -------------------------------------------------------------------------------------------------------------------

def test_befund_1_rastertabelle_steht_in_der_readme():
    for zeile in U.raster_tabelle(0.0):
        text = "| " + " | ".join(zeile[k].replace("\u00a0", " ") for k in ("Raster", "freie Felder (Median)", "q (Zufallsweg trifft Ziel)", "Wartezeit 1/q (Episoden)", "spärlich (Median Episoden)",
                                                                              "dicht (Median Episoden)", "Verhältnis [95-%-Band]", "Labyrinthe über 1 / über 2", "erster Treffer, spärlich (Median)")) + " |"
        _enthaelt(README, text)


def test_befund_1_alle_labyrinthe_ueber_1():
    for n in PS:
        v = P.verh_verhaeltnis(n, 0.0, "normal")
        assert v["ueber1"] == 20 and v["unten"] > 1.0


def test_befund_1_rutschen_bei_10x10():
    for p, hat in ((0.1, "4,7 [3,5; 6,7]"), (0.2, "4,0 [3,4; 5,2]")):
        v = P.verh_verhaeltnis(10, p, "normal")
        assert f"{_z(v['punkt'])} [{_z(v['unten'])}; {_z(v['oben'])}]" == hat
        _enthaelt(README, hat)


def test_befund_1_q_ist_vom_rutschen_unabhaengig_in_der_tabelle():
    for n in (6, 8, 10, 12, 14):
        qs = [np.array(P.zelle(f"orakel|n{n}|p{p}")["q"]) for p in (0.0, 0.1, 0.2)]
        assert np.allclose(qs[0], qs[1], atol=1e-12) and np.allclose(qs[0], qs[2], atol=1e-12)


def test_befund_1_erster_treffer_ist_ein_teil_der_lernzeit():
    z = P.verh_zelle(10, 0.0, "spärlich Q0=0")
    assert P.zerlegung(z)["erst_median"] == 89.5 and P.median(z) == 417.5
    _enthaelt(README, "bei 10 × 10 fällt er im Median in Episode 89,5, die Messlatte erreicht der spärliche Roboter im Median nach 417,5 Episoden")


# --- Befund 2: gleiche relative Lage heißt dasselbe Verfahren -----------------------------------------------------------------------------------------------

SP, DI = Belohnung(0.0, 10.0), Belohnung(-1.0, 10.0)
AEQUIV_ZELLEN = [(6, 0.0, x) for x in (0.0, 1.0, 3.0, 6.0, 10.0, 20.0, 40.0)] + [(8, 0.0, 0.0), (8, 0.0, 10.0)] + [(6, 0.2, 1.0), (6, 0.2, 20.0)]


def test_befund_2_spaerlich_x_und_dicht_minus_100_plus_10_9_x_laufen_gleich_ab():
    """Spärlich mit Anfangswert x und dicht mit Anfangswert −100 + 10,9 x: bei gleichem Zufalls-Seed gleiche Episodenzahl in 100 von 100 Läufen (Skalenäquivalenz, Y = Q − F)."""
    d = E.entwuerfe(E.Einstellung(glaube="eigen", q0_eigen=3.0))
    assert d["spaerlich"].skala == 10.0 and d["dicht"].skala == 109.0
    for n, p, x in AEQUIV_ZELLEN:
        ws = [E.labyrinth(n, j, 0, p) for j in range(20)] * 5
        a = lerne_mit_ersttreffer(ws, SP, seed=777, q0=x, max_episoden=4000, anteile=(0.95,))
        b = lerne_mit_ersttreffer(ws, DI, seed=777, q0=-100.0 + 10.9 * x, max_episoden=4000, anteile=(0.95,))
        assert int(np.sum(a["episoden"][-1] == b["episoden"][-1])) == 100, (n, p, x)
    _enthaelt(README, f"in **100 von 100 Läufen gleich**, in jeder der {len(AEQUIV_ZELLEN)} geprüften Zellen")


def test_befund_2_relative_lage_u():
    e = E.Einstellung(glaube="optimistisch")
    d = E.entwuerfe(e)
    assert d["spaerlich"].u == pytest.approx(0.3) and d["dicht"].u == pytest.approx(3 / 109)
    assert E.entwuerfe(E.Einstellung(glaube="eigen", q0_eigen=20.0))["dicht"].u == pytest.approx(120 / 109)
    _enthaelt(README, "(u = 20 / 10 = 2,0 gegen 120 / 109 = 1,1)")


def test_befund_2_spannen_sind_seed_rauschen_und_zwei_baender_schliessen_1_aus():
    v = [P.verh_verhaeltnis(n, p, "optimistisch") for n in PS for p in (0.0, 0.1, 0.2)]
    assert len(v) == 12
    assert _z(min(x["punkt"] for x in v), 2) == "0,93" and _z(max(x["punkt"] for x in v), 2) == "1,04"
    assert all(x["unten"] <= 1.0 <= x["oben"] for x in v)
    w = {(n, p): P.verh_verhaeltnis(n, p, "dicht-100") for n in PS for p in (0.0, 0.1, 0.2)}
    assert _z(min(x["punkt"] for x in w.values()), 2) == "0,84" and _z(max(x["punkt"] for x in w.values()), 2) == "1,24"
    ohne_1 = {k: x for k, x in w.items() if not x["unten"] <= 1.0 <= x["oben"]}
    assert set(ohne_1) == {(8, 0.2), (10, 0.2)}
    for (n, p), x in sorted(ohne_1.items()):
        _enthaelt(README, f"{n} × {n}: {_z(x['punkt'], 2)} [{_z(x['unten'], 2)}; {_z(x['oben'], 2)}]")
    _enthaelt(README, "zwischen 0,93 und 1,04 (u = 1) bzw. zwischen 0,84 und 1,24 (u = 0), und alle zwölf Bänder des ersten Paars umschließen 1")
    _enthaelt(README, "reines Rauschen durch den Zufalls-Seed")


# --- Befund 3: Anfangswert-Reihe --------------------------------------------------------------------------------------------------------------------------

def _zelle_text(pkt):
    if pkt["abbrueche"] * 2 >= pkt["laeufe"]:
        return f"10 000 ({pkt['abbrueche']})"
    return U.kurz(pkt["median"])


def test_befund_3_tabelle_stimmt_zeile_fuer_zeile():
    reihe = P.q0_reihe(10, 0.0)
    erwartet = {}
    for art, idx in (("spaerlich", 0), ("dicht", 1)):
        for pkt in reihe[art]:
            erwartet.setdefault(round(pkt["q0"], 6), ["–", "–"])[idx] = _zelle_text(pkt)
    zeilen = {}
    gefunden = False
    for zeile in README.splitlines():
        if zeile.startswith("| Anfangswert | spärlich"):
            gefunden = True
            continue
        if gefunden and zeile.startswith("|---"):
            continue
        if gefunden and zeile.startswith("| "):
            a, s, d = [c.strip() for c in zeile.strip("|").split("|")]
            zeilen[round(float(a.replace("−", "-").replace(",", ".")), 6)] = [s, d]
        elif gefunden:
            break
    assert zeilen == erwartet


def test_befund_3_darunter_genau_darauf_knapp_darueber():
    k = U.q0_kennzahlen(P.q0_reihe(10, 0.0))
    ab = [p["abbrueche"] for p in k["unter"]]
    assert len(k["unter"]) == 7 and min(ab) == 87 and max(ab) == 98
    assert P.median(P.zelle("q0|n10|p0.0|spärlich | Q0=0")) == 425.0 and P.median(P.zelle("q0|n10|p0.0|dicht | Q0=-100")) == 420.0
    knapp = [p["median"] for art in ("spaerlich", "dicht") for p in P.q0_reihe(10, 0.0)[art] if 0 < p["x"] < 0.3 + 1e-6]
    assert (min(knapp), max(knapp)) == (58.0, 61.0)
    beste = {art: min(P.q0_reihe(10, 0.0)[art], key=lambda p: p["median"]) for art in ("spaerlich", "dicht")}
    assert (beste["spaerlich"]["median"], beste["spaerlich"]["q0"]) == (59.5, 0.01) and (beste["dicht"]["median"], round(beste["dicht"]["q0"], 6)) == (58.0, -99.7)
    for teil in ("(7 gemessene Anfangswerte unter dem Ruhewert) erreichten 87 bis 98 von 100", "Median 425 und 420 Episoden", "zwischen 58 und 61", "spärlich 59,5 (Anfangswert 0,01), dicht 58 (Anfangswert −99,7)"):
        _enthaelt(README, teil)


def test_befund_3_fenster_ist_unsymmetrisch():
    r = P.q0_reihe(10, 0.0)
    dicht = [p["median"] for p in r["dicht"] if -90 <= p["q0"] <= 6]
    spaerlich = [p["median"] for p in r["spaerlich"] if 1 <= p["q0"] <= 6]
    assert (min(dicht), max(dicht)) == (59.0, 80.0) and (min(spaerlich), max(spaerlich)) == (60.0, 62.0)
    med = {(a, p["q0"]): p["median"] for a in ("spaerlich", "dicht") for p in r[a]}
    assert med[("spaerlich", 20.0)] == 710.0 and med[("dicht", 20.0)] == 210.0 and med[("spaerlich", 10.0)] == 120.0 and med[("spaerlich", 1.0)] == 60.0
    for teil in ("von −90 bis 6 flach (59 bis 80)", "Anfangswert 1 bis 6: 60 bis 62", "Anfangswert 20: 710 gegen dicht 210", "spärlich Anfangswert 10: 120, Anfangswert 1: 60"):
        _enthaelt(README, teil)


def test_befund_3_kleines_raster_8x8():
    r = P.q0_reihe(8, 0.0)
    sp = {p["q0"]: p for p in r["spaerlich"]}
    di = {round(p["q0"], 6): p for p in r["dicht"]}
    assert (sp[0.0]["median"], sp[1.0]["median"], di[-100.0]["median"], di[0.0]["median"], di[-110.0]["abbrueche"]) == (157.5, 38.0, 160.0, 43.5, 71)
    _enthaelt(README, "spärlich 157,5 bei Anfangswert 0 gegen 38 bei Anfangswert 1; dicht 160 bei −100 gegen 43,5 bei Anfangswert 0; dicht −110: 71 von 100 Läufen ohne Messlatte")


def test_befund_3_gleichstandstoleranz_reicht_bis_3e8_und_nicht_bis_2e7():
    sp = {q: P.median(P.zelle(f"q0eps|n10|p0.0|spärlich | Q0={q:g}")) for q in (1e-8, 3e-8, 1e-7, 1e-6)}
    di = {q: P.median(P.zelle(f"q0eps|n10|p0.0|dicht | Q0=-100+{q:g}")) for q in (1e-8, 3e-8, 1e-7, 1e-6)}
    null_sp = P.median(P.zelle("q0|n10|p0.0|spärlich | Q0=0"))
    null_di = P.median(P.zelle("q0|n10|p0.0|dicht | Q0=-100"))
    for q in (1e-8, 3e-8):                                # wie der Ruhewert: weit näher an ihm als an 10⁻⁷
        assert abs(sp[q] - null_sp) < abs(sp[1e-7] - null_sp) / 3 and abs(di[q] - null_di) < abs(di[1e-7] - null_di) / 3
    assert sp[1e-7] < 0.3 * null_sp and di[1e-7] < 0.3 * null_di            # ab 10⁻⁷ schon schnell
    assert 1e-9 / (0.5 * (1 - C.GAMMA)) == pytest.approx(2e-7, rel=1e-9)
    _enthaelt(README, f"Median {U.kurz(sp[1e-8])} und {U.kurz(sp[3e-8])} (wie der Ruhewert, {U.kurz(null_sp)}), bei 10⁻⁷ nur noch {U.kurz(sp[1e-7])}, bei 10⁻⁶ {U.kurz(sp[1e-6])}")
    _enthaelt(README, f"{U.kurz(di[1e-8])}, {U.kurz(di[3e-8])}, {U.kurz(di[1e-7])}, {U.kurz(di[1e-6])}")
    _enthaelt(README, "bis etwa 3·10⁻⁸ über dem Ruhewert, nicht bis 2·10⁻⁷")


def test_befund_3_falle_haengt_von_alpha_und_epsilon_ab():
    """Live-Versuch (Obergrenze 2000, 10 Labyrinthe, spärlich mit Anfangswert −3, Zufalls-Seed 0) über die Funktionen der App."""
    def abbrueche(n, alpha, eps):
        e = E.Einstellung(n=n, alpha=alpha, eps=eps, laeufe=10, seed=0, glaube="eigen", q0_eigen=-3.0)
        return E.kennzahlen(E.lerne_live(e, "spaerlich"))["abbrueche"]
    a = {k: abbrueche(*k) for k in ((6, 0.5, 0.1), (10, 0.5, 0.1), (6, 1.0, 0.3), (8, 1.0, 0.3), (10, 1.0, 0.3))}
    assert a == {(6, 0.5, 0.1): 6, (10, 0.5, 0.1): 10, (6, 1.0, 0.3): 0, (8, 1.0, 0.3): 1, (10, 1.0, 0.3): 5}
    _enthaelt(README, "bei α = 0,5 und ε = 0,1 in 6 × 6 sechs von 10 und in 10 × 10 zehn von 10 Läufen die Messlatte nicht, bei α = 1,0 und ε = 0,3 in 6 × 6 null von 10, in 8 × 8 einer von 10 und in 10 × 10 fünf von 10")


def test_drei_mediane_derselben_zelle_stehen_in_der_readme():
    assert P.median(P.verh_zelle(10, 0.0, "spärlich Q0=0")) == 417.5 and P.median(P.zelle("q0|n10|p0.0|spärlich | Q0=0")) == 425.0
    assert {z["r"]: z for z in P.schritt_reihe(10, 0.0)}[0.0]["median"] == 370.0
    _enthaelt(README, "417,5 hier, 425 in Befund 3, 370 in Befund 4")


# --- Befund 4: Schrittwert -----------------------------------------------------------------------------------------------------------------------------------

def test_befund_4_schrittwert():
    r = {z["r"]: z for z in P.schritt_reihe(10, 0.0)}
    assert [r[x]["median"] for x in (-1.0, -0.5, -0.1, -0.01, 0.0)] == [71.0, 66.0, 61.5, 60.0, 370.0]
    assert (r[0.01]["abbrueche"], r[0.05]["abbrueche"]) == (97, 95) and r[0.01]["median"] == 10000.0
    _enthaelt(README, "bei Schrittwert −1: 71, −0,5: 66, −0,1: 61,5, −0,01: 60, 0: 370, +0,01: 10 000 (97 von 100 ohne Messlatte), +0,05: 10 000 (95 von 100)")
    _enthaelt(README, "derselbe Fall steht in Befund 3 mit anderen Seeds bei 425")


# --- Befund 5: α --------------------------------------------------------------------------------------------------------------------------------------------

def test_befund_5_alpha_tabelle():
    for n in (6, 8, 10):
        for a in C.ALPHAS:
            v = P.alpha_verhaeltnis(n, 0.0, a, "normal")
            zeile = f"| {n} × {n} | {_z(a, 2).rstrip('0').rstrip(',') if a != 1.0 else '1'} | {_z(v['punkt'], 2)} [{_z(v['unten'], 2)}; {_z(v['oben'], 2)}] | {v['ueber1']} / {v['ueber2']} von 20 |"
            _enthaelt(README, zeile)


def test_befund_5_vorzeichen_bei_alpha_0_1_und_groessenaussage_ab_0_25():
    v = {n: P.alpha_verhaeltnis(n, 0.0, 0.1, "normal") for n in (6, 8, 10)}
    assert U.klasse_verhaeltnis(v[6]) == "schneller" and U.klasse_verhaeltnis(v[8]) == "gleich" and U.klasse_verhaeltnis(v[10]) == "langsamer"
    for a in (0.25, 0.5, 1.0):
        r = [P.alpha_verhaeltnis(n, 0.0, a, "normal") for n in (6, 8, 10)]
        assert all(x["unten"] > 1.0 for x in r), a
        assert r[0]["punkt"] < r[1]["punkt"] < r[2]["punkt"], a
    assert _z(P.alpha_verhaeltnis(6, 0.0, 0.25, "normal")["punkt"], 2) == "1,34"
    _enthaelt(README, "Bei α = 0,1 kehrt sich das Vorzeichen mit dem Raster um: 6 × 6: 0,67 [0,60; 0,78], spärlich ist schneller (Band unter 1); 8 × 8: 0,94 [0,75; 1,22], gleichauf; 10 × 10: 1,41 [1,26; 1,64], spärlich langsamer.")
    _enthaelt(README, "(6 × 6, α = 0,5 hat in der α-Reihe 1,81 [1,50; 2,15], in der Verhältnistabelle 1,9 [1,6; 2,3]")
    for teil in (U.alpha_text(),):
        assert "6 × 6 0,67" in teil.replace("\u00a0", " ") and "spärlich schneller" in teil


# --- Texte der App und Voraussetzungen ----------------------------------------------------------------------------------------------------------------------

def test_grenzen_der_readme_sind_die_der_app():
    _enthaelt(README, C.GRENZEN_MARKDOWN.strip())


def test_handbeispiel_zahlen():
    md = C.HANDBEISPIEL_MARKDOWN
    for teil in ("1\\,607\\,521 / 16\\,777\\,216", "1{,}106", "2{,}475", "7{,}5", "1{,}4775", "6{,}75", "-73{,}0225", "-18{,}25", "-45{,}5", "9{,}9", "7{,}91", "-0{,}5", "4{,}5"):
        assert teil in md, teil
    assert 1607521 / 16777216 == pytest.approx(0.0958, abs=1e-4) and 1 / (1 - 1607521 / 16777216) == pytest.approx(1.106, abs=1e-3)


def test_voraussetzungen_stehen_in_der_readme():
    for teil in ("tabellarisches Q-Learning", "α = 0,5", "ε = 0,1", "γ = 0,99", "100 Läufe", "Messlatte 95 %", "Kein Satz über spärliche Belohnung allgemein"):
        _enthaelt(README, teil)


def test_keine_unbelegten_quellenaussagen():
    """Nur gelesene Quellen (QUELLEN-01): Sutton/Barto 17.4 und Singh u. a. 2010 dürfen genannt werden; Koenig/Simmons nur in der App mit ihren Voraussetzungen; nie Altman, Dewey, Vamplew, Ng-Vorzeichen."""
    alles = README + C.MATHE_MARKDOWN
    for name in ("Altman", "Dewey", "Vamplew"):
        assert name not in alles
    assert "Koenig" not in README
    assert "nicht gelesen" not in C.MATHE_MARKDOWN
    for teil in ("deterministischer Zustandsraum", "Lernrate 1", "gierige Wahl", "ersten Erreichen eines Ziels"):
        assert teil in C.MATHE_MARKDOWN
