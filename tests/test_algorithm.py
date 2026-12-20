"""Handrechnung: das 2 × 2-Beispiel der App („🧮 Beispiel von Hand“), mit Bruchzahlen und einer eigenen kleinen Schleife ohne den Kern nachgerechnet, dazu die Erweiterung gegen den Kern.

Zellen: A = (0,0) oben links, G = (0,1) Ziel oben rechts, S = (1,0) Start unten links, B = (1,1) unten rechts; keine Regale, kein Rutschen."""

from fractions import Fraction

import numpy as np
import pytest

import sdn_evaluation as E
import sdn_lerner as Lr
import sdn_loeser as L
import sdn_welt as W
from sdn_ersttreffer import lerne_mit_ersttreffer

GAMMA, ALPHA = 0.99, 0.5


@pytest.fixture(scope="module")
def w():
    return W.baue_welt(np.zeros((2, 2), bool), 0.0)


def _ueberleben(t):
    s = [Fraction(1), Fraction(1)]
    for _ in range(2, t + 1):
        s.append(s[-1] - s[-2] / 8)
    return s[t]


def test_zufallsweg_erreicht_das_ziel_wie_von_hand(w):
    assert w.standard_horizont == 16
    assert _ueberleben(16) == Fraction(1607521, 16777216)
    q = E.q_zufallsweg(w)
    assert abs(q - float(1 - _ueberleben(16))) < 1e-12
    assert abs(1.0 / q - 1.1059) < 1e-3


def test_erwartete_schritte_8_6_6(w):
    pi = np.full((w.n, 4), 0.25)
    P = np.einsum("sa,sat->st", pi, w.P)
    nn = [k for k in range(w.n) if k != w.ziel]
    h = np.linalg.solve(np.eye(len(nn)) - P[np.ix_(nn, nn)], np.ones(len(nn)))
    ist = {w.zellen[k]: v for k, v in zip(nn, h)}
    assert abs(ist[(1, 0)] - 8) < 1e-9 and abs(ist[(0, 0)] - 6) < 1e-9 and abs(ist[(1, 1)] - 6) < 1e-9


def _episode(w, Q, r_schritt, r_ziel):
    """Zwei Updates der Folge S --Osten--> B --Norden--> G, zuerst S, dann B (eigene Schleife, ohne Kern)."""
    s, b = w.start, w.zellen.index((1, 1))
    Q = Q.copy()
    Q[s, 1] += ALPHA * (r_schritt + GAMMA * Q[b].max() - Q[s, 1])
    Q[b, 0] += ALPHA * (r_schritt + r_ziel - Q[b, 0])
    return Q


HAND = {   # (Schritt, Anfangswert): (S,O nach 1, B,N nach 1, S,O nach 2, B,N nach 2)
    (0.0, 0.0): (0.0, 5.0, 2.475, 7.5),
    (-1.0, 0.0): (-0.5, 4.5, 1.4775, 6.75),
    (-1.0, 9.0): (8.455, 9.0, None, None),
    (-1.0, -100.0): (-100.0, -45.5, -73.0225, -18.25),
}


@pytest.mark.parametrize("schritt,q0", list(HAND))
def test_q_updates_wie_in_der_tabelle(w, schritt, q0):
    Q0 = np.full((w.n, 4), q0)
    Q1 = _episode(w, Q0, schritt, 10.0)
    Q2 = _episode(w, Q1, schritt, 10.0)
    s1, b1, s2, b2 = HAND[(schritt, q0)]
    s, b = w.start, w.zellen.index((1, 1))
    assert abs(Q1[s, 1] - s1) < 1e-9 and abs(Q1[b, 0] - b1) < 1e-9
    if s2 is not None:
        assert abs(Q2[s, 1] - s2) < 1e-9 and abs(Q2[b, 0] - b2) < 1e-9


def test_optimalwerte_am_start(w):
    assert abs(L.politik_iteration(w, W.Belohnung(0.0, 10.0)).V[w.start] - 9.9) < 1e-9
    assert abs(L.politik_iteration(w, W.Belohnung(-1.0, 10.0)).V[w.start] - 7.91) < 1e-9


def test_nullstart_aendert_sich_bis_zum_ersten_treffer_nicht_spaerlich_und_dicht_auf_dem_ruhewert(w):
    """Spärlich mit Anfangswert 0 und dicht mit Anfangswert −100 (beides der Ruhewert): die Tabelle bleibt bis zum ersten Zieltreffer bitweise gleich dem Anfangswert."""
    for schritt, q0 in ((0.0, 0.0), (-1.0, -100.0)):
        bel = W.Belohnung(schritt, 10.0)
        r = lerne_mit_ersttreffer([w] * 60, bel, seed=123, q0=q0, max_episoden=2000, anteile=(1.5,), bis_ersttreffer=True)
        geprueft = 0
        for lauf in range(60):
            k = int(r["ersttreffer"][lauf])
            if k <= 1:
                continue
            geprueft += 1
            r3 = Lr.lerne([w], bel, seed=123, lauf_ids=[lauf], q0=q0, max_episoden=k - 1, stop=False)
            assert np.all(r3["Q"][: w.n] == q0), (schritt, lauf)
        assert geprueft >= 1


def test_ersttreffer_im_zwei_mal_zwei_raster_hat_die_erwartete_haeufigkeit(w):
    """Erster Treffer in Episode 1 mit Wahrscheinlichkeit q ≈ 0,9042: bei 400 Läufen liegt der Anteil innerhalb von 4 Standardfehlern (breit, kein Grenzfall)."""
    q = E.q_zufallsweg(w)
    r = lerne_mit_ersttreffer([w] * 400, W.Belohnung(0.0, 10.0), seed=123, q0=0.0, max_episoden=2000, anteile=(1.5,), bis_ersttreffer=True)
    anteil = float(np.mean(r["ersttreffer"] == 1))
    assert abs(anteil - q) < 4 * np.sqrt(q * (1 - q) / 400)
