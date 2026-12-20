"""Orakel: die Wahrscheinlichkeit q, dass ein gleichverteilter Zufallsweg von 4 (R + C) Schritten das Ziel trifft, gegen eine unabhängige Verteilungsrechnung (eigene Bewegungsregel, ohne w.P),
und ihre Unabhängigkeit vom Rutschen p (Gleichverteilung über die Aktionen macht die Schrittverteilung gleich, nur die Regale zählen)."""

import numpy as np
import pytest

import sdn_evaluation as E


def _q_unabhaengig(welt) -> float:
    """Verteilung über die Zellen, Schritt für Schritt: jede Richtung mit 1/4; gegen Regal oder Rand bleibt der Roboter stehen; das Ziel schluckt."""
    z, s = welt.zeilen, welt.spalten
    start, ziel = (z - 1, 0), (0, s - 1)
    verteilung = {start: 1.0}
    im_ziel = 0.0
    for _ in range(4 * (z + s)):
        neu = {}
        for (r, c), m in verteilung.items():
            for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
                t = (r + dr, c + dc)
                if not (0 <= t[0] < z and 0 <= t[1] < s) or welt.wand[t]:
                    t = (r, c)
                if t == ziel:
                    im_ziel += m / 4
                else:
                    neu[t] = neu.get(t, 0.0) + m / 4
        verteilung = neu
    return im_ziel


@pytest.mark.parametrize("n", [6, 8, 10])
def test_q_stimmt_mit_der_unabhaengigen_rechnung_ueberein(n):
    for j in range(4):
        welt = E.labyrinth(n, j, 0, 0.0)
        assert E.q_zufallsweg(welt) == pytest.approx(_q_unabhaengig(welt), abs=1e-12)


@pytest.mark.parametrize("n", [6, 8])
def test_q_haengt_nicht_vom_rutschen_ab(n):
    for j in range(4):
        q0 = E.q_zufallsweg(E.labyrinth(n, j, 0, 0.0))
        for p in (0.1, 0.2):
            assert E.q_zufallsweg(E.labyrinth(n, j, 0, p)) == pytest.approx(q0, abs=1e-12)


def test_q_faellt_mit_der_rastergroesse():
    mitte = [np.median([E.q_zufallsweg(E.labyrinth(n, j, 0, 0.0)) for j in range(20)]) for n in (6, 8, 10)]
    assert mitte[0] > mitte[1] > mitte[2]
