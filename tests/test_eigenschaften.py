"""Eigenschaften (Schicht §5): Aussagen, die aus der Konstruktion folgen und nicht an Zahlen hängen.

(b) Die Tabelle bleibt bis zum ersten Zieltreffer bitweise gleich dem Anfangswert, wenn dieser der Ruhewert ist (spärlich 0, dicht −100).
(c) Der erste Zieltreffer ist dann geometrisch mit dem exakten q (robust: viele feste Zufalls-Seeds, eigener Kolmogorow-Smirnow-Test ohne scipy, nie ein Grenzwert an einem Seed).
(d) Negativkontrolle: dicht mit Anfangswert 0 ist nicht geometrisch.
(e) Ein Lauf allein ist bitgleich dem Lauf im Stapel.
(f) Beide Entwürfe haben dieselbe optimale Aktionsmenge.
(l) Gleichstandstoleranz: knapp über dem Ruhewert wirkt wie der Ruhewert; der Ruhewert selbst ist ein Fixpunkt.
Zufall ist überall SplitMix64 (sdn_rng), kein numpy.random; die Seeds sind fest."""

import numpy as np
import pytest

import sdn_evaluation as E
import sdn_lerner as Lr
import sdn_loeser as L
import sdn_welt as W
from sdn_ersttreffer import lerne_mit_ersttreffer

SPAERLICH = W.Belohnung(0.0, 10.0)
DICHT = W.Belohnung(-1.0, 10.0)


def ks_p_uniform(u) -> float:
    """p-Wert des Kolmogorow-Smirnow-Tests auf Gleichverteilung in [0, 1] (asymptotische Verteilung der Kolmogorow-Statistik, ohne scipy)."""
    x = np.sort(np.asarray(u, dtype=float))
    n = len(x)
    i = np.arange(1, n + 1)
    d = max(float(np.max(i / n - x)), float(np.max(x - (i - 1) / n)))
    lam = (np.sqrt(n) + 0.12 + 0.11 / np.sqrt(n)) * d
    k = np.arange(1, 101)
    return float(min(1.0, max(0.0, 2.0 * np.sum((-1.0) ** (k - 1) * np.exp(-2.0 * k ** 2 * lam ** 2)))))


def _pit(ersttreffer, qs, v):
    """Randomisierte Wahrscheinlichkeits-Integral-Transformation: für Läufe mit je eigenem q ist der erste Treffer geometrisch; die Werte F(k−1) + v (F(k) − F(k−1)) sind dann gleichverteilt."""
    k = np.asarray(ersttreffer, dtype=float)
    f1, f2 = 1 - (1 - qs) ** (k - 1), 1 - (1 - qs) ** k
    return f1 + v * (f2 - f1)


def _tabelle_bis_zum_treffer(welten, bel, q0, seed, laeufe):
    r = lerne_mit_ersttreffer(welten, bel, seed=seed, q0=q0, max_episoden=3000, anteile=(1.5,), bis_ersttreffer=True)
    geprueft = 0
    for lauf in laeufe:
        k = int(r["ersttreffer"][lauf])
        if k <= 1 or k > 3000:
            continue
        r3 = Lr.lerne([welten[lauf]], bel, seed=seed, lauf_ids=[lauf], q0=q0, max_episoden=k - 1, stop=False)
        assert np.all(r3["Q"][: welten[lauf].n] == q0), (lauf, k)
        geprueft += 1
    return geprueft


@pytest.mark.parametrize("n,p", [(6, 0.0), (6, 0.1), (8, 0.0)])
def test_b_tabelle_bleibt_bis_zum_ersten_treffer_gleich_dem_ruhewert(n, p):
    welten = [E.labyrinth(n, j, 3, p) for j in range(6)] * 2
    geprueft = 0
    for bel, q0 in ((SPAERLICH, 0.0), (DICHT, -100.0)):
        geprueft += _tabelle_bis_zum_treffer(welten, bel, q0, 77 + n, range(len(welten)))
    assert geprueft >= 4


def _geometrie_pruefung(bel, q0, seeds=10):
    """(Seeds mit KS-p < 0,05, gemeinsames Mittel, Erwartung 1/q gemittelt, Standardfehler des gemeinsamen Mittels) für N = 6, p = 0, 20 Labyrinthe × 100 Läufe je Seed."""
    import sdn_rng as rng

    ws20 = [E.labyrinth(6, j, 0, 0.0) for j in range(20)]
    q = np.array([E.q_zufallsweg(w) for w in ws20])
    qs = np.tile(q, 100)
    ps, ms = [], []
    for i in range(seeds):
        seed = 12_800_000 + i
        r = lerne_mit_ersttreffer(ws20 * 100, bel, seed=seed, q0=q0, max_episoden=3000, anteile=(1.5,), bis_ersttreffer=True)
        k = np.asarray(r["ersttreffer"], dtype=float)
        v = rng.uniform(seed + 1, rng.STROM_DATEN, np.arange(k.size), 0)
        ps.append(ks_p_uniform(_pit(k, qs, v)))
        ms.append(float(k.mean()))
    erw = float(np.mean(1 / q))
    se = float(np.sqrt(np.mean((1 - qs) / qs ** 2) / len(qs) / seeds))
    return sum(p < 0.05 for p in ps), float(np.mean(ms)), erw, se


@pytest.mark.parametrize("bel,q0", [(SPAERLICH, 0.0), (DICHT, -100.0)])
def test_c_erster_treffer_ist_geometrisch_robust_ueber_viele_seeds(bel, q0):
    """10 feste Seeds à 2000 Läufe: höchstens 2 von 10 mit KS-p < 0,05 und das gemeinsame Mittel innerhalb von 3 Standardfehlern von 1/q. Kein Test an einem einzelnen Seed oder einer p-Schwelle
    (der Plan hat gemessen: 0 von 20 Seeds unter 0,05, kleinstes p 0,093; bei exakter Geometrie sind 3 oder mehr von 10 unter 0,05 mit 5 % je Seed nur zu rund 1 % zu erwarten)."""
    kleine, mittel, erw, se = _geometrie_pruefung(bel, q0)
    assert kleine <= 2, f"{kleine} von 10 Seeds mit KS-p < 0,05"
    assert abs(mittel - erw) < 3 * se, (mittel, erw, se)


def test_c2_eigenes_ks_trennt_gleichverteilung_von_verschobener_verteilung():
    """Prüfung des eigenen KS-Tests an Stichproben mit bekannter Antwort (SplitMix64-Ziehungen)."""
    import sdn_rng as rng

    u = rng.uniform(5, 51, np.arange(2000), 0)
    assert ks_p_uniform(u) > 0.01
    assert ks_p_uniform(u ** 1.5) < 0.05
    assert ks_p_uniform(np.full(500, 0.5)) < 1e-6


def test_c3_gleicher_seed_gleiche_ersttreffer_fuer_spaerlich_und_dicht_auf_dem_ruhewert():
    welten = [E.labyrinth(6, j, 0, 0.0) for j in range(10)] * 5
    a = lerne_mit_ersttreffer(welten, SPAERLICH, seed=12_800_000, q0=0.0, max_episoden=3000, anteile=(1.5,), bis_ersttreffer=True)
    b = lerne_mit_ersttreffer(welten, DICHT, seed=12_800_000, q0=-100.0, max_episoden=3000, anteile=(1.5,), bis_ersttreffer=True)
    assert np.array_equal(a["ersttreffer"], b["ersttreffer"])


def test_d_negativkontrolle_dicht_mit_nullstart_ist_nicht_geometrisch():
    """Mit Anfangswert 0 über dem Ruhewert −100 probiert der dichte Roboter systematisch: das Mittel des ersten Treffers liegt weit unter 1/q (Plan: unter 0,6 · 1/q)."""
    welten = [E.labyrinth(6, j, 0, 0.0) for j in range(20)] * 20
    qs = np.array([E.q_zufallsweg(w) for w in welten])
    r = lerne_mit_ersttreffer(welten, DICHT, seed=12_800_000, q0=0.0, max_episoden=3000, anteile=(1.5,), bis_ersttreffer=True)
    assert float(np.mean(r["ersttreffer"])) < 0.6 * float(np.mean(1.0 / qs))


def test_e_lauf_allein_gleich_lauf_im_stapel():
    welten = [E.labyrinth(6, j, 0, 0.1) for j in range(4)]
    stapel = Lr.lerne(welten, DICHT, seed=31, q0=0.0, max_episoden=40, stop=False)
    for i in range(4):
        allein = Lr.lerne([welten[i]], DICHT, seed=31, lauf_ids=[i], q0=0.0, max_episoden=40, stop=False)
        assert np.array_equal(allein["Q"][0, : welten[i].n], stapel["Q"][i, : welten[i].n])


@pytest.mark.parametrize("n,p", [(6, 0.0), (8, 0.0), (6, 0.1), (8, 0.2)])
def test_f_beide_entwuerfe_haben_dieselbe_optimale_aktionsmenge(n, p):
    for j in range(6):
        welt = E.labyrinth(n, j, 0, p)
        ms = L.optimale_menge(L.politik_iteration(welt, SPAERLICH).Q)
        md = L.optimale_menge(L.politik_iteration(welt, DICHT).Q)
        frei = ~welt.endzustand
        assert np.array_equal(ms[frei], md[frei]), (n, p, j)


def test_l_ruhewert_ist_fixpunkt_und_knapp_darueber_wirkt_wie_der_ruhewert():
    """Spärlich, 8 × 8: Anfangswert 1e-8 über dem Ruhewert 0 liegt innerhalb der Gleichstandstoleranz (Median der Episoden näher am Ruhewert-Lauf als am Anfangswert 1e-6 darüber),
    und der Ruhewert selbst lässt die Tabelle bis zum ersten Treffer exakt unverändert (siehe test_b)."""
    welten = [E.labyrinth(8, j, 0, 0.0) for j in range(10)] * 3
    med = {}
    for q0 in (0.0, 1e-8, 1e-6):
        r = lerne_mit_ersttreffer(welten, SPAERLICH, seed=5_100, q0=q0, max_episoden=4000, anteile=(0.95,))
        med[q0] = float(np.median(r["episoden"][-1]))
    assert abs(med[1e-8] - med[0.0]) < abs(med[1e-6] - med[0.0]) or med[1e-8] == med[0.0]
    assert med[1e-6] < med[0.0]


def test_ruhewert_formel_und_klassen():
    assert E.ruhewert(0.0) == 0.0 and E.ruhewert(-1.0) == -100.0 and E.ruhewert(-0.01) == -1.0 and E.ruhewert(0.05) == 5.0
    assert E.klasse(0.0, 0.0) == "auf" and E.klasse(-100.0, -100.0) == "auf"
    assert E.klasse(3.0, 0.0) == "ueber" and E.klasse(-97.0, -100.0) == "ueber"
    assert E.klasse(-3.0, 0.0) == "unter" and E.klasse(-103.0, -100.0) == "unter"
    assert E.klasse(1e-9, 0.0) == "auf"


def test_dasselbe_labyrinth_fuer_beide_entwuerfe_und_jede_welt_ist_loesbar():
    for n in (6, 8, 10):
        for j in range(10):
            welt = E.labyrinth(n, j, 0, 0.0)
            assert welt.start != welt.ziel
            assert E.optimum_start(welt, SPAERLICH) > 0
            assert E.q_zufallsweg(welt) > 0
