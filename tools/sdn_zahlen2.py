"""Messungen nach der Aussagenprüfung (Hilfe beim Schreiben der README; tests/test_claims.py rechnet dasselbe nach). Aufruf: tools/py tools/sdn_zahlen2.py"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402

import sdn_evaluation as E  # noqa: E402
import sdn_precomputed as P  # noqa: E402
import sdn_urteile as U  # noqa: E402
from sdn_ersttreffer import lerne_mit_ersttreffer  # noqa: E402
from sdn_welt import Belohnung  # noqa: E402

SP, DI = Belohnung(0.0, 10.0), Belohnung(-1.0, 10.0)


def gleich(n, p, x, seed=777):
    ws = [E.labyrinth(n, j, 0, p) for j in range(20)] * 5
    a = lerne_mit_ersttreffer(ws, SP, seed=seed, q0=x, max_episoden=4000, anteile=(0.95,))
    b = lerne_mit_ersttreffer(ws, DI, seed=seed, q0=-100.0 + 10.9 * x, max_episoden=4000, anteile=(0.95,))
    return int(np.sum(a["episoden"][-1] == b["episoden"][-1])), float(np.median(a["episoden"][-1])), float(np.median(b["episoden"][-1]))


print("Äquivalenz (identische Läufe von 100):")
for n, p in ((6, 0.0), (8, 0.0), (6, 0.2)):
    for x in (0.0, 1.0, 3.0, 6.0, 10.0, 20.0, 40.0):
        print(n, p, x, gleich(n, p, x))

print("Falle live (10 Labyrinthe, Obergrenze 2000), spärlich Anfangswert -3:")
for n, a, ep in ((6, 0.5, 0.1), (6, 1.0, 0.3), (8, 1.0, 0.3), (10, 1.0, 0.3), (10, 0.5, 0.1), (6, 0.5, 0.3)):
    e = E.Einstellung(n=n, alpha=a, eps=ep, laeufe=10, seed=0, glaube="eigen", q0_eigen=-3.0)
    k = E.kennzahlen(E.lerne_live(e, "spaerlich"))
    print(n, a, ep, "Abbrüche", k["abbrueche"], "von", k["laeufe"], "Median", k["median"])

print("α, 6 × 6:")
for a in (0.1, 0.25, 0.5, 1.0):
    v = P.alpha_verhaeltnis(6, 0.0, a, "normal")
    print(a, f"{v['punkt']:.2f} [{v['unten']:.2f};{v['oben']:.2f}] u1 {v['ueber1']} u2 {v['ueber2']}", P.median(P.alpha_zelle(6, 0.0, a, "spärlich Q0=0")), P.median(P.alpha_zelle(6, 0.0, a, "dicht Q0=0")))
print("Toleranz:")
for z in P.tabelle()["zellen"].values():
    if z["reihe"] == "q0eps":
        print(z["name"], P.median(z), np.mean(z["ersttreffer"]), P.abbrueche(z))
print("Q0=0 spärlich:", P.median(P.zelle("q0|n10|p0.0|spärlich | Q0=0")), np.mean(P.zelle("q0|n10|p0.0|spärlich | Q0=0")["ersttreffer"]), "dicht -100:", P.median(P.zelle("q0|n10|p0.0|dicht | Q0=-100")))
print("Schritt: ", U.verdikt_schritt()[-200:])
