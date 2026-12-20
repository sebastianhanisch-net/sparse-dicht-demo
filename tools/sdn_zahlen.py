"""Druckt die Kennzahlen der vorgerechneten Tabelle (Hilfe beim Schreiben der README; die Aussagen prüft tests/test_claims.py). Aufruf: tools/py tools/sdn_zahlen.py"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sdn_precomputed as P  # noqa: E402
import sdn_urteile as U  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
print("Zellen:", len(P.tabelle()["zellen"]))
for p in (0.0, 0.1, 0.2):
    for n in (6, 8, 10, 12):
        a = P.verh_verhaeltnis(n, p, "normal")
        b = P.verh_verhaeltnis(n, p, "optimistisch")
        c = P.verh_verhaeltnis(n, p, "dicht-100")
        print(f"p={p} N={n} normal {a['punkt']:.2f} [{a['unten']:.2f};{a['oben']:.2f}] u1 {a['ueber1']} u2 {a['ueber2']} | opt {b['punkt']:.3f} [{b['unten']:.2f};{b['oben']:.2f}] | dicht-100/spaerlich0 {c['punkt']:.3f}")
for n in (6, 8, 10, 12, 14):
    print("orakel", n, P.orakel(n, 0.0))
print("Q0-Reihe N=10")
for art, pts in P.q0_reihe(10, 0.0).items():
    for q in pts:
        print(art, q["q0"], q["x"], q["median"], q["abbrueche"], q["erst"], q["reihe"])
print("Q0-Reihe N=8")
for art, pts in P.q0_reihe(8, 0.0).items():
    print(art, [(q["q0"], q["median"], q["abbrueche"]) for q in pts])
print("schritt", P.schritt_reihe(10, 0.0))
for n in (8, 10):
    for a in (0.1, 0.25, 0.5, 1.0):
        v = P.alpha_verhaeltnis(n, 0.0, a, "normal")
        print("alpha", n, a, f"{v['punkt']:.2f} [{v['unten']:.2f};{v['oben']:.2f}] u1 {v['ueber1']} u2 {v['ueber2']}")
v = P.alpha_verhaeltnis(10, 0.1, 0.1, "normal")
print("alpha p=0.1 N=10 a=0.1", v)
print(U.verdikt_q0(P.q0_reihe(10, 0.0)))
print(U.verdikt_schritt())
print(U.alpha_text())
print(U.streuung_text())
for z in U.raster_tabelle(0.0):
    print(z)
