"""Vorgerechnete Tabellen der Demo (`sdn_tabellen.json`): Läufe mit denselben Funktionen wie die App (`sdn_ersttreffer.lerne_mit_ersttreffer`, Zufall SplitMix64).

Aufruf (ein Prozess, aus dem Demo-Ordner):  tools/py tools/sdn_tabellen.py <reihe> [<reihe> ...]     (ohne Angabe: Liste der Reihen)
  verh      Verhältnis spärlich / dicht: N = 6, 8, 10, 12 x p = 0; 0,1; 0,2 x fünf Einstellungen, alpha 0,5, eps 0,1, Obergrenze 40 000, Messlatten 50/80/90/95 %
  alpha     alpha = 0,1; 0,25; 0,5; 1,0 x fünf Einstellungen (p = 0: N = 8, 10, 6; p = 0,1: N = 10), Obergrenze 20 000
  eps       eps = 0,05; 0,3 (N = 10, p = 0)
  q0        Anfangswert aus einem Gitter, spärlich und dicht (N = 10 und N = 8, p = 0), Obergrenze 10 000
  q0fein    feines Gitter um den Ruhewert (N = 10)
  q0eps     Abstände knapp über dem Ruhewert (Gleichstandstoleranz, N = 10)
  q0pess    dicht knapp unter dem Ruhewert (N = 10)
  schritt   Schrittwert r (Ziel +10), Anfangswert 0 (N = 10)
  orakel    exaktes q des gleichverteilten Zufallswegs (N = 6 bis 14; kein Lerner)
Je Zelle 20 Labyrinthe (Seeds 9000 + 100 N + j) x 5 Wiederholungen = 100 Läufe (Lauf i gehört zu Labyrinth i mod 20). Messlatte: exakt ausgewertete gierige Politik erreicht
mindestens 95 % von V*(Start) der Messbelohnung (nur Ziel +10, gamma 0,99). Abbrüche (Obergrenze erreicht) werden gezählt, bei Abbruch steht die Obergrenze.
Die Seeds der Zellen sind dieselben wie in den Vormessungen (reward-planung, Messreihen 4 und 12): die Zahlen müssen dort wiederkommen. Die Datei wird nach jeder Zelle
fortgeschrieben; eine Zelle mit gleicher Obergrenze wird nicht noch einmal gerechnet."""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # BLAS-Threads VOR dem ersten numpy-Import auf 1

HIER = os.path.dirname(os.path.abspath(__file__))
WURZEL = os.path.dirname(HIER)
sys.path.insert(0, WURZEL)

import numpy as np  # noqa: E402

import sdn_welt as W  # noqa: E402
from sdn_ersttreffer import lerne_mit_ersttreffer  # noqa: E402
from sdn_loeser import ankunft  # noqa: E402

DATEI = os.path.join(WURZEL, "sdn_tabellen.json")
SPAERLICH = W.Belohnung(schritt=0.0, ziel=10.0)
DICHT = W.Belohnung(schritt=-1.0, ziel=10.0)
ANTEILE = (0.5, 0.8, 0.9, 0.95)
EINST = [("spärlich Q0=0", SPAERLICH, 0.0), ("dicht Q0=0", DICHT, 0.0), ("spärlich optimistisch", SPAERLICH, 10.0), ("dicht optimistisch", DICHT, 9.0),
         ("dicht Q0=-100", DICHT, -100.0)]
ALPHAS = (0.1, 0.25, 0.5, 1.0)
EPSS = (0.05, 0.3)
Q0_SPAERLICH = (-100.0, -20.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0, 10.0, 12.0, 20.0, 40.0)
Q0_DICHT = (-200.0, -110.0, -100.0, -90.0, -20.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0, 20.0, 40.0)
MODUS_NR = {"alpha": 1, "eps": 2, "q0": 3, "q0fein": 4, "q0eps": 5, "schritt": 6, "q0pess": 7}
# Zellen, die aus Zeitgründen nicht gerechnet werden (tiefe Fallen; jede braucht rund 150 s bis zur Obergrenze 10 000). Die Zählung der Seeds bleibt wie in den Vormessungen.
AUSLASSEN_NAMEN = {"spärlich | Q0=-100", "spärlich | Q0=-1", "dicht | Q0=-101"}


def labyrinthe(n, p):
    return [W.neue_welt(n, seed=9000 + 100 * n + j, p=p) for j in range(20)]


def zellen_modus(modus, p, n):
    """Liste (Name, Belohnung, q0, alpha, eps, Lauf-Nummer k) wie in den Vormessungen (die Nummer k bestimmt den Seed)."""
    z = []
    if modus == "alpha":
        for a in ALPHAS:
            for name, bel, q0 in EINST:
                z.append((f"alpha={a} | {name}", bel, q0, a, 0.1))
    elif modus == "eps":
        for e in EPSS:
            for name, bel, q0 in EINST:
                z.append((f"eps={e} | {name}", bel, q0, 0.5, e))
    elif modus == "q0":
        voll = (p, n) == (0.0, 10)
        for q in Q0_SPAERLICH:
            if voll or q not in (-100.0, -20.0, -3.0):
                z.append((f"spärlich | Q0={q:g}", SPAERLICH, q, 0.5, 0.1))
        for q in Q0_DICHT:
            if voll or q not in (-200.0, -90.0, -20.0, -3.0):
                z.append((f"dicht | Q0={q:g}", DICHT, q, 0.5, 0.1))
    elif modus == "q0fein":
        for q in (-0.1, 0.01, 0.1, 0.3):
            z.append((f"spärlich | Q0={q:g}", SPAERLICH, q, 0.5, 0.1))
        for q in (-100.1, -99.99, -99.9, -99.7, -99.0, -97.0):
            z.append((f"dicht | Q0={q:g}", DICHT, q, 0.5, 0.1))
    elif modus == "q0eps":
        for q in (1e-8, 1e-7, 1e-6):
            z.append((f"spärlich | Q0={q:g}", SPAERLICH, q, 0.5, 0.1))
        for q in (1e-8, 1e-6):
            z.append((f"dicht | Q0=-100+{q:g}", DICHT, -100.0 + q, 0.5, 0.1))
        # Nachtrag (nach der Aussagenprüfung): angehängt, damit die Nummer k und damit die Zufalls-Seeds der früheren Zellen gleich bleiben
        z.append(("spärlich | Q0=3e-08", SPAERLICH, 3e-8, 0.5, 0.1))
        z.append(("dicht | Q0=-100+3e-08", DICHT, -100.0 + 3e-8, 0.5, 0.1))
        z.append(("dicht | Q0=-100+1e-07", DICHT, -100.0 + 1e-7, 0.5, 0.1))
    elif modus == "schritt":
        for r_ in (-1.0, -0.5, -0.1, -0.01, 0.0, 0.01, 0.05):
            z.append((f"Schritt={r_:g} | Q0=0", W.Belohnung(schritt=r_, ziel=10.0), 0.0, 0.5, 0.1))
    elif modus == "q0pess":
        for q in (-101.0, -103.0):
            z.append((f"dicht | Q0={q:g}", DICHT, q, 0.5, 0.1))
    else:
        raise SystemExit("unbekannter Modus")
    return [(*c, k) for k, c in enumerate(z)]


def plan(reihe):
    """Liste (Schlüssel, Name, Belohnung, q0, alpha, eps, seed, n, p, cap, anteile) für eine Reihe."""
    aus = []
    if reihe == "verh":
        for p in (0.0, 0.1, 0.2):
            for n in (6, 8, 10, 12):
                for k, (name, bel, q0) in enumerate(EINST):
                    aus.append((f"verh|n{n}|p{p}|{name}", name, bel, q0, 0.5, 0.1, 100 * n + int(p * 1000) + k, n, p, 40000, ANTEILE))
        return aus
    auswahl = {
        "alpha": [(0.0, 8), (0.0, 10), (0.1, 10), (0.0, 6)],
        "eps": [(0.0, 10)],
        "q0": [(0.0, 10), (0.0, 8)],
        "q0fein": [(0.0, 10)],
        "q0eps": [(0.0, 10)],
        "q0pess": [(0.0, 10)],
        "schritt": [(0.0, 10)],
    }[reihe]
    cap = {"alpha": 20000, "eps": 20000, "q0": 10000, "q0fein": 10000, "q0eps": 10000, "q0pess": 10000, "schritt": 10000}[reihe]
    for p, n in auswahl:
        for name, bel, q0, a, e, k in zellen_modus(reihe, p, n):
            if reihe in ("q0", "q0fein", "q0pess") and name in AUSLASSEN_NAMEN:
                continue
            sb = 12_000_000 + 100_000 * MODUS_NR[reihe] + 1000 * n + 10 * k + int(round(p * 10))
            aus.append((f"{reihe}|n{n}|p{p}|{name}", name, bel, q0, a, e, sb, n, p, cap, ANTEILE))
    return aus


def lade():
    if os.path.exists(DATEI):
        with open(DATEI, encoding="utf-8") as f:
            return json.load(f)
    return {"meta": {}, "zellen": {}}


def speichere(d):
    tmp = DATEI + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, DATEI)


def rechne_reihe(reihe, d):
    ws_cache = {}
    for schluessel, name, bel, q0, a, e, seed, n, p, cap, anteile in plan(reihe):
        if schluessel in d["zellen"] and d["zellen"][schluessel].get("cap") == cap:
            continue
        if (n, p) not in ws_cache:
            ws_cache[(n, p)] = labyrinthe(n, p) * 5
        ws = ws_cache[(n, p)]
        t0 = time.time()
        r = lerne_mit_ersttreffer(ws, bel, seed=seed, q0=q0, alpha=a, eps=e, max_episoden=cap, anteile=anteile)
        zelle = dict(reihe=reihe, name=name, n=n, p=p, alpha=a, eps=e, r=float(bel.schritt), q0=float(q0), cap=cap, seed=seed, eps95=r["episoden"][-1].tolist(),
                     ersttreffer=r["ersttreffer"].tolist(), treffer=r["treffer"].tolist(), zens=[bool(x) for x in r["zensiert"]], sek=round(time.time() - t0, 1))
        if reihe == "verh":
            zelle["anteile"] = list(anteile)
            zelle["eps_anteile"] = r["episoden"].tolist()
        d["zellen"][schluessel] = zelle
        speichere(d)
        print(f"{schluessel}: Median {np.median(zelle['eps95']):.1f}, Abbrüche {int(sum(zelle['zens']))}, erster Treffer Median {np.median(zelle['ersttreffer']):.1f}, {zelle['sek']:.0f} s", flush=True)


def rechne_orakel(d):
    """Exaktes q: Wahrscheinlichkeit, dass ein gleichverteilter Zufallsweg von 4 (R + C) Schritten das Ziel erreicht, je Labyrinth (20 Labyrinthe je N und p)."""
    gleich = np.full((1, 4), 0.25)
    for p in (0.0, 0.1, 0.2):
        for n in (6, 8, 10, 12, 14):
            schl = f"orakel|n{n}|p{p}"
            if schl in d["zellen"]:
                continue
            ws = labyrinthe(n, p)
            qs = [float(ankunft(w, np.repeat(gleich, w.n, axis=0), w.standard_horizont)[0]) for w in ws]
            d["zellen"][schl] = dict(reihe="orakel", n=n, p=p, q=qs, zustaende=[w.n for w in ws])
            speichere(d)
            print(schl, f"Median q {np.median(qs):.4f}", flush=True)


def main():
    reihen = sys.argv[1:]
    if not reihen:
        print(__doc__)
        return
    d = lade()
    d["meta"] = dict(beschreibung="Vorgerechnete Tabellen der Demo sparse-dicht (erzeugt mit tools/sdn_tabellen.py)", labyrinth_seed="9000 + 100 N + j (j = 0..19), je 5 Wiederholungen",
                     messlatte=0.95)
    for reihe in reihen:
        if reihe == "orakel":
            rechne_orakel(d)
        else:
            rechne_reihe(reihe, d)
    speichere(d)


if __name__ == "__main__":
    main()
