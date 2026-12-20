"""Lesen und Auswerten der vorgerechneten Tabelle `sdn_tabellen.json` (erzeugt von tools/sdn_tabellen.py mit denselben Funktionen wie die App).

Eine Zelle der Tabelle sind 100 Läufe: 20 Labyrinthe (Seeds 9000 + 100 N + j) mal 5 Wiederholungen (Lauf i gehört zu Labyrinth i mod 20). Die Zahl der Episoden bis zur Messlatte steht je Lauf
in `eps95`; Läufe, die die Obergrenze erreicht haben (`zens`), tragen die Obergrenze als Wert (untere Schranke). Bänder: 95-%-Band des Verhältnisses der Mediane aus 2000 Ziehungen
von 20 Labyrinthen mit Zurücklegen (Ziehwürfe aus dem SplitMix64-Strom, kein numpy.random)."""

import functools
import json
from pathlib import Path

import numpy as np

import sdn_rng as rng

DATEI = Path(__file__).with_name("sdn_tabellen.json")
ZIEHUNGEN = 2000


@functools.lru_cache(maxsize=1)
def tabelle() -> dict:
    with open(DATEI, encoding="utf-8") as f:
        return json.load(f)


def zelle(schluessel: str):
    return tabelle()["zellen"].get(schluessel)


def suche(n: int, p: float, schritt: float, q0: float, alpha: float = 0.5, eps: float = 0.1, reihen=None):
    """Erste Zelle mit genau diesen Einstellungen (Rastergröße, Rutschen, Schrittwert, Anfangswert, α, ε), sonst None. Reihenfolge: die Reihen in `reihen`, dann alle."""
    zellen = list(tabelle()["zellen"].values())
    reihenfolge = list(reihen) if reihen is not None else sorted({z["reihe"] for z in zellen})
    for reihe in reihenfolge:
        for z in zellen:
            if z["reihe"] != reihe or "q0" not in z:
                continue
            if (z["n"] == n and abs(z["p"] - p) < 1e-12 and abs(z["r"] - schritt) < 1e-12 and abs(z["q0"] - q0) < 1e-9 and abs(z["alpha"] - alpha) < 1e-12
                    and abs(z["eps"] - eps) < 1e-12):
                return z
    return None


def e95(z: dict) -> np.ndarray:
    return np.asarray(z["eps95"], dtype=float)


def median(z: dict) -> float:
    return float(np.median(e95(z)))


def abbrueche(z: dict) -> int:
    return int(sum(z["zens"]))


def laeufe(z: dict) -> int:
    return len(z["eps95"])


def je_labyrinth(werte) -> np.ndarray:
    """Median der 5 Wiederholungen je Labyrinth (20 Werte)."""
    return np.median(np.asarray(werte, dtype=float).reshape(5, 20), axis=0)


def verhaeltnis(za: dict, zb: dict, seed: int) -> dict:
    """Verhältnis der Mediane der Läufe (a / b) mit 95-%-Band aus 2000 Ziehungen von 20 Labyrinthen mit Zurücklegen und Zahl der Labyrinthe, in denen das Verhältnis der Labyrinth-Mediane
    über 1 bzw. über 2 liegt. Läufe mit Abbruch tragen die Obergrenze: ein Verhältnis mit Abbrüchen ist dann ein Wert für die untere Schranke."""
    A = e95(za).reshape(5, 20)
    B = e95(zb).reshape(5, 20)
    idx = rng.ganzzahl(seed, rng.STROM_DATEN, np.arange(ZIEHUNGEN)[:, None], np.arange(20)[None, :], 20)       # (Z, 20)
    r = np.median(A[:, idx], axis=(0, 2)) / np.median(B[:, idx], axis=(0, 2))
    lab = je_labyrinth(A) / je_labyrinth(B)
    return dict(punkt=float(np.median(A) / np.median(B)), unten=float(np.percentile(r, 2.5)), oben=float(np.percentile(r, 97.5)), ueber1=int((lab > 1).sum()), ueber2=int((lab > 2).sum()),
                im_band=int(((lab >= 0.8) & (lab <= 1.25)).sum()), kleinstes=float(lab.min()), groesstes=float(lab.max()))


# Zuordnung der Zellnamen der Reihe „verh“ (Seeds der Bänder wie in den Vormessungen)
VERH_PAARE = {
    "normal": ("spärlich Q0=0", "dicht Q0=0", 12000),
    "optimistisch": ("spärlich optimistisch", "dicht optimistisch", 12100),
    "dicht-100": ("dicht Q0=-100", "spärlich Q0=0", 12200),
}
ALPHA_PAARE = {
    "normal": ("spärlich Q0=0", "dicht Q0=0", 12300),
    "optimistisch": ("spärlich optimistisch", "dicht optimistisch", 12400),
    "dicht-100": ("dicht Q0=-100", "spärlich Q0=0", 12500),
}


def verh_zelle(n: int, p: float, name: str):
    return zelle(f"verh|n{n}|p{p}|{name}")


def verh_verhaeltnis(n: int, p: float, art: str = "normal") -> dict:
    a, b, basis = VERH_PAARE[art]
    return verhaeltnis(verh_zelle(n, p, a), verh_zelle(n, p, b), basis + n)


def alpha_zelle(n: int, p: float, alpha: float, name: str):
    return zelle(f"alpha|n{n}|p{p}|alpha={alpha} | {name}")


def alpha_verhaeltnis(n: int, p: float, alpha: float, art: str = "normal") -> dict:
    a, b, basis = ALPHA_PAARE[art]
    return verhaeltnis(alpha_zelle(n, p, alpha, a), alpha_zelle(n, p, alpha, b), basis + n)


def messlatten(z: dict) -> dict:
    """Median der Episoden für die Messlatten 50, 80, 90, 95 % (nur Zellen der Reihe „verh“)."""
    return {a: float(np.median(np.asarray(z["eps_anteile"][i], dtype=float))) for i, a in enumerate(z["anteile"])}


def zerlegung(z: dict) -> dict:
    """Wartezeit bis zum ersten Zieltreffer gegen Gesamtzeit: Median des Anteils (erster Treffer / Episoden bis zur Messlatte), Median der Treffer-Episoden, Episoden je Treffer."""
    e = e95(z)
    ers = np.asarray(z["ersttreffer"], dtype=float)
    tr = np.asarray(z["treffer"], dtype=float)
    return dict(erst_median=float(np.median(ers)), anteil=float(np.median(np.minimum(ers, e) / e)), treffer=float(np.median(tr)),
                je_treffer=float(np.median(e / np.maximum(tr, 1))))


def orakel(n: int, p: float) -> dict:
    z = zelle(f"orakel|n{n}|p{p}")
    q = np.asarray(z["q"], dtype=float)
    return dict(median=float(np.median(q)), kleinste=float(q.min()), groesste=float(q.max()), wartezeit=float(np.median(1.0 / q)), zustaende=float(np.median(z["zustaende"])))


def q0_reihe(n: int = 10, p: float = 0.0, schritt_dicht: float = -1.0) -> dict:
    """Punkte der Anfangswert-Kurve: {'spaerlich': [...], 'dicht': [...]}, je Punkt (q0, x = q0 − Ruhewert, Median, Abbrüche, Läufe, erster Treffer), nach x sortiert."""
    aus = {"spaerlich": [], "dicht": []}
    for z in tabelle()["zellen"].values():
        if z.get("reihe") not in ("q0", "q0fein", "q0pess") or z["n"] != n or abs(z["p"] - p) > 1e-12:
            continue
        if abs(z["alpha"] - 0.5) > 1e-12 or abs(z["eps"] - 0.1) > 1e-12:
            continue
        if z["r"] == 0.0:
            art, ruhe = "spaerlich", 0.0
        elif abs(z["r"] - schritt_dicht) < 1e-12:
            art, ruhe = "dicht", round(z["r"] / 0.01, 6) + 0.0
        else:
            continue
        aus[art].append(dict(q0=z["q0"], x=z["q0"] - ruhe, median=median(z), abbrueche=abbrueche(z), laeufe=laeufe(z), erst=float(np.median(z["ersttreffer"])), reihe=z["reihe"], name=z["name"]))
    for art in aus:
        aus[art].sort(key=lambda d: d["x"])
    return aus


def schritt_reihe(n: int = 10, p: float = 0.0) -> list:
    """Reihe „schritt“: Schrittwert r (Ziel +10), Anfangswert 0: [(r, Median, Abbrüche, Läufe)] nach r sortiert."""
    aus = []
    for z in tabelle()["zellen"].values():
        if z.get("reihe") == "schritt" and z["n"] == n and abs(z["p"] - p) < 1e-12:
            aus.append(dict(r=z["r"], median=median(z), abbrueche=abbrueche(z), laeufe=laeufe(z)))
    return sorted(aus, key=lambda d: d["r"])
