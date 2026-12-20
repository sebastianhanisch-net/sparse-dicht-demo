"""Anbindung der Demo an den Kern: die beiden Entwürfe (spärlich, dicht), Ruhewert und Anfangswerte, Live-Läufe, Wertkarten, Wartezeit-Orakel und Kennzahlen.

Zufall: SplitMix64 (sdn_rng), nie numpy.random. Alle Läufe eines Versuchs sehen dieselben Labyrinthe und dieselben Würfe; die beiden Entwürfe unterscheiden sich nur in der Belohnung,
die der Lerner sieht, und im Anfangswert. Die Messlatte ist für beide dieselbe (nur Ziel +10, kein Schrittabzug, γ = 0,99)."""

from dataclasses import dataclass

import numpy as np

import sdn_constants as C
import sdn_welt as W
from sdn_ersttreffer import lerne_mit_ersttreffer
from sdn_loeser import ankunft

GUETE_ANTEILE = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
ENTWUERFE = ("spaerlich", "dicht")


def ruhewert(schritt: float, gamma: float = C.GAMMA) -> float:
    """Ruhewert F = r / (1 − γ): der Wert, bei dem sich ein Eintrag der Q-Tabelle ohne Zieltreffer nicht ändert (Q = r + γ Q). Auf sechs Stellen gerundet (1 − 0,99 ist in
    Gleitkomma nicht genau 0,01)."""
    return float(round(schritt / (1.0 - gamma), 6)) + 0.0


def klasse(q0: float, ruhe: float) -> str:
    """„auf“ (Anfangswert gleich dem Ruhewert), „ueber“ (optimistisch) oder „unter“ (pessimistisch)."""
    d = q0 - ruhe
    if abs(d) < C.RUHEWERT_TOLERANZ:
        return "auf"
    return "ueber" if d > 0 else "unter"


def anfangswert(glaube: str, ruhe: float, q0_eigen: float) -> float:
    if glaube == "null":
        return 0.0
    if glaube == "optimistisch":
        return float(ruhe + C.Q0_ABSTAND)
    if glaube == "pessimistisch":
        return float(ruhe - C.Q0_ABSTAND)
    if glaube == "eigen":
        return float(q0_eigen)
    raise ValueError("glaube: null | optimistisch | pessimistisch | eigen")


@dataclass(frozen=True)
class Einstellung:
    n: int = C.STANDARD_GROESSE
    p: float = C.STANDARD_RUTSCHEN
    alpha: float = C.STANDARD_ALPHA
    eps: float = C.STANDARD_EPSILON
    laeufe: int = C.STANDARD_LAEUFE
    seed: int = C.STANDARD_SEED
    schritt: float = C.STANDARD_SCHRITT
    glaube: str = "null"
    q0_eigen: float = C.STANDARD_Q0_EIGEN


@dataclass(frozen=True)
class Entwurf:
    name: str
    schritt: float
    ruhe: float
    q0: float
    art: str                     # auf | ueber | unter

    @property
    def skala(self) -> float:
        """Zielschritt minus Ruhewert: der Wert, den der Zielschritt über dem Ruhewert hat (spärlich 10, dicht 109). Das Lernen hängt nur von u = (Anfangswert − Ruhewert) / skala ab."""
        return C.ZIELWERT + self.schritt - self.ruhe

    @property
    def u(self) -> float:
        return (self.q0 - self.ruhe) / self.skala

    @property
    def belohnung(self) -> W.Belohnung:
        return W.Belohnung(schritt=self.schritt, ziel=C.ZIELWERT, gamma=C.GAMMA)


def entwuerfe(e: Einstellung) -> dict:
    """Spärlich: Schritt 0, Ziel +10. Dicht: Schritt = e.schritt (Standard −1), Ziel +10. Beide mit dem Anfangswert, den der Glaube vorschreibt."""
    aus = {}
    for name, schritt in (("spaerlich", 0.0), ("dicht", float(e.schritt))):
        ruhe = ruhewert(schritt)
        q0 = anfangswert(e.glaube, ruhe, e.q0_eigen)
        aus[name] = Entwurf(name, schritt, ruhe, q0, klasse(q0, ruhe))
    return aus


def labyrinth_seed(n: int, j: int, seed: int = 0) -> int:
    return C.LABYRINTH_BASIS + 100 * n + j + 100_000 * seed


def labyrinth(n: int, j: int, seed: int = 0, p: float = 0.0) -> W.Welt:
    return W.neue_welt(n, seed=labyrinth_seed(n, j, seed), anteil=C.REGALANTEIL, p=p)


def lerne_live(e: Einstellung, name: str, obergrenze=None, anteile=GUETE_ANTEILE) -> dict:
    """`e.laeufe` Läufe (je ein eigenes Labyrinth j = 0, 1, …) des Entwurfs `name`; dieselben Würfe für beide Entwürfe."""
    obergrenze = C.LIVE_OBERGRENZE if obergrenze is None else int(obergrenze)
    d = entwuerfe(e)[name]
    ws = [labyrinth(e.n, j, e.seed, e.p) for j in range(e.laeufe)]
    r = lerne_mit_ersttreffer(ws, d.belohnung, seed=C.LERN_BASIS + e.seed, q0=d.q0, alpha=e.alpha, eps=e.eps, max_episoden=obergrenze, anteile=anteile)
    r["entwurf"] = d
    r["obergrenze"] = obergrenze
    return r


def kennzahlen(r: dict) -> dict:
    """Median der Episoden bis zur Messlatte (Abbrüche zählen mit der Obergrenze), Zahl der Abbrüche, Läufe, Median des ersten Zieltreffers (Läufe ohne Treffer: Obergrenze)."""
    ob = r["obergrenze"]
    e95 = np.asarray(r["episoden"][-1], dtype=float)
    erst = np.minimum(np.asarray(r["ersttreffer"], dtype=float), ob)
    return dict(median=float(np.median(e95)), abbrueche=int(np.sum(r["zensiert"])), laeufe=int(len(e95)), erst_median=float(np.median(erst)),
                ohne_treffer=int(np.sum(np.asarray(r["ersttreffer"]) > ob)), obergrenze=ob)


def guete_raster(obergrenze: int, punkte: int = 90) -> np.ndarray:
    """Episodenraster der Güte-Kurve: 0 und logarithmisch bis zur Obergrenze."""
    g = np.unique(np.round(np.logspace(0, np.log10(obergrenze), punkte)).astype(int))
    return np.concatenate([[0], g])


def guete_kurven(r: dict, raster: np.ndarray) -> np.ndarray:
    """(Läufe, Raster): bisher erreichte Güte (Anteil des Optimums der Messbelohnung, größter erreichter Anteil) nach e Episoden. Ein Anteil gilt als erreicht, wenn die
    Episode seiner ersten Überschreitung unter der Obergrenze liegt (Anteile, die erst am Ende erreicht würden, zählen nicht: Abbruch)."""
    anteile = np.asarray(r["anteile"], dtype=float)
    ep = np.asarray(r["episoden"], dtype=float)                        # (Anteile, Läufe)
    ob = r["obergrenze"]
    erreicht = (ep[:, :, None] <= raster[None, None, :]) & (ep[:, :, None] < ob)
    stufe = np.where(erreicht, anteile[:, None, None], 0.0).max(axis=0)
    return stufe


def wertkarte(e: Einstellung, name: str, k: int) -> dict:
    """Ein Lauf (Labyrinth 0) des Entwurfs `name`, k Episoden lang, ohne Abbruch bei der Messlatte. Rückgabe: Welt, Q, Wert je Zelle, Zellen mit neuem Wert, Episode des ersten Treffers."""
    d = entwuerfe(e)[name]
    welt = labyrinth(e.n, 0, e.seed, e.p)
    r = lerne_mit_ersttreffer([welt], d.belohnung, seed=C.LERN_BASIS + e.seed, alpha=e.alpha, eps=e.eps, q0=d.q0, max_episoden=k, anteile=(1e9,))
    Q = r["Q"][0, :welt.n]
    geaendert = (Q != d.q0).any(axis=1)
    erst = int(r["ersttreffer"][0])
    return dict(welt=welt, Q=Q, wert=Q.max(axis=1), geaendert=geaendert, erster_treffer=erst if erst <= k else None, treffer=int(r["treffer"][0]), entwurf=d, k=k)


def q_zufallsweg(welt: W.Welt) -> float:
    """Exakt: Wahrscheinlichkeit, dass ein gleichverteilter Zufallsweg von 4 (R + C) Schritten das Ziel erreicht (die Episode des ersten Treffers ist geometrisch mit diesem q)."""
    pi = np.full((welt.n, 4), 0.25)
    return float(ankunft(welt, pi, welt.standard_horizont)[0])


def optimum_start(welt: W.Welt, belohnung: W.Belohnung) -> float:
    from sdn_loeser import politik_iteration
    return float(politik_iteration(welt, belohnung).V[welt.start])
