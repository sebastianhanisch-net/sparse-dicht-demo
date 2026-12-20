"""Erweiterung des Lerners (`sdn_lerner.lerne`) um Buchführung, die diese Demo braucht. Die Schleife ist eine Kopie von `lerne`; ergänzt sind nur Zähler:
  * `ersttreffer`: Episode des ersten Zieltreffers im Training (1-basiert: die k-te Episode erreichte das Ziel zum ersten Mal; Obergrenze + 1, wenn nie),
  * `treffer`: Zahl der Episoden mit Zieltreffer bis zum Ende des Laufs,
  * mehrere Zielgüten gleichzeitig (`anteile`; der Lauf endet beim größten Anteil, die kleineren werden beim ersten Überschreiten notiert),
  * `bis_ersttreffer`: der Lauf endet mit dem ersten Zieltreffer (nur für Messungen der Wartezeit).
Die Würfe hängen wie im Lerner nur von (Zufalls-Seed, Strom, Lauf, Zähler) ab; die Zählung der Episoden beim größten Anteil ist deshalb bitgleich zu
`sdn_lerner.lerne(...)['episoden']` (Test: tests/test_kern_referenz.py)."""

from typing import Optional, Sequence

import numpy as np

import sdn_rng as rng
from sdn_lerner import MESS_STANDARD, TIE, Stapel, _pruefschritt, _wert_start_stapel, gierige_politik, optimum_wert
from sdn_welt import Belohnung, Welt, rutsch_richtung


def lerne_mit_ersttreffer(welten: Sequence[Welt], bel, seed: int = 0, lauf_ids: Optional[Sequence[int]] = None, alpha: float = 0.5, eps: float = 0.1,
                          q0=0.0, episodenlaenge: Optional[int] = None, max_episoden: int = 20000, mess: Belohnung = MESS_STANDARD,
                          anteile=(0.5, 0.8, 0.9, 0.95), bis_ersttreffer: bool = False) -> dict:
    """Rückgabe dict: episoden (len(anteile), N) Episoden bis zur jeweiligen Zielgüte (max_episoden bei Abbruch), zensiert (N,) für den größten Anteil,
    ersttreffer (N,) Episode des ersten Zieltreffers (max_episoden + 1, wenn nie), treffer (N,) Zahl der Zieltreffer-Episoden bis zum Ende des Laufs,
    schritte (N,), vstar (N,). bis_ersttreffer=True beendet jeden Lauf mit seinem ersten Zieltreffer (dann zensiert/episoden nicht aussagekräftig)."""
    anteile = tuple(sorted(anteile))
    st = Stapel(welten, bel, mess)
    N, Smax = st.N, st.Smax
    if lauf_ids is None:
        lauf_ids = np.arange(N)
    lauf_ids = np.asarray(lauf_ids, dtype=np.uint64)
    Tep = np.array([w.standard_horizont for w in welten]) if episodenlaenge is None else np.full(N, int(episodenlaenge))
    Tmax = int(Tep.max())
    bel0 = bel if isinstance(bel, Belohnung) else bel[0]
    gamma = bel0.gamma
    Q = np.zeros((N, Smax, 4))
    for i, w in enumerate(welten):
        if callable(q0):
            v = np.asarray(q0(w, bel[i] if not isinstance(bel, Belohnung) else bel), dtype=float)
            Q[i, :w.n, :] = v[:, None] if v.ndim == 1 else v
        else:
            Q[i, :, :] = float(q0)
    prio = np.stack([rng.uniform(seed, rng.STROM_PRIORITAET, lauf_ids[i], np.arange(Smax * 4)).reshape(Smax, 4) for i in range(N)])
    vstar = optimum_wert(welten, mess)
    gm = mess.gamma
    ziele = np.array([w.ziel for w in welten])
    done = np.zeros(N, dtype=bool)                       # größter Anteil erreicht
    erreicht = np.zeros((len(anteile), N), dtype=bool)
    first = np.full((len(anteile), N), -1, dtype=np.int64)
    ersttreffer = np.full(N, max_episoden + 1, dtype=np.int64)
    treffer = np.zeros(N, dtype=np.int64)
    schritte = np.zeros(N, dtype=np.int64)

    def pruefen(idx, ep):
        pi = gierige_politik(Q[idx], prio[idx])
        v = _wert_start_stapel(st, idx, pi, gm)
        for k, a in enumerate(anteile):
            neu = (v >= a * vstar[idx] - 1e-12) & ~erreicht[k, idx]
            erreicht[k, idx[neu]] = True
            first[k, idx[neu]] = ep
        done[idx[erreicht[-1, idx]]] = True

    pruefen(np.arange(N), 0)
    ep = 0
    tau = np.arange(Tmax)
    while ep < max_episoden and not done.all():
        idx = np.flatnonzero(~done)
        n = len(idx)
        lid = lauf_ids[idx][:, None]
        zaehler = np.uint64(ep) * np.uint64(Tmax) + tau[None, :].astype(np.uint64)
        u_eps = rng.uniform(seed, rng.STROM_ERKUNDEN, lid, zaehler)
        a_rnd = rng.ganzzahl(seed, rng.STROM_ZUFALLSAKTION, lid, zaehler, 4)
        u_rut = rng.uniform(seed, rng.STROM_RUTSCHEN, lid, zaehler)
        z4 = (zaehler[..., None] * np.uint64(4) + np.arange(4, dtype=np.uint64)[None, None, :])
        u_tie = rng.uniform(seed, rng.STROM_TIEBREAK, lid[..., None], z4)
        s = st.start[idx].copy()
        alive = np.ones(n, dtype=bool)
        hit = np.zeros(n, dtype=bool)
        pp = st.p[idx]
        tep = Tep[idx]
        zi = ziele[idx]
        for t in range(Tmax):
            alive &= t < tep
            if not alive.any():
                break
            q = Q[idx, s]
            gr = np.where(q >= q.max(axis=1, keepdims=True) - TIE, u_tie[:, t, :], -1.0).argmax(axis=1)
            a = np.where(u_eps[:, t] < eps, a_rnd[:, t], gr)
            d = rutsch_richtung(a, u_rut[:, t], pp, st.art)
            s2 = st.bew[idx, s, d]
            r = st.Rsd[idx, s, d]
            term = st.end[idx, s2]
            tgt = r + gamma * Q[idx, s2].max(axis=1) * (~term)
            old = Q[idx, s, a]
            upd = alive
            Q[idx[upd], s[upd], a[upd]] = (old + alpha * (tgt - old))[upd]
            schritte[idx[upd]] += 1
            hit |= upd & term & (s2 == zi)
            alive = alive & ~term
            s = s2
        ep += 1
        treffer[idx[hit]] += 1
        if bis_ersttreffer:
            done[idx[hit]] = True            # nur für Messungen des ersten Treffers: Lauf endet mit der Episode des ersten Zieltreffers
        neu1 = idx[hit & (ersttreffer[idx] > max_episoden)]
        ersttreffer[neu1] = ep
        if _pruefschritt(ep):
            pruefen(idx, ep)
    for k in range(len(anteile)):
        first[k, ~erreicht[k]] = max_episoden
    return dict(anteile=anteile, episoden=first, zensiert=~erreicht[-1], ersttreffer=ersttreffer, treffer=treffer, schritte=schritte, vstar=vstar, Q=Q)
