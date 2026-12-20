"""Urteilstexte: (a) an handgesetzten Werten, (b) über ein Reglergitter gegen die vorgerechnete Tabelle (kein Satz „ja“ bei Band um 1 oder unter 1, kein „kein Unterschied“ bei Band über 1,
kein „meist“ bei weniger als der Hälfte Läufe ohne Messlatte). Die Lage der Anfangswerte zum Ruhewert (exakt) wählt den Fall, die Klasse des Bandes der Tabelle das Urteil „langsamer“."""

import itertools

import pytest

import sdn_constants as C
import sdn_evaluation as E
import sdn_precomputed as P
import sdn_urteile as U


def _e(**kw):
    return E.Einstellung(**{"n": 10, **kw})


def _k(median, abbrueche=0, laeufe=5, ob=2000, erst=10.0, ohne=0):
    return dict(median=median, abbrueche=abbrueche, laeufe=laeufe, erst_median=erst, ohne_treffer=ohne, obergrenze=ob)


KENN = {"spaerlich": _k(400.0), "dicht": _k(70.0)}


def _v(band_unten, punkt, band_oben, abbr=0):
    return {"spaerlich": {}, "dicht": {}, "abbrueche": abbr, "verhaeltnis": dict(punkt=punkt, unten=band_unten, oben=band_oben, ueber1=0, ueber2=0)}


def test_klasse_des_bandes():
    assert U.klasse_verhaeltnis(dict(punkt=3.0, unten=2.5, oben=3.5)) == "langsamer"
    assert U.klasse_verhaeltnis(dict(punkt=0.94, unten=0.75, oben=1.22)) == "gleich"
    assert U.klasse_verhaeltnis(dict(punkt=0.66, unten=0.60, oben=0.82)) == "schneller"


@pytest.mark.parametrize("punkt,unten,oben,soll,nicht", [
    (5.9, 4.2, 8.4, "Hier ja", "Hier nein"),
    (0.94, 0.75, 1.22, "Hier kaum ein Unterschied", "Hier ja"),
    (0.66, 0.60, 0.82, "sogar schneller", "Hier ja"),
])
def test_antwortsatz_folgt_dem_band_der_vorrechnung(punkt, unten, oben, soll, nicht):
    d = E.entwuerfe(_e())                      # spärlich genau auf dem Ruhewert, dicht darüber
    text = U.antwort_satz(d, _v(unten, punkt, oben))
    assert soll in text and nicht not in text


def test_ohne_vorrechnung_kein_ja():
    d = E.entwuerfe(_e())
    text = U.antwort_satz(d, None)
    assert "nicht vorgerechnet" in text and "Hier ja" not in text
    assert "kein Urteil" in U.verdikt_versuch(_e(), d, KENN, None)[1]


def test_verdikt_fall_spaerlich_auf_dicht_darueber_nennt_das_urteil_aus_dem_band():
    e = _e()
    art, text = U.verdikt_versuch(e, E.entwuerfe(e), KENN, _v(0.75, 0.94, 1.22))
    assert art == "info" and "wartet auf den Zufall" in text and "kaum ein Unterschied" in text and "das 0,9-Fache" not in text


@pytest.mark.parametrize("ab,art,stichwort", [(4, "warning", "bleibt hier meist hängen"), (2, "info", "meist ans Ziel"), (0, "info", "meist ans Ziel")])
def test_falle_haengt_am_anteil_der_laeufe_ohne_messlatte(ab, art, stichwort):
    e = _e(glaube="eigen", q0_eigen=-3.0)
    d = E.entwuerfe(e)
    kenn = {"spaerlich": _k(2000.0, abbrueche=ab), "dicht": _k(90.0)}
    a, text = U.verdikt_versuch(e, d, kenn)
    assert a == art and stichwort in text
    satz = U.antwort_satz(d, None, kenn)
    assert ("meist nicht ans Ziel" in satz) == (ab >= 3)
    assert "dicht: 0 von" not in text


def test_zwei_gleich_weit_ueber_dem_ruhewert_sind_dasselbe_verfahren():
    e = _e()
    d = {"spaerlich": E.Entwurf("spaerlich", 0.0, 0.0, 10.0, "ueber"), "dicht": E.Entwurf("dicht", -1.0, -100.0, 9.0, "ueber")}
    assert abs(d["spaerlich"].u - 1.0) < 1e-12 and abs(d["dicht"].u - 1.0) < 1e-12
    art, text = U.verdikt_versuch(e, d, KENN, _v(0.96, 1.0, 1.15))
    assert art == "success" and "dasselbe Lernverfahren" in text


def test_verschieden_weit_ueber_dem_ruhewert_sagt_das_und_urteilt_nach_dem_band():
    e = _e(glaube="eigen", q0_eigen=20.0)
    d = E.entwuerfe(e)
    assert d["spaerlich"].u == pytest.approx(2.0) and d["dicht"].u == pytest.approx(120 / 109)
    art, text = U.verdikt_versuch(e, d, KENN, _v(3.3, 3.4, 3.5))
    assert art == "info" and "verschieden weit" in text and "Das 3,4-Fache".lower() in text.lower() and "dasselbe Lernverfahren" not in text
    assert "Hier ja" in U.antwort_satz(d, _v(3.3, 3.4, 3.5))


def test_episoden_mit_haelfte_abbruechen_sind_untere_schranke():
    assert U.zahl_episoden(_k(2000.0, abbrueche=3)) == "mindestens 2000"
    assert U.zahl_episoden(_k(431.0, abbrueche=1)) == "431"


def test_zahlformat():
    assert U.zahl(1234.5, 1) == "1234,5" and U.zahl(12345) == "12\u00a0345" and U.minus(-3) == "−3" and U.minus(-0.01, 2) == "−0,01" and U.kurz(-99.7) == "−99,7"


def test_ohne_vorgerechnete_zelle_sagt_der_text_es():
    assert "keine vorgerechnete Zelle" in U.referenz_text(None)


# --- Reglergitter gegen die Tabelle ---------------------------------------------------------------------------------------------------------------------

GITTER = [dict(n=n, p=p, alpha=a, eps=ep, glaube=g, q0_eigen=q) for n, p, a, ep in itertools.product((6, 8, 10), (0.0, 0.1), C.ALPHAS, (0.1,))
          for g, q in (("null", 0.0), ("optimistisch", 0.0), ("pessimistisch", 0.0), ("eigen", 20.0), ("eigen", 3.0), ("eigen", -3.0), ("eigen", 0.0), ("eigen", 40.0))]


def test_kein_satz_widerspricht_der_vorrechnung_ueber_das_ganze_gitter():
    gesehen = {"langsamer": 0, "gleich": 0, "schneller": 0, "ohne": 0}
    for g in GITTER:
        e = E.Einstellung(laeufe=5, seed=0, schritt=-1.0, **g)
        d = E.entwuerfe(e)
        if "unter" in (d["spaerlich"].art, d["dicht"].art):
            continue
        ref = U.referenz(e, d)
        antwort = U.antwort_satz(d, ref, KENN)
        art, text = U.verdikt_versuch(e, d, KENN, ref)
        kl = U.klasse_verhaeltnis(ref["verhaeltnis"]) if ref and ref["verhaeltnis"] is not None and not ref["abbrueche"] else None
        gesehen[kl or "ohne"] += 1
        beschr = (g, antwort)
        assert ("Hier ja" in antwort) == (kl == "langsamer"), beschr
        assert ("sogar schneller" in antwort) == (kl == "schneller"), beschr
        assert ("kaum ein Unterschied" in antwort) == (kl == "gleich"), beschr
        assert (kl is None) == ("nicht vorgerechnet" in antwort), beschr
        assert ("kein Urteil" in text) == (kl is None), beschr
        if "dasselbe Lernverfahren" in text:
            assert abs(d["spaerlich"].u - d["dicht"].u) < 1e-9
        if kl == "gleich":
            assert ref["verhaeltnis"]["unten"] <= 1.0 <= ref["verhaeltnis"]["oben"]
    assert gesehen["langsamer"] and gesehen["gleich"] and gesehen["ohne"], gesehen


def test_presets_haben_das_urteil_das_ihre_hilfe_verspricht():
    erwartet = {"Standard: Null für alles": "langsamer", "Ein wenig optimistisch": "gleich", "Kleiner Schrittabzug": "langsamer", "Kleines Raster": "langsamer", "Kleines α": "gleich"}
    for name, kl in erwartet.items():
        p = C.PRESETS[name]
        e = E.Einstellung(n=p["groesse"], p=p["rutschen"], alpha=p["alpha"], eps=p["eps"], laeufe=p["laeufe"], seed=p["seed"], schritt=p["schritt"], glaube=p["glaube"], q0_eigen=p["q0_eigen"])
        ref = U.referenz(e, E.entwuerfe(e))
        assert ref is not None and ref["verhaeltnis"] is not None, name
        assert U.klasse_verhaeltnis(ref["verhaeltnis"]) == kl, (name, ref["verhaeltnis"])
