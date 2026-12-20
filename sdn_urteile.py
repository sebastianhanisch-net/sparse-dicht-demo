"""Urteils- und Anzeigetexte als reine Funktionen (testbar an handgesetzten Werten). Zahlen kommen aus Läufen oder aus der vorgerechneten Tabelle, nie aus dem Text.

Das Urteil im Live-Versuch richtet sich nach der Lage des Anfangswerts zum Ruhewert (exakt bestimmt, kein Messwert), die Läufe liefern die Zahlen daneben; ein Urteil über „schneller“
oder „langsamer“ steht nur da, wo die vorgerechnete Tabelle es für die gemessenen Einstellungen belegt."""

import numpy as np

import sdn_constants as C
import sdn_precomputed as P


def zahl(x: float, nachkomma: int = 0) -> str:
    """Deutsche Schreibweise: Komma als Dezimalzeichen, geschütztes Leerzeichen als Tausendertrenner (ab 10 000)."""
    s = f"{x:.{nachkomma}f}"
    if s in ("-0", "-0.0", "-0.00"):
        s = s[1:]
    vorn, _, hinten = s.partition(".")
    neg = vorn.startswith("-")
    ziffern = vorn.lstrip("-")
    if len(ziffern) >= 5:
        gruppen = []
        while ziffern:
            gruppen.insert(0, ziffern[-3:])
            ziffern = ziffern[:-3]
        ziffern = "\u00a0".join(gruppen)
    return ("-" if neg else "") + ziffern + ("," + hinten if hinten else "")


def minus(x: float, nachkomma: int = 0) -> str:
    """Zahl mit echtem Minuszeichen."""
    return zahl(x, nachkomma).replace("-", "−")


def kurz(x: float) -> str:
    """Zahl ohne überflüssige Nachkommastellen (höchstens 4), mit Komma und echtem Minuszeichen: −99,7; 0; 1,5."""
    s = f"{x:.4f}".rstrip("0").rstrip(".")
    return (s if s not in ("-0", "") else "0").replace(".", ",").replace("-", "−")


def beschreibung_start(d) -> str:
    """Ein Satzteil: Lage des Anfangswerts zum Ruhewert."""
    if d.art == "auf":
        return f"Ruhewert {minus(d.ruhe)}, Start {minus(d.q0)}: genau auf dem Ruhewert"
    if d.art == "ueber":
        return f"Ruhewert {minus(d.ruhe)}, Start {minus(d.q0)}: {zahl(d.q0 - d.ruhe, 0 if float(d.q0 - d.ruhe).is_integer() else 2)} darüber"
    return f"Ruhewert {minus(d.ruhe)}, Start {minus(d.q0)}: {zahl(d.ruhe - d.q0, 0 if float(d.ruhe - d.q0).is_integer() else 2)} darunter"


def _episoden(k: dict) -> str:
    """„431“ bzw. „mindestens 2000“, wenn mindestens die Hälfte der Läufe die Obergrenze erreicht hat (dann ist der Median nur eine untere Schranke)."""
    if k["abbrueche"] * 2 >= k["laeufe"]:
        return f"mindestens {zahl(k['obergrenze'])}"
    return zahl(k["median"])


def abbruch_text(k: dict) -> str:
    return f"{k['abbrueche']} von {k['laeufe']} Läufen erreichten die Messlatte nicht innerhalb von {zahl(k['obergrenze'])} Episoden"


def zahlenzeile(e, k: dict) -> str:
    """Die Live-Zahlen eines Versuchs in einem Satz: Raster, Läufe, Median je Entwurf (mit Abbrüchen)."""
    teile = []
    for name in ("spaerlich", "dicht"):
        kk = k[name]
        t = f"{C.ENTWURF_KURZ[name]} {_episoden(kk)} Episoden"
        if kk["abbrueche"]:
            t += f" ({kk['abbrueche']} von {kk['laeufe']} nicht erreicht)"
        teile.append(t)
    return f"In diesem Versuch ({e.laeufe} Läufe, Raster {e.n} × {e.n}, Median der Episoden bis zur Messlatte): " + ", ".join(teile) + "."


def klasse_verhaeltnis(v: dict) -> str:
    """Verhältnis spärlich / dicht mit Band: „langsamer“ (Band über 1: spärlich braucht mehr Episoden), „schneller“ (Band unter 1), „gleich“ (Band umschließt 1)."""
    if v["unten"] > 1.0:
        return "langsamer"
    if v["oben"] < 1.0:
        return "schneller"
    return "gleich"


def _band(v: dict, nach: int = 1) -> str:
    return f"{zahl(v['punkt'], nach)}, 95-%-Band {zahl(v['unten'], nach)} bis {zahl(v['oben'], nach)}"


def relativ_text(d: dict) -> str:
    """Wie weit der Anfangswert über dem Ruhewert liegt, in Einheiten des Zielschritts (u = Überschuss / (Zielschritt − Ruhewert)): spärlich 10, dicht 109."""
    return f"spärlich u = {zahl(d['spaerlich'].u, 2)}, dicht u = {zahl(d['dicht'].u, 2)}"


def falle_anteil(d: dict, k: dict) -> tuple:
    """(Läufe ohne Messlatte, Läufe) über die Entwürfe, die unter ihrem Ruhewert starten."""
    ab = sum(k[n]["abbrueche"] for n in ("spaerlich", "dicht") if d[n].art == "unter")
    ges = sum(k[n]["laeufe"] for n in ("spaerlich", "dicht") if d[n].art == "unter")
    return ab, ges


def ref_satz(ref: dict | None, k: dict | None = None) -> str:
    """Das Urteil über „spärlich langsamer?“ aus der vorgerechneten Tabelle (Klasse des Bands); ohne Vorrechnung kein Urteil, nur die Live-Zahlen als grobe Orientierung."""
    if ref is not None and ref.get("verhaeltnis") is not None and not ref.get("abbrueche"):
        v = ref["verhaeltnis"]
        kl = klasse_verhaeltnis(v)
        if kl == "langsamer":
            return f"Vorgerechnet braucht spärlich hier das {zahl(v['punkt'], 1)}-Fache an Episoden (Verhältnis der Mediane {_band(v)})."
        if kl == "schneller":
            return f"Vorgerechnet ist spärlich hier sogar schneller (Verhältnis der Mediane {_band(v, 2)}): nicht langsamer."
        return f"Vorgerechnet ist hier kaum ein Unterschied zu sehen (Verhältnis der Mediane {_band(v, 2)}; das Band umschließt 1)."
    t = "Für diese Einstellung gibt es keine vorgerechnete Zelle, deshalb kein Urteil über „langsamer“."
    if k is not None and not k["spaerlich"]["abbrueche"] and not k["dicht"]["abbrueche"]:
        t += f" Der Live-Versuch zeigt Mediane {zahl(k['spaerlich']['median'])} (spärlich) und {zahl(k['dicht']['median'])} (dicht), aus wenigen Läufen nur eine grobe Orientierung."
    return t


def antwort_satz(d: dict, ref: dict | None, k: dict | None = None) -> str:
    """Die Antwort auf die Titelfrage in einem Satz. Das Urteil „langsamer / kaum Unterschied / schneller“ kommt aus der vorgerechneten Tabelle (Band des Verhältnisses), nicht aus der Lage der
    Anfangswerte; bei Anfangswerten unter dem Ruhewert aus dem Anteil der Läufe ohne Messlatte im Live-Versuch."""
    s, di = d["spaerlich"], d["dicht"]
    if s.art == "unter" or di.art == "unter":
        wer = " und ".join(C.ENTWURF_KURZ[n] for n in ("spaerlich", "dicht") if d[n].art == "unter")
        if k is None:
            return f"Der Roboter ({wer}) startet unter seinem Ruhewert: die Wiederholungsfalle."
        ab, ges = falle_anteil(d, k)
        if ab * 2 >= ges:
            return f"Hier ist es schlimmer als langsam: der Roboter ({wer}) startet unter seinem Ruhewert und kommt meist nicht ans Ziel ({ab} von {ges} Läufen ohne Messlatte)."
        return (f"Der Roboter ({wer}) startet unter seinem Ruhewert, kam in diesem Versuch aber meist ans Ziel ({ab} von {ges} Läufen ohne Messlatte): "
                "die Falle hängt von α und ε ab (siehe „Wo die Annahmen enden“).")
    if ref is not None and ref.get("verhaeltnis") is not None and not ref.get("abbrueche"):
        v = ref["verhaeltnis"]
        kl = klasse_verhaeltnis(v)
        if kl == "langsamer":
            grund = "weil der spärliche Roboter auf einen Zufallstreffer wartet" if s.art == "auf" else "bei verschieden weit über dem Ruhewert liegenden Anfangswerten"
            return f"Hier ja: vorgerechnet etwa das {zahl(v['punkt'], 1)}-Fache an Episoden (95-%-Band {zahl(v['unten'], 1)} bis {zahl(v['oben'], 1)}), {grund}."
        if kl == "schneller":
            return f"Hier nein: spärlich ist vorgerechnet sogar schneller (Verhältnis {zahl(v['punkt'], 2)}, Band {zahl(v['unten'], 2)} bis {zahl(v['oben'], 2)})."
        return f"Hier kaum ein Unterschied: vorgerechnet Verhältnis {zahl(v['punkt'], 2)} (Band {zahl(v['unten'], 2)} bis {zahl(v['oben'], 2)}, umschließt 1)."
    return "Für diese Einstellung ist die Frage nicht vorgerechnet; die Live-Zahlen unten sind nur eine grobe Orientierung."


def verdikt_versuch(e, d: dict, k: dict, ref: dict | None = None):
    """(Streamlit-Art, Text). Die Lage der Anfangswerte zum Ruhewert bestimmt den Fall (exakt, kein Messwert); ob spärlich langsamer ist, sagt die vorgerechnete Tabelle (`ref`) mit ihrem Band;
    für die Falle zählen die Läufe ohne Messlatte im Live-Versuch."""
    s, di = d["spaerlich"], d["dicht"]
    zeile = zahlenzeile(e, k)
    lage = f"Spärlich: {beschreibung_start(s)}. Dicht: {beschreibung_start(di)}."
    if s.art == "unter" or di.art == "unter":
        wer = [C.ENTWURF_KURZ[n] for n in ("spaerlich", "dicht") if d[n].art == "unter"]
        zaehlung = "; ".join(f"{C.ENTWURF_KURZ[n]}: {abbruch_text(k[n])}" for n in ("spaerlich", "dicht") if d[n].art == "unter")
        ab, ges = falle_anteil(d, k)
        deutung = "Unter dem Ruhewert sieht das schon Besuchte besser aus als das Unbekannte, der Roboter wiederholt sich (Deutung; nur über das zufällige Erkunden findet er das Ziel)."
        if ab * 2 >= ges:
            return ("warning", f"**Falle: Wer unter dem Ruhewert startet, bleibt hier meist hängen.** {lage} {deutung} Hier ({' und '.join(wer)}): {zaehlung}. {zeile}")
        return ("info", f"**Unter dem Ruhewert, aber in diesem Versuch kam der Roboter meist ans Ziel.** {lage} {deutung} Hier ({' und '.join(wer)}): {zaehlung}. "
                f"Die Falle hängt von α und ε ab: bei großem α und großem ε entkommt der Roboter häufiger (siehe „Wo die Annahmen enden“). {zeile}")
    sr = ref_satz(ref, k)
    if s.art == "auf" and di.art == "ueber":
        return ("info", f"**Spärlich wartet auf den Zufall, dicht probiert von Anfang an.** {lage} Der spärliche Roboter ändert bis zu seinem ersten Treffer keinen Wert und geht einen Zufallsweg; der dichte "
                f"sieht alles Unbekannte als besser an als das Besuchte und probiert Neues. {sr} {zeile}")
    if s.art == "ueber" and di.art == "ueber":
        if abs(s.u - di.u) < 1e-9:
            return ("success", f"**Beide starten gleich weit über dem Ruhewert, gemessen am Zielschritt ({relativ_text(d)}): dasselbe Lernverfahren in anderer Einheit.** {lage} Bei gleichem Zufalls-Seed laufen beide Entwürfe "
                    f"Lauf für Lauf gleich ab (Test), ein Unterschied wäre Rauschen. {sr} {zeile}")
        return ("info", f"**Beide starten über dem Ruhewert, aber verschieden weit, gemessen am Zielschritt ({relativ_text(d)}).** {lage} Die Dichte allein macht keinen Unterschied; die Größe des Überschusses relativ zum "
                f"Zielschritt schon. {sr} {zeile}")
    if s.art == "ueber" and di.art == "auf":
        return ("info", f"**Jetzt wartet der dichte Roboter.** {lage} Der dichte Roboter startet genau auf seinem Ruhewert und geht bis zum ersten Treffer einen Zufallsweg; der spärliche probiert von Anfang an Neues. {sr} {zeile}")
    return ("info", f"**Beide starten genau auf dem Ruhewert.** {lage} Beide gehen bis zum ersten Treffer einen Zufallsweg. {sr} {zeile}")


def referenz(e, d: dict) -> dict | None:
    """Vorgerechnete Zellen zu genau diesen Einstellungen (Rastergröße, Rutschen, α, ε, Schrittwert, Anfangswerte), wenn die Tabelle sie hat; Verhältnis nur, wenn beide Zellen da sind."""
    reihen = ("verh", "alpha", "q0", "q0fein", "q0pess", "schritt", "eps")
    zs = P.suche(e.n, e.p, 0.0, d["spaerlich"].q0, e.alpha, e.eps, reihen)
    zd = P.suche(e.n, e.p, d["dicht"].schritt, d["dicht"].q0, e.alpha, e.eps, reihen)
    if zs is None and zd is None:
        return None
    aus = {"spaerlich": zs, "dicht": zd, "verhaeltnis": None, "abbrueche": 0}
    for z in (zs, zd):
        if z is not None:
            aus["abbrueche"] += P.abbrueche(z)
    if zs is not None and zd is not None:
        aus["verhaeltnis"] = P.verhaeltnis(zs, zd, 12000 + zs["n"])
    return aus


def referenz_text(ref: dict | None) -> str:
    if ref is None:
        return "Für genau diese Einstellungen gibt es keine vorgerechnete Zelle; die Zahlen oben stammen allein aus dem Live-Versuch."
    teile = []
    for name in ("spaerlich", "dicht"):
        z = ref[name]
        if z is None:
            teile.append(f"{C.ENTWURF_KURZ[name]}: nicht vorgerechnet")
            continue
        t = f"{C.ENTWURF_KURZ[name]} Median {zahl(P.median(z))}" if P.abbrueche(z) * 2 < P.laeufe(z) else f"{C.ENTWURF_KURZ[name]} mindestens {zahl(z['cap'])}"
        if P.abbrueche(z):
            t += f" ({P.abbrueche(z)} von {P.laeufe(z)} Läufen ohne Messlatte nach {zahl(z['cap'])} Episoden)"
        teile.append(t)
    text = "Vorgerechnet (100 Läufe: 20 Labyrinthe × 5 Wiederholungen): " + ", ".join(teile) + "."
    v = ref["verhaeltnis"]
    if v is not None and not ref["abbrueche"]:
        text += f" Verhältnis spärlich / dicht {zahl(v['punkt'], 1)} (95-%-Band {zahl(v['unten'], 1)} bis {zahl(v['oben'], 1)}; in {v['ueber1']} von 20 Labyrinthen über 1)."
    return text


# --- Anzeige der Live-Zahlen ------------------------------------------------------------------------------------------------------------------------

def zahl_episoden(k: dict) -> str:
    return _episoden(k)


def zahl_erst(k: dict) -> str:
    """Median der Episode des ersten Zieltreffers; trafen mindestens die Hälfte der Läufe das Ziel in der Obergrenze nie, steht „meist kein Treffer“."""
    if k["ohne_treffer"] * 2 >= k["laeufe"]:
        return "meist kein Treffer"
    return zahl(k["erst_median"])


def verhaeltnis_text(ks: dict, kd: dict) -> str:
    """Verhältnis der Mediane spärlich / dicht, oder „–“ bei Abbrüchen oder Nenner 0."""
    if ks["abbrueche"] or kd["abbrueche"] or kd["median"] <= 0:
        return "–"
    return zahl(ks["median"] / kd["median"], 1)


def karten_text(kt: dict) -> str:
    """Unter einer Wertkarte: wie viele Felder einen neuen Wert haben und wann das Ziel das erste Mal getroffen wurde."""
    n_neu = int(kt["geaendert"].sum())
    ziel = "das Ziel wurde noch nie getroffen" if kt["erster_treffer"] is None else f"erster Zieltreffer in Episode {kt['erster_treffer']}"
    return f"{n_neu} von {kt['welt'].n} Feldern haben einen neuen Wert; {ziel}."


def guete_text(kenn: dict, r_opt, e) -> str:
    n = e.laeufe
    t = (f"Messlatte erreicht: spärlich in {n - kenn['spaerlich']['abbrueche']} von {n}, dicht in {n - kenn['dicht']['abbrueche']} von {n} Läufen "
         f"(innerhalb von {zahl(kenn['spaerlich']['obergrenze'])} Episoden).")
    if r_opt is not None:
        import sdn_evaluation as E
        ko = E.kennzahlen(r_opt)
        t += f" Vergleichslinie (spärlich, ein wenig optimistisch): Median {_episoden(ko)} Episoden, {ko['abbrueche']} von {n} nicht erreicht."
    return t


def streuung_text() -> str:
    z = P.zelle("verh|n10|p0.0|spärlich Q0=0")
    e = P.e95(z)
    return (f"Wie stark ein Median streut: In der vorgerechneten Tabelle (Raster 10 × 10, Anfangswert 0, 100 Läufe) liegen 80 % der Läufe des spärlichen Entwurfs zwischen "
            f"{zahl(float(np.percentile(e, 10)))} und {zahl(float(np.percentile(e, 90)))} Episoden bis zur Messlatte; ein Median aus wenigen Live-Läufen kann deshalb weit vom vorgerechneten abweichen.")


# --- vorgerechnete Abschnitte ---------------------------------------------------------------------------------------------------------------------

def _stellen(r: float) -> int:
    return 2 if abs(r) < 0.1 else 1 if abs(r) < 1 else 0


def q0_tabelle(reihe: dict) -> list:
    """Zeilen der Anfangswert-Reihe, nach Entwurf und Lage zum Ruhewert."""
    zeilen = []
    for art in ("spaerlich", "dicht"):
        for pkt in reihe[art]:
            lage = "genau darauf" if abs(pkt["x"]) < C.RUHEWERT_TOLERANZ else "darüber" if pkt["x"] > 0 else "darunter"
            zeilen.append({"Entwurf": C.ENTWURF_KURZ[art], "Anfangswert": minus(pkt["q0"], 0 if float(pkt["q0"]).is_integer() else 2), "minus Ruhewert": minus(pkt["x"], 0 if float(pkt["x"]).is_integer() else 2),
                           "Lage": lage, "Episoden (Median)": f"mindestens {zahl(C.Q0_SERIE_OBERGRENZE)}" if pkt["abbrueche"] * 2 >= pkt["laeufe"] else zahl(pkt["median"], 1 if pkt["median"] % 1 else 0),
                           "nicht erreicht": f"{pkt['abbrueche']} von {pkt['laeufe']}", "erster Zieltreffer (Median)": "meist kein Treffer" if pkt["erst"] > C.Q0_SERIE_OBERGRENZE else zahl(pkt["erst"], 1 if pkt["erst"] % 1 else 0)})
    return zeilen


def q0_kennzahlen(reihe: dict) -> dict:
    """Die Zahlen hinter dem Urteil zu Abschnitt 4 (auch für die Tests): Abbrüche unter dem Ruhewert, Mediane auf dem Ruhewert und knapp darüber, beste Mediane je Entwurf."""
    unter = [p for art in ("spaerlich", "dicht") for p in reihe[art] if p["x"] < -C.RUHEWERT_TOLERANZ]
    auf = {art: next((p for p in reihe[art] if abs(p["x"]) < C.RUHEWERT_TOLERANZ), None) for art in ("spaerlich", "dicht")}
    ueber = [p for art in ("spaerlich", "dicht") for p in reihe[art] if 0 < p["x"] <= 10]
    beste = {art: min(reihe[art], key=lambda p: p["median"]) for art in ("spaerlich", "dicht")}
    return dict(unter=unter, auf=auf, ueber=ueber, beste=beste)


def verdikt_q0(reihe: dict) -> str:
    k = q0_kennzahlen(reihe)
    ab = [p["abbrueche"] for p in k["unter"]]
    zeilen_ueber = sorted(p["median"] for p in k["ueber"])
    return (f"**Die Klippe liegt genau am Ruhewert.** Darunter ({len(k['unter'])} gemessene Anfangswerte, beide Entwürfe) erreichten {min(ab)} bis {max(ab)} von {k['unter'][0]['laeufe']} Läufen die Messlatte "
            f"nicht innerhalb von {zahl(C.Q0_SERIE_OBERGRENZE)} Episoden. Genau auf dem Ruhewert warten beide: Median {zahl(k['auf']['spaerlich']['median'])} (spärlich, Anfangswert 0) und {zahl(k['auf']['dicht']['median'])} (dicht, −100). "
            f"Wenig darüber (bis 10 darüber, {len(k['ueber'])} Anfangswerte) liegen alle Mediane zwischen {zahl(zeilen_ueber[0])} und {zahl(zeilen_ueber[-1])}. "
            f"Der beste gemessene Anfangswert gibt spärlich {zahl(k['beste']['spaerlich']['median'], 1 if k['beste']['spaerlich']['median'] % 1 else 0)} (Anfangswert {kurz(k['beste']['spaerlich']['q0'])}) und dicht "
            f"{zahl(k['beste']['dicht']['median'], 1 if k['beste']['dicht']['median'] % 1 else 0)} (Anfangswert {kurz(k['beste']['dicht']['q0'])}): mit passendem Anfangswert ist spärlich so schnell wie dicht.")


def raster_zeilen(p: float) -> list:
    return [dict(n=n, normal=P.verh_verhaeltnis(n, p, "normal"), optimistisch=P.verh_verhaeltnis(n, p, "optimistisch")) for n in C.GROESSEN_TABELLE]


def verdikt_raster(zeilen: list, p: float) -> str:
    opt = [z["optimistisch"]["punkt"] for z in zeilen]
    return (f"**Am Ruhewert wächst der Abstand mit dem Raster.** Mit Anfangswert 0 für beide (Rutschen p = {zahl(p, 1)}) steigt das Verhältnis spärlich / dicht von {zahl(zeilen[0]['normal']['punkt'], 1)} bei "
            f"{zeilen[0]['n']} × {zeilen[0]['n']} auf {zahl(zeilen[-1]['normal']['punkt'], 1)} bei {zeilen[-1]['n']} × {zeilen[-1]['n']}. Mit optimistischem Anfangswert (spärlich 10, dicht 9) liegt es in allen {len(zeilen)} Rastern "
            f"zwischen {zahl(min(opt), 2)} und {zahl(max(opt), 2)}.")


def raster_tabelle(p: float) -> list:
    aus = []
    for n in C.GROESSEN_TABELLE:
        o = P.orakel(n, p)
        v = P.verh_verhaeltnis(n, p, "normal")
        zs = P.verh_zelle(n, p, "spärlich Q0=0")
        zd = P.verh_zelle(n, p, "dicht Q0=0")
        zz = P.zerlegung(zs)
        aus.append({"Raster": f"{n} × {n}", "freie Felder (Median)": zahl(o["zustaende"], 1 if o["zustaende"] % 1 else 0), "q (Zufallsweg trifft Ziel)": f"{zahl(o['median'], 4)} [{zahl(o['kleinste'], 4)}; {zahl(o['groesste'], 4)}]",
                    "Wartezeit 1/q (Episoden)": zahl(o["wartezeit"], 1), "spärlich (Median Episoden)": zahl(P.median(zs), 1 if P.median(zs) % 1 else 0),
                    "dicht (Median Episoden)": zahl(P.median(zd), 1 if P.median(zd) % 1 else 0), "Verhältnis [95-%-Band]": f"{zahl(v['punkt'], 1)} [{zahl(v['unten'], 1)}; {zahl(v['oben'], 1)}]",
                    "Labyrinthe über 1 / über 2": f"{v['ueber1']} / {v['ueber2']} von 20", "erster Treffer, spärlich (Median)": zahl(zz["erst_median"], 1 if zz["erst_median"] % 1 else 0)})
    return aus


def alpha_tabelle() -> list:
    aus = []
    for n in (6, 8, 10):
        for a in C.ALPHAS:
            v = P.alpha_verhaeltnis(n, 0.0, a, "normal")
            zs, zd = P.alpha_zelle(n, 0.0, a, "spärlich Q0=0"), P.alpha_zelle(n, 0.0, a, "dicht Q0=0")
            aus.append({"Raster": f"{n} × {n}", "α": zahl(a, 2), "spärlich (Median)": zahl(P.median(zs), 1 if P.median(zs) % 1 else 0), "dicht (Median)": zahl(P.median(zd), 1 if P.median(zd) % 1 else 0),
                        "Verhältnis [95-%-Band]": f"{zahl(v['punkt'], 2)} [{zahl(v['unten'], 2)}; {zahl(v['oben'], 2)}]", "Labyrinthe über 1 / über 2": f"{v['ueber1']} / {v['ueber2']} von 20"})
    return aus


def alpha_text() -> str:
    v = {n: P.alpha_verhaeltnis(n, 0.0, 0.1, "normal") for n in (6, 8, 10)}
    return (f"Bei α = 0,1 kehrt sich das Vorzeichen mit dem Raster um: 6 × 6 {zahl(v[6]['punkt'], 2)} (Band {zahl(v[6]['unten'], 2)} bis {zahl(v[6]['oben'], 2)}, spärlich schneller), "
            f"8 × 8 {zahl(v[8]['punkt'], 2)} (Band {zahl(v[8]['unten'], 2)} bis {zahl(v[8]['oben'], 2)}, gleichauf), 10 × 10 {zahl(v[10]['punkt'], 2)} (Band {zahl(v[10]['unten'], 2)} bis {zahl(v[10]['oben'], 2)}, spärlich langsamer). "
            "Die Größenaussage „spärlich ist langsamer, und der Abstand wächst mit dem Raster“ gilt am Ruhewert für α ≥ 0,25 in den gemessenen Rastern 6 × 6, 8 × 8 und 10 × 10.")


def schritt_tabelle() -> list:
    aus = []
    for z in P.schritt_reihe(10, 0.0):
        ruhe = round(z["r"] / (1.0 - C.GAMMA), 6) + 0.0
        lage = "genau darauf" if abs(ruhe) < C.RUHEWERT_TOLERANZ else "darüber" if ruhe < 0 else "darunter"      # Anfangswert 0 gegen Ruhewert
        aus.append({"Schrittwert": minus(z["r"], 2 if abs(z["r"]) < 0.1 and z["r"] != 0 else 1 if abs(z["r"]) < 1 and z["r"] != 0 else 0), "Ruhewert": minus(ruhe, 0 if float(ruhe).is_integer() else 2),
                    "Anfangswert 0 liegt": lage, "Episoden (Median)": f"mindestens {zahl(C.Q0_SERIE_OBERGRENZE)}" if z["abbrueche"] * 2 >= z["laeufe"] else zahl(z["median"], 1 if z["median"] % 1 else 0),
                    "nicht erreicht": f"{z['abbrueche']} von {z['laeufe']}"})
    return aus


def verdikt_schritt() -> str:
    reihe = {z["r"]: z for z in P.schritt_reihe(10, 0.0)}
    klein = reihe[-0.01]
    ref0 = next(p["median"] for p in P.q0_reihe(10, 0.0)["spaerlich"] if abs(p["x"]) < C.RUHEWERT_TOLERANZ)
    pos = [reihe[0.01], reihe[0.05]]
    return (f"**Spärlich und dicht sind nur zwei Stellen auf einer Geraden.** Schon ein Abzug von 0,01 je Schritt (Ruhewert −1, Anfangswert 0 liegt darüber) macht den Nullstart optimistisch: Median {zahl(klein['median'])} Episoden, "
            f"gegen {zahl(reihe[0.0]['median'])} bei Schrittwert 0 und {zahl(reihe[-1.0]['median'])} bei −1. Ein kleiner **Gewinn** je Schritt (+0,01 und +0,05; Ruhewert +1 und +5, der Anfangswert 0 liegt darunter) ist die Falle: "
            f"{pos[0]['abbrueche']} und {pos[1]['abbrueche']} von {pos[0]['laeufe']} Läufen erreichten die Messlatte nicht innerhalb von {zahl(C.Q0_SERIE_OBERGRENZE)} Episoden. "
            "Maßgeblich ist das Vorzeichen von „Anfangswert minus Ruhewert“, nicht die Dichte. "
            f"(Der Fall Schrittwert 0 hat hier eigene Zufalls-Seeds; derselbe Fall steht in Abschnitt 4 mit anderen Zufalls-Seeds bei {zahl(ref0)}: so weit können zwei Mediane aus je 100 Läufen auseinanderliegen.)")
