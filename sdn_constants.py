"""Konstanten der Demo „Spärlich oder dicht?“: Reglergrenzen, feste Annahmen, Farben, Voreinstellungen und ihre Hilfetexte.

Alle Zahlen, die in Texten der App vorkommen, stehen hier oder werden in `sdn_precomputed.py` aus der vorgerechneten Tabelle gelesen (Tests: tests/test_claims.py)."""

# --- feste Annahmen des Vehikels ------------------------------------------------------------------------------------------------------------------
GAMMA = 0.99                  # Abzinsung
ZIELWERT = 10.0               # Zusatz beim Erreichen des Ziels (bei Schrittabzug −1 netto +9)
MESSLATTE = 0.95              # Anteil des Optimums der Messbelohnung (nur Ziel +10), den die gierige Politik erreichen muss
REGALANTEIL = 0.22
LABYRINTH_BASIS = 9000        # Labyrinth j der Größe N hat den Zufalls-Seed 9000 + 100 N + j (wie in der vorgerechneten Tabelle)
LERN_BASIS = 700_000          # Zufalls-Seed des Lerners im Live-Versuch: LERN_BASIS + Zufalls-Seed der Seitenleiste
SEED_MAX = 99
STANDARD_SEED = 0

# --- Reglergrenzen (Seitenleiste) ---------------------------------------------------------------------------------------------------------------
GROESSEN_LIVE = (6, 8, 10)          # Rastergrößen, die live gerechnet werden
GROESSEN_TABELLE = (6, 8, 10, 12)   # N = 12 gibt es nur vorgerechnet
STANDARD_GROESSE = 10
ALPHAS = (0.1, 0.25, 0.5, 1.0)
STANDARD_ALPHA = 0.5
RUTSCHEN = (0.0, 0.1, 0.2)
STANDARD_RUTSCHEN = 0.0
EPSILONS = (0.05, 0.1, 0.3)
STANDARD_EPSILON = 0.1
LAEUFE = (5, 10)
STANDARD_LAEUFE = 5
SCHRITTABZUEGE = (-1.0, -0.5, -0.1, -0.01, 0.01, 0.05)   # Schrittwert des dichten Entwurfs; der spärliche hat 0; positive Werte sind die Falle
STANDARD_SCHRITT = -1.0
LIVE_OBERGRENZE = 2000              # Episoden, nach denen ein Live-Lauf als „nicht erreicht“ abgebrochen wird
Q0_ABSTAND = 3.0                    # „ein wenig“ optimistisch / pessimistisch: Ruhewert plus / minus 3
Q0_RASTER = (-110.0, -103.0, -100.0, -97.0, -90.0, -20.0, -3.0, 0.0, 1.0, 3.0, 6.0, 9.0, 10.0, 12.0, 20.0, 40.0)   # eigener Anfangswert (nie fein um den Ruhewert)
STANDARD_Q0_EIGEN = 3.0
RUHEWERT_TOLERANZ = 1e-6            # |Anfangswert − Ruhewert| darunter gilt als „genau auf dem Ruhewert“

GLAUBEN = ("null", "optimistisch", "pessimistisch", "eigen")
GLAUBE_NAMEN = {
    "null": "Null für alles",
    "optimistisch": "ein wenig optimistisch",
    "pessimistisch": "ein wenig pessimistisch",
    "eigen": "eigener Wert (Zahl unten)",
}
GLAUBE_HILFE = (
    "Was der Roboter anfangs von jedem Feld glaubt, bevor er etwas erlebt hat. „Null für alles“: derselbe Zahlenwert 0 bei beiden Entwürfen. "
    "„Ein wenig optimistisch“ / „ein wenig pessimistisch“: je Entwurf 3 über bzw. 3 unter dem Ruhewert (dem Wert, bei dem sich ohne Treffer nichts ändert). "
    "„Eigener Wert“: dieselbe Zahl für beide Entwürfe."
)

# --- Namen und Farben ------------------------------------------------------------------------------------------------------------------------------
ENTWURF_NAMEN = {"spaerlich": "spärlich (nur am Ziel)", "dicht": "dicht (Abzug je Schritt)"}
ENTWURF_KURZ = {"spaerlich": "spärlich", "dicht": "dicht"}
COLOR_SPAERLICH = "#c0562b"
COLOR_DICHT = "#2c5aa0"
COLOR_OPTIMISTISCH = "#2F6B65"
COLOR_REGAL = "#9aa0a6"
COLOR_FREI = "#f3efe6"
COLOR_GRAU = "#d4d4d4"
COLOR_FALLE = "rgba(192,57,43,0.18)"

# --- Voreinstellungen (Presets) -------------------------------------------------------------------------------------------------------------------
PRESETS = {
    "Standard: Null für alles": dict(groesse=10, glaube="null", q0_eigen=STANDARD_Q0_EIGEN, seed=STANDARD_SEED, alpha=0.5, rutschen=0.0, eps=0.1, laeufe=5, schritt=-1.0),
    "Ein wenig optimistisch": dict(groesse=10, glaube="optimistisch", q0_eigen=STANDARD_Q0_EIGEN, seed=STANDARD_SEED, alpha=0.5, rutschen=0.0, eps=0.1, laeufe=5, schritt=-1.0),
    "Falle: Start unter dem Ruhewert": dict(groesse=10, glaube="eigen", q0_eigen=-3.0, seed=STANDARD_SEED, alpha=0.5, rutschen=0.0, eps=0.1, laeufe=5, schritt=-1.0),
    "Kleiner Schrittabzug": dict(groesse=10, glaube="null", q0_eigen=STANDARD_Q0_EIGEN, seed=STANDARD_SEED, alpha=0.5, rutschen=0.0, eps=0.1, laeufe=5, schritt=-0.01),
    "Kleines Raster": dict(groesse=6, glaube="null", q0_eigen=STANDARD_Q0_EIGEN, seed=STANDARD_SEED, alpha=0.5, rutschen=0.0, eps=0.1, laeufe=5, schritt=-1.0),
    "Kleines α": dict(groesse=8, glaube="null", q0_eigen=STANDARD_Q0_EIGEN, seed=STANDARD_SEED, alpha=0.1, rutschen=0.0, eps=0.1, laeufe=5, schritt=-1.0),
}
DEFAULT_PRESET = "Standard: Null für alles"
PRESET_HELP = {
    "Standard: Null für alles": "Raster 10 × 10, der Roboter glaubt anfangs überall 0, Schrittabzug −1 beim dichten Entwurf. Hier lernt der spärliche Entwurf deutlich langsamer.",
    "Ein wenig optimistisch": "Beide Entwürfe starten 3 über dem Ruhewert (spärlich 3, dicht −97). Der Unterschied verschwindet.",
    "Falle: Start unter dem Ruhewert": "Anfangswert −3 für beide: für den spärlichen Entwurf liegt das unter dem Ruhewert 0, für den dichten (Ruhewert −100) darüber. Bei diesem Raster und α = 0,5, ε = 0,1 bleiben die meisten spärlichen Läufe hängen (bei großem α und ε weniger).",
    "Kleiner Schrittabzug": "Der dichte Entwurf zieht nur 0,01 je Schritt ab (statt 1). Schon das reicht, um den Nullstart optimistisch zu machen.",
    "Kleines Raster": "Raster 6 × 6: der Unterschied zwischen spärlich und dicht ist kleiner als bei 10 × 10.",
    "Kleines α": "Raster 8 × 8, Schrittweite α = 0,1: spärlich und dicht liegen gleichauf (bei 6 × 6 ist spärlich mit α = 0,1 sogar schneller).",
}

# --- Texte, die an mehreren Stellen vorkommen -----------------------------------------------------------------------------------------------------
Q0_SERIE_OBERGRENZE = 10000          # Obergrenze der vorgerechneten Anfangswert-Reihe


# --- Textblöcke (App und README tragen dieselben Fassungen; tests/test_claims.py vergleicht sie) --------------------------------------------------------
HANDBEISPIEL_MARKDOWN = r"""
Raster 2 × 2 ohne Regale, kein Rutschen. Start $S$ unten links, Ziel $Z$ oben rechts, dazu $A$ (oben links) und $B$ (unten rechts). Beste Route: $S \to B \to Z$ (oder $S \to A \to Z$), zwei Schritte. $\gamma = 0{,}99$, $\alpha = 0{,}5$.

**Zwei Episoden mit demselben Weg:** Osten ($S \to B$), Norden ($B \to Z$). Update $Q \leftarrow Q + \alpha\,(r + \gamma \max Q' - Q)$.

| Start | Episode | $Q(S, \text{Osten})$ | $Q(B, \text{Norden})$ |
|---|---|---|---|
| spärlich, Anfangswert 0 | 1 | $0$ | $0 + 0{,}5\,(10 - 0) = 5$ |
| | 2 | $0{,}5 \cdot 0{,}99 \cdot 5 = 2{,}475$ | $5 + 0{,}5\,(10 - 5) = 7{,}5$ |
| dicht, Anfangswert 0 | 1 | $0{,}5\,(-1 + 0 - 0) = -0{,}5$ | $0{,}5\,(9 - 0) = 4{,}5$ |
| | 2 | $-0{,}5 + 0{,}5\,(-1 + 0{,}99 \cdot 4{,}5 + 0{,}5) = 1{,}4775$ | $4{,}5 + 0{,}5\,(9 - 4{,}5) = 6{,}75$ |
| dicht, Anfangswert −100 (der Ruhewert) | 1 | $-100 + 0{,}5\,(-1 + 0{,}99 \cdot (-100) + 100) = -100$ | $-100 + 0{,}5\,(9 + 100) = -45{,}5$ |
| | 2 | $-100 + 0{,}5\,(-1 + 0{,}99 \cdot (-45{,}5) + 100) = -73{,}0225$ | $-45{,}5 + 0{,}5\,(9 + 45{,}5) = -18{,}25$ |

(Im dichten Entwurf ist der Zielschritt $10 - 1 = 9$. In Episode 2 wird zuerst $Q(S,\text{Osten})$ mit dem Wert von $Q(B,\text{Norden})$ aus Episode 1 aktualisiert, dann $Q(B,\text{Norden})$.)
Auf dem Ruhewert −100 bleibt der erste Schritt folgenlos: $-1 + 0{,}99 \cdot (-100) = -100$, also ändert das Update nichts; erst der Zielschritt bringt Information.

**Wartezeit.** Ohne Treffer sind alle vier Aktionen im Gleichstand, der Roboter geht einen gleichverteilten Zufallsweg. Mit $s_t$ = Wahrscheinlichkeit, nach $t$ Schritten noch nicht am Ziel zu sein, gilt hier
$s_{t+1} = s_t - s_{t-1}/8$ mit $s_0 = s_1 = 1$ (aus den Übergängen: $S$ bleibt mit $\tfrac12$ stehen, geht mit je $\tfrac14$ nach $A$ oder $B$; $A$ und $B$ gehen mit je $\tfrac14$ zurück nach $S$ und je $\tfrac14$ ins Ziel).
Eine Episode hat höchstens $4\,(R + C) = 16$ Schritte: $s_{16} = 1\,607\,521 / 16\,777\,216 \approx 0{,}0958$, also trifft eine Episode das Ziel mit $q \approx 0{,}9042$; bis zum ersten Treffer vergehen im Mittel $1/q \approx 1{,}106$ Episoden.
Der Zufallsweg braucht im Mittel 8 Schritte von $S$ und je 6 von $A$ und $B$. Die optimalen Werte am Start, je unter der eigenen Belohnung: $0{,}99 \cdot 10 = 9{,}9$ (spärlich) und $-1 + 0{,}99 \cdot 9 = 7{,}91$ (dicht, mit Schrittabzug).

Die Tests `tests/test_algorithm.py` rechnen das nach.
"""

MATHE_MARKDOWN = r"""
**Gegeben und gesucht.** Gegeben ist ein Labyrinth mit Feldern $s$, vier Aktionen $a$ (Norden, Osten, Süden, Westen; gegen Regal oder Rand bleibt der Roboter stehen; mit Wahrscheinlichkeit $p$ wird statt $a$ eine der beiden Querrichtungen, je $p/2$, ausgeführt),
Start unten links und Ziel oben rechts (absorbierend). Die Belohnung ist $r = c$ je Schritt und zusätzlich $+10$ beim Betreten des Ziels, mit $c = 0$ (spärlich) oder $c = -1$ (dicht, auch andere Werte). Abzinsung $\gamma = 0{,}99$.
Der Roboter kennt das Labyrinth nicht und lernt mit **Q-Learning**: $Q(s,a) \leftarrow Q(s,a) + \alpha\,\big(r + \gamma \max_{a'} Q(s',a') - Q(s,a)\big)$, ε-gierig (mit Wahrscheinlichkeit $\varepsilon$ eine zufällige Aktion, sonst eine mit größtem $Q$; bei Gleichstand zufällig unter den Gleichen),
gestartet mit demselben Anfangswert $Q_0$ für alle Einträge. Gesucht: die Zahl der Episoden, bis die gierige Politik die Messlatte erreicht.

| Symbol | Bedeutung |
|---|---|
| $c$ | Schrittwert (spärlich 0, dicht −1) |
| $\gamma$, $\alpha$, $\varepsilon$ | Abzinsung (0,99), Schrittweite, Anteil zufälliger Schritte |
| $Q_0$ | Anfangswert jedes Eintrags |
| $F = c/(1-\gamma)$ | Ruhewert |
| $q$ | Wahrscheinlichkeit, dass ein Zufallsweg von $4\,(R+C)$ Schritten das Ziel erreicht |
| $V^*$ | bester erreichbarer Wert am Start unter der Messbelohnung (nur Ziel $+10$) |

**Ruhewert.** Hat ein Eintrag den Wert $F$ und ist der größte Folgewert ebenfalls $F$, dann ist $c + \gamma F = c + \gamma\,c/(1-\gamma) = c/(1-\gamma) = F$: das Update ändert nichts. Solange das Ziel noch nie getroffen wurde und alle Einträge $Q_0 = F$ sind, bleibt die ganze Tabelle bitgleich $F$.
**Ohne Ziel ist der Abstieg je Besuch** (alle Einträge $Q_0$): $Q_{\text{neu}} - Q_0 = \alpha\,(c + \gamma Q_0 - Q_0) = -\alpha\,(1-\gamma)\,(Q_0 - F)$. Über dem Ruhewert ($Q_0 > F$) sinkt jeder besuchte Eintrag, das Unbesuchte bleibt höher: der Roboter wählt Unbekanntes (Optimismus).
Unter dem Ruhewert ($Q_0 < F$) steigt jeder besuchte Eintrag, das Besuchte sieht besser aus als das Unbekannte: der Roboter wiederholt sich. Das ist eine **eigene Herleitung**, gestützt durch die Messungen in Abschnitt 4 und 6, keine zitierte Aussage.

**Wartezeit.** Auf dem Ruhewert sind alle vier Aktionen im Gleichstand, der Roboter geht einen gleichverteilten Zufallsweg. Die Episode des ersten Treffers ist dann geometrisch verteilt mit Erfolgswahrscheinlichkeit $q$ (Mittel $1/q$); $q$ lässt sich exakt rechnen und hängt nicht vom Rutschen $p$ ab.
In den Läufen der Demo stimmt das mit der Messung überein; Abweichungen im Einzelfall sind in README, Abschnitt „Befunde“, genannt.

**Gleichstandstoleranz.** Der Lerner behandelt Einträge als gleich, wenn sie sich um weniger als $10^{-9}$ unterscheiden. Ein Anfangswert knapp über $F$ wirkt deshalb noch wie $F$. Der Abstieg je Besuch ist $\alpha(1-\gamma)(Q_0 - F)$, bei $\alpha = 0{,}5$ unter der Toleranz bis $Q_0 - F \approx 2 \cdot 10^{-7}$; weil sich der Abstand über mehrere Besuche summiert, ist die **gemessene** Grenze niedriger: bis etwa $3 \cdot 10^{-8}$ wie der Ruhewert, ab $10^{-7}$ nicht mehr (README, Befund 3). Der Punkt $F$ selbst ist ein echter Fixpunkt; nur die Breite des „neutralen“ Bereichs darüber ist ein Toleranzeffekt.

**Einheiten.** Mit $Y = Q - F$ lautet das Update ohne Zieltreffer $Y \leftarrow Y + \alpha(\gamma \max Y' - Y)$: der Schrittwert fällt heraus. Nur der Zielschritt hat den Wert $\Delta = \text{Zielwert} + c - F$ (spärlich 10, dicht $9 + 100 = 109$). Das Lernen hängt daher nur an $u = (Q_0 - F)/\Delta$; spärlich mit $Q_0 = x$ und dicht mit $Q_0 = F + 10{,}9\,x$ laufen bei gleichem Zufalls-Seed Lauf für Lauf gleich ab (getestet).

**Was die Literatur sagt** (nur als gelesene Stellen; Beweise nicht durchgearbeitet): Sutton und Barto (2018, Abschnitt 17.4) beschreiben spärliche Belohnung (das ziellose Umherwandern nennen sie mit Minsky, 1961, „plateau problem“) und empfehlen statt Teilzielbelohnungen eine Anfangs-Wertfunktion, die das Lernen allerdings „nicht immer“ beschleunigt (Aussage der Autoren). Singh, Lewis, Barto und Sorg (2010) beobachten, dass eine negative Belohnung für „noch nicht satt“ die Q-Werte optimistisch initialisiert (Beobachtung der Autoren, nicht bewiesen).
Koenig und Simmons (1996, Machine Learning 22) untersuchen, wie viele Aktionen ein anfangs unwissender Agent bis zum ersten Erreichen eines Ziels braucht (deterministischer Zustandsraum, Lernrate 1, gierige Wahl, Ziel von überall erreichbar): mit Belohnung nur am Ziel und Anfangswert 0 ist die Zahl unbeschränkt (Irrfahrt), mit Abzug je Aktion und Anfangswert 0 oder mit Zielbelohnung 1, Abzinsung und Anfangswert 1 ist sie höchstens polynomiell in der Größe des Zustandsraums. Die Demo misst etwas anderes (ε-gierig, $\alpha < 1$ möglich, Episodenlimit, Episoden bis zur Messlatte).
"""

GRENZEN_MARKDOWN = """
* **Nur im Raster-Vehikel gemessen:** Raster 6 × 6 bis 12 × 12 (Verhältnisse in allen vier Größen und für p = 0; 0,1; 0,2; die Anfangswert-Reihe nur bei 10 × 10 und teilweise 8 × 8, die α-Reihe bei 6 × 6, 8 × 8 und 10 × 10; tiefe Fallen wie spärlich mit Anfangswert −100 sind nicht gerechnet, jede Zelle würde rund 150 s brauchen), tabellarisches Q-Learning,
  ε-gierig, **eine** konstante Zahl als Anfangswert für alle Einträge, Zielwert +10, γ = 0,99, Rutschen mit p ≤ 0,2. Kein neuronales Netz, keine Funktionsnäherung, keine Eligibility-Traces, keine Zählerboni.
* **Kein Satz über spärliche Belohnung allgemein:** Wo ein Lerner keine Tabelle mit konstantem Anfangswert hat (Policy-Gradient, Deep Q-Learning mit anderer Initialisierung), ist der Ruhewert nicht definiert;
  „der Anfangswert entscheidet“ ist dort **nicht gemessen**.
* **Mediane aus 100 Läufen** (20 Labyrinthe × 5 Wiederholungen), Bänder aus der Ziehung von Labyrinthen; Verhältnisse unter 1,3 sind bei 100 Läufen nicht von 1 zu trennen. Live-Versuche mit 5 oder 10 Läufen streuen stärker.
* **Die Größenaussage („der Abstand wächst mit dem Raster“) gilt am Ruhewert für α ≥ 0,25 in den gemessenen Rastern 6 × 6, 8 × 8 und 10 × 10** (bei 6 × 6 und α = 0,25 nur knapp über 1); bei α = 0,1 kehrt sie sich um: 6 × 6 spärlich schneller, 8 × 8 gleichauf, 10 × 10 langsamer.
* **Ursachen sind Deutungen:** dass Information je Zieltreffer etwa einen Schritt rückwärts wandert und dass die Wiederholungsfalle unter dem Ruhewert entsteht, ist durch die Zahlen gestützt, aber nicht einzeln geprüft.
* **Die Falle ist kein Absorptionszustand:** unter dem Ruhewert „sitzt der Roboter meist fest“ gilt für 10 × 10, α = 0,5, ε = 0,1 (87 bis 98 von 100 Läufen). Bei großem α und großem ε entkommt er oft: im Live-Versuch mit α = 1,0 und ε = 0,3 erreichten in 6 × 6 alle 10 Läufe die Messlatte. In einem Teil der Läufe findet er das Ziel durch zufälliges Erkunden doch noch.
* **Der Ruhewert gilt für die Tabelle, nicht für das Raster darüber hinaus:** ein Anfangswert bis etwa 3·10⁻⁸ über dem Ruhewert wirkt (α = 0,5) wegen der Gleichstandstoleranz noch wie der Ruhewert, ab 10⁻⁷ nicht mehr (die Formel 2·10⁻⁷ gilt nur für einen einzigen Besuch); der Ruhewert selbst ist ein echter Fixpunkt.
* **Nicht unabhängig nachgerechnet:** Die Prüfung hat Wartezeit-Orakel, 2 × 2-Handzahlen und die Verhältnisse für 6 × 6 und 8 × 8 mit eigenem Code bestätigt; die Reihen für 10 × 10 und 12 × 12 sind nur mit dem Kern des Autors gemessen.
* **Anfangswerte verschiedener Entwürfe vergleicht man nur über u** = (Anfangswert − Ruhewert) / (Zielschritt − Ruhewert): gleicher Zahlenwert heißt bei spärlich und dicht nicht gleiche Lage.
* **Rechenzeiten** stammen von einem Rechner mit einem BLAS-Thread, nicht von Streamlit Cloud.
"""
