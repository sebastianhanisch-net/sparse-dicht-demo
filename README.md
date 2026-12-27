# Spärlich oder dicht? Lernt der Roboter langsamer, wenn es nur am Ziel eine Belohnung gibt?

**Live-Demo:** [sebastianhanisch-sparse-dicht-demo.streamlit.app](https://sebastianhanisch-sparse-dicht-demo.streamlit.app/) · **Code:** [github.com/sebastianhanisch-net/sparse-dicht-demo](https://github.com/sebastianhanisch-net/sparse-dicht-demo)

Interaktive Konzept-Demo, Stück 2 der Reihe „Reward Design: Die Belohnung ist die Stellschraube“. Ein Lagerroboter lernt per **tabellarischem Q-Learning**, ε-gierig, den Weg durch ein Labyrinth aus Regalen.
Die Belohnung ist **spärlich** (+10 nur am Ziel) oder **dicht** (zusätzlich −1 je Schritt). Beide bestellen dieselbe beste Route; gefragt ist, **wie schnell** der Roboter sie findet.

## Warum diese Demo?

Sutton und Barto beschreiben in Abschnitt 17.4 das Problem spärlicher Belohnung (das ziellose Umherwandern nennen sie mit Minsky, 1961, „plateau problem“). Die Messung hier zeigt eine **Einschränkung**: Nicht die Dichte kostet, sondern **ob der Anfangswert der Q-Tabelle den Roboter zum Probieren treibt**.
Entscheidend ist der **Ruhewert F = r / (1 − γ)** (r = Schrittwert; spärlich r = 0, dicht r = −1, daraus bei γ = 0,99 F = 0 bzw. F = −100): Hat jeder Eintrag der Tabelle den Wert F, ändert sich bis zum ersten Zieltreffer nichts. Darüber probiert der Roboter systematisch Neues, darunter wiederholt er sich.

## Modell und Methodik

* **Vehikel:** quadratisches Raster (6 × 6 bis 10 × 10 live, 12 × 12 vorgerechnet), Regale 22 %, Start unten links, Ziel oben rechts, Aktionen Norden, Osten, Süden, Westen, optional Rutschen p ∈ {0; 0,1; 0,2} (mit Wahrscheinlichkeit p in eine der beiden Querrichtungen), Episodenlänge 4 (Zeilen + Spalten).
* **Lerner:** tabellarisches Q-Learning, ε-gierig (ε = 0,1), Schrittweite α = 0,5, γ = 0,99, eine konstante Zahl als Anfangswert für alle Einträge. Gleichstände bricht der Lerner zufällig unter den Gleichen (Toleranz 10⁻⁹).
* **Messlatte:** Der Roboter hat gelernt, sobald seine gierige Politik, **exakt ausgewertet** unter der Messbelohnung „nur Ziel +10“, mindestens 95 % des Optimums erreicht (exakte Auswertung statt Stichprobe). Die gierige Politik wird nach jeder Episode bis 100, danach alle 5 Episoden (bis 1 000) und alle 25 (bis 10 000) geprüft; Mediane über 100 sind deshalb obere Grenzen, auf 5 bzw. 25 Episoden genau.
* **Zufall:** SplitMix64, zählerbasiert (kein `numpy.random`): jeder Wurf hängt nur von (Zufalls-Seed, Strom, Lauf, Zähler) ab, ein Lauf allein ist bitgleich dem Lauf im Stapel.
* **Zwei Rechenwege:** Der Live-Versuch rechnet 5 oder 10 Läufe (je ein eigenes Labyrinth) mit höchstens 2 000 Episoden. Die Abschnitte „Der Anfangswert entscheidet“, „Warum das Raster zählt“ und „Schrittwert“ zeigen eine **vorgerechnete Tabelle** (`sdn_tabellen.json`, erzeugt von `tools/sdn_tabellen.py` mit denselben Funktionen wie die App): je Zelle 100 Läufe (20 Labyrinthe × 5 Wiederholungen).
* **Bänder:** 95-%-Band des Verhältnisses der Mediane aus 2 000 Ziehungen von 20 Labyrinthen mit Zurücklegen (Ziehwürfe aus dem SplitMix64-Strom). „k von 20 Labyrinthen“ zählt Labyrinthe, in denen das Verhältnis der Labyrinth-Mediane über 1 bzw. über 2 liegt.

## Befunde (jede Zahl mit ihren Voraussetzungen; `tests/test_claims.py` rechnet jede nach)

Voraussetzungen, wenn nicht anders genannt: tabellarisches Q-Learning, α = 0,5, ε = 0,1, γ = 0,99, Raster ohne Rutschen (p = 0), 100 Läufe je Zeile, Messlatte 95 %, Mediane der Episoden bis zur Messlatte.

**1. Mit Anfangswert 0 für beide Entwürfe ist spärlich langsamer, und der Abstand wächst mit dem Raster** (Verhältnis der Mediane spärlich / dicht, Anfangswert 0 bei beiden, p = 0, 100 Läufe je Zeile, Band: 95 %, Ziehung von 20 Labyrinthen):

| Raster | freie Felder (Median) | q (Zufallsweg trifft Ziel) | 1/q | spärlich (Median) | dicht (Median) | Verhältnis [Band] | Labyrinthe über 1 / über 2 | erster Treffer, spärlich (Median) |
|---|---|---|---|---|---|---|---|---|
| 6 × 6 | 29 | 0,0808 [0,0337; 0,1361] | 12,4 | 42 | 22 | 1,9 [1,6; 2,3] | 20 / 9 von 20 | 9 |
| 8 × 8 | 50,5 | 0,0235 [0,0016; 0,0373] | 42,6 | 155 | 43 | 3,6 [3,2; 4,5] | 20 / 19 von 20 | 43,5 |
| 10 × 10 | 76 | 0,0085 [0,0011; 0,0194] | 118,2 | 417,5 | 71 | 5,9 [4,2; 8,4] | 20 / 20 von 20 | 89,5 |
| 12 × 12 | 112,5 | 0,0036 [0,0006; 0,0093] | 283,8 | 982,5 | 120 | 8,2 [6,5; 11,2] | 20 / 20 von 20 | 264,5 |

Mit Rutschen p = 0,1 und p = 0,2 liegt das Verhältnis bei 10 × 10 bei 4,7 [3,5; 6,7] und 4,0 [3,4; 5,2] (die Zahl der freien Felder und q sind davon nicht berührt: q ist für alle drei p gleich, weil ein Zufallsweg unter Gleichverteilung die Querrichtungen gleich oft wählt).
Dieselbe Einstellung (10 × 10, spärlich, Anfangswert 0, p = 0) hat in dieser README drei Mediane, weil jede Zeile eigene Zufalls-Seeds hat: 417,5 hier, 425 in Befund 3, 370 in Befund 4; so weit liegen Mediane aus je 100 Läufen auseinander.
Der erste Zieltreffer ist nur ein Teil der Lernzeit: bei 10 × 10 fällt er im Median in Episode 89,5, die Messlatte erreicht der spärliche Roboter im Median nach 417,5 Episoden.

**2. Dichte und Anfangswert sind dieselbe Stellschraube: gleiche relative Lage heißt dasselbe Verfahren.** Mit Y = Q − F (Q minus Ruhewert) lautet das Update ohne Zieltreffer Y ← Y + α (γ · max Y′ − Y); der Schrittwert fällt heraus. Nur der Zielschritt hat den Wert Δ = Zielwert + Schrittwert − F (spärlich 10, dicht 9 + 100 = 109).
Das Lernen hängt deshalb nur an u = (Anfangswert − F) / Δ. Spärlich mit Anfangswert x und dicht mit Anfangswert −100 + 10,9 · x sind dasselbe Verfahren in anderer Einheit: bei gleichem Zufalls-Seed ist die Episodenzahl bis zur Messlatte in **100 von 100 Läufen gleich**, in jeder der 11 geprüften Zellen (6 × 6, p = 0: x = 0, 1, 3, 6, 10, 20, 40; 8 × 8, p = 0: x = 0, 10; 6 × 6, p = 0,2: x = 1, 20; 100 Läufe je Zelle).
Daraus folgt für die Verhältnistabelle: Die Paare „spärlich 10, dicht 9“ (u = 1) und „spärlich 0, dicht −100“ (u = 0) sind Wiederholungen derselben Messung mit anderen Zufalls-Seeds. Ihre Verhältnisse liegen in allen 12 Zellen (Raster 6 × 6 bis 12 × 12, p = 0; 0,1; 0,2) zwischen 0,93 und 1,04 (u = 1) bzw. zwischen 0,84 und 1,24 (u = 0), und alle zwölf Bänder des ersten Paars umschließen 1.
Diese Spannen sind **reines Rauschen durch den Zufalls-Seed**, kein Unterschied zwischen den Entwürfen. Beim zweiten Paar schließen zwei Bänder die 1 aus (p = 0,2: 8 × 8: 0,84 [0,75; 0,96]; 10 × 10: 1,24 [1,01; 1,41]), obwohl die Verfahren gleich sind: die Bänder (Ziehung von Labyrinthen) erfassen die Streuung durch den Zufalls-Seed nicht ganz. Verlässlicher ist die Faustregel „Verhältnisse unter 1,3 sind bei 100 Läufen nicht von 1 zu trennen“.
Das Verhältnis ist also kein Dichte-Effekt: dicht wird so langsam wie spärlich, sobald es relativ zum Zielschritt gleich startet.

**3. Der Anfangswert entscheidet, und die Klippe liegt am Ruhewert** (10 × 10, p = 0, α = 0,5, Obergrenze 10 000 Episoden; „10 000 (k)“ heißt: k von 100 Läufen erreichten die Messlatte nicht):

| Anfangswert | spärlich (Ruhewert 0) | dicht (Ruhewert −100) |
|---|---|---|
| −200 | – | 10 000 (92) |
| −110 | – | 10 000 (97) |
| −103 | – | 10 000 (88) |
| −100,1 | – | 10 000 (87) |
| −100 | – | 420 |
| −99,99 | – | 61 |
| −99,9 | – | 59 |
| −99,7 | – | 58 |
| −99 | – | 59 |
| −97 | – | 60 |
| −90 | – | 59 |
| −20 | 10 000 (98) | 65 |
| −3 | 10 000 (95) | 69,5 |
| −0,1 | 10 000 (88) | – |
| 0 | 425 | 70,5 |
| 0,01 | 59,5 | – |
| 0,1 | 59,5 | – |
| 0,3 | 60 | – |
| 1 | 60 | – |
| 3 | 61 | 71 |
| 6 | 62 | 80 |
| 9 | – | 115 |
| 10 | 120 | – |
| 12 | 285 | 150 |
| 20 | 710 | 210 |
| 40 | 1325 | 342,5 |

* **Darunter** (7 gemessene Anfangswerte unter dem Ruhewert) erreichten 87 bis 98 von 100 Läufen die Messlatte in 10 000 Episoden nicht („sitzt meist fest“; kein Absorptionszustand, ein Teil der Läufe findet das Ziel trotzdem). Das gilt für 10 × 10, α = 0,5, ε = 0,1. Im Live-Versuch der App (Obergrenze 2 000 Episoden, 10 Labyrinthe, spärlich mit Anfangswert −3, Zufalls-Seed 0) erreichten bei α = 0,5 und ε = 0,1 in 6 × 6 sechs von 10 und in 10 × 10 zehn von 10 Läufen die Messlatte nicht, bei α = 1,0 und ε = 0,3 in 6 × 6 null von 10, in 8 × 8 einer von 10 und in 10 × 10 fünf von 10: die Falle hängt von α und ε ab.
* **Genau darauf** (spärlich 0, dicht −100) warten beide auf den Zufall: Median 425 und 420 Episoden.
* **Knapp darüber** (0,01 bis 0,3 über dem Ruhewert) liegen alle Mediane zwischen 58 und 61. Mit passendem Anfangswert ist spärlich so schnell wie dicht: der beste Median ist spärlich 59,5 (Anfangswert 0,01), dicht 58 (Anfangswert −99,7).
* **Das Fenster ist in absoluten Zahlen unsymmetrisch, aber das ist eine Einheitenwirkung (Befund 2):** dicht ist von −90 bis 6 flach (59 bis 80), spärlich hat ein schmales Fenster (Anfangswert 1 bis 6: 60 bis 62) und steigt danach steil (Anfangswert 20: 710 gegen dicht 210 bei gleichem Anfangswert). Derselbe absolute Überschuss ist bei dicht relativ zum Zielschritt 10,9-mal kleiner als bei spärlich (u = 20 / 10 = 2,0 gegen 120 / 109 = 1,1); „gleicher Anfangswert“ vergleicht also verschiedene Lagen. Der beste Anfangswert liegt nicht an der oberen Schranke (spärlich Anfangswert 10: 120, Anfangswert 1: 60).
* **Die Gleichstandstoleranz reicht bis etwa 3·10⁻⁸ über dem Ruhewert, nicht bis 2·10⁻⁷** (10 × 10, α = 0,5, 100 Läufe): spärlich mit Anfangswert 10⁻⁸ und 3·10⁻⁸ über dem Ruhewert hat den Median 397,5 und 405 (wie der Ruhewert, 425), bei 10⁻⁷ nur noch 92, bei 10⁻⁶ 60; dicht (Ruhewert −100 plus 10⁻⁸, 3·10⁻⁸, 10⁻⁷, 10⁻⁶): 395, 405, 95, 60,5. Die Formel 10⁻⁹ / (α (1 − γ)) = 2·10⁻⁷ beschreibt nur den Abstieg bei einem einzigen Besuch; weil sich der Abstand über Besuche summiert, liegt die gemessene Grenze tiefer. Zwischen 3·10⁻⁸ und 10⁻⁷ ist nicht gemessen.
* Kleines Raster 8 × 8, p = 0 (nur ein Ausschnitt der Reihe): spärlich 157,5 bei Anfangswert 0 gegen 38 bei Anfangswert 1; dicht 160 bei −100 gegen 43,5 bei Anfangswert 0; dicht −110: 71 von 100 Läufen ohne Messlatte.

**4. Schrittwert statt Schalter** (10 × 10, p = 0, Anfangswert 0 für alles, Ziel +10, Obergrenze 10 000): Median der Episoden bei Schrittwert −1: 71, −0,5: 66, −0,1: 61,5, −0,01: 60, 0: 370, +0,01: 10 000 (97 von 100 ohne Messlatte), +0,05: 10 000 (95 von 100). Schon ein Abzug von 0,01 je Schritt (Ruhewert −1, Anfangswert 0 darüber) macht den Nullstart optimistisch; ein kleiner Gewinn je Schritt (Ruhewert +1 und +5, Anfangswert 0 darunter) ist die Falle. Der Fall Schrittwert 0 hat hier eigene Zufalls-Seeds (370), derselbe Fall steht in Befund 3 mit anderen Seeds bei 425: so weit können zwei Mediane aus je 100 Läufen auseinanderliegen.

**5. Die Schrittweite α: die Größenaussage hat eine Voraussetzung** (Anfangswert 0 für beide, p = 0, α-Reihe mit eigenen Zufalls-Seeds, 100 Läufe je Zeile):

| Raster | α | Verhältnis [Band] | Labyrinthe über 1 / über 2 |
|---|---|---|---|
| 6 × 6 | 0,1 | 0,67 [0,60; 0,78] | 2 / 1 von 20 |
| 6 × 6 | 0,25 | 1,34 [1,18; 1,65] | 18 / 4 von 20 |
| 6 × 6 | 0,5 | 1,81 [1,50; 2,15] | 19 / 11 von 20 |
| 6 × 6 | 1 | 2,42 [2,09; 2,88] | 20 / 15 von 20 |
| 8 × 8 | 0,1 | 0,94 [0,75; 1,22] | 9 / 2 von 20 |
| 8 × 8 | 0,25 | 2,18 [1,85; 2,78] | 19 / 13 von 20 |
| 8 × 8 | 0,5 | 3,37 [2,99; 4,15] | 20 / 19 von 20 |
| 8 × 8 | 1 | 5,00 [3,92; 6,21] | 20 / 20 von 20 |
| 10 × 10 | 0,1 | 1,41 [1,26; 1,64] | 18 / 5 von 20 |
| 10 × 10 | 0,25 | 3,15 [2,43; 4,04] | 20 / 16 von 20 |
| 10 × 10 | 0,5 | 5,63 [4,18; 7,50] | 20 / 20 von 20 |
| 10 × 10 | 1 | 8,24 [6,97; 11,06] | 20 / 20 von 20 |

Bei α = 0,1 kehrt sich das Vorzeichen mit dem Raster um: 6 × 6: 0,67 [0,60; 0,78], spärlich ist schneller (Band unter 1); 8 × 8: 0,94 [0,75; 1,22], gleichauf; 10 × 10: 1,41 [1,26; 1,64], spärlich langsamer.
Bei α ≥ 0,25 liegt das Verhältnis in allen drei gemessenen Rastern (6 × 6, 8 × 8, 10 × 10) über 1 und wächst mit dem Raster; bei 6 × 6 und α = 0,25 ist es nur knapp über 1 (1,34 [1,18; 1,65]). Die Aussage „spärlich ist langsamer, und der Abstand wächst mit dem Raster“ gilt am Ruhewert also für α ≥ 0,25 in diesen drei Rastern, nicht für α = 0,1.
(6 × 6, α = 0,5 hat in der α-Reihe 1,81 [1,50; 2,15], in der Verhältnistabelle 1,9 [1,6; 2,3]: andere Zufalls-Seeds.)

**6. Nicht gemessen oder nur gedeutet:** dass Information je Zieltreffer etwa einen Schritt rückwärts wandert, dass ein hoher Überschuss bei kleinem α lange braucht, um zu den echten Werten abzusinken, und dass die Falle durch Wiederholen des schon Besuchten entsteht, sind **Deutungen**, gestützt von den Zahlen, nicht einzeln geprüft. Die Reihe zu ε ist in der Tabelle, trägt aber keine Aussage der App.

## Grenzen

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

## Verifikation

* **Handrechnung:** das 2 × 2-Beispiel der App (Q-Updates, Wartezeit, Optimalwerte) ist mit Bruchzahlen und einer eigenen Schleife ohne den Kern nachgerechnet (`tests/test_algorithm.py`).
* **Orakel:** die Wahrscheinlichkeit q des Zufallswegs gegen eine unabhängige Verteilungsrechnung (`tests/test_orakel.py`).
* **Eigenschaften:** Tabelle bleibt bis zum ersten Treffer bitweise unverändert, erster Treffer geometrisch (viele feste Zufalls-Seeds, eigener Kolmogorow-Smirnow-Test ohne scipy), Negativkontrolle, Lauf allein gleich Lauf im Stapel, gleiche optimale Aktionsmenge beider Entwürfe (`tests/test_eigenschaften.py`).
* **Kern-Referenz:** Zufallsfolge, Welt, Löser und Lerner gegen feste Referenzwerte (`tests/test_kern_referenz.py`).
* **Aussagen:** `tests/test_claims.py`, `tests/test_verdicts.py`, `tests/test_presets.py`, `tests/test_edge_cases.py`, `tests/test_app.py`, `tests/test_layout.py`, `tests/test_footer.py`, `tests/test_runtime_imports.py`.

## Dateien

| Datei | Inhalt |
|---|---|
| `app.py` | Streamlit-App |
| `sdn_rng.py`, `sdn_welt.py`, `sdn_loeser.py`, `sdn_lerner.py` | Kern: SplitMix64, Labyrinth, exakte Löser, Q-Learning (Kopie des gemeinsamen Kerns der Reihe, nur Importe umbenannt) |
| `sdn_ersttreffer.py` | Lerner mit Zähler für den ersten Zieltreffer und mehreren Messlatten |
| `sdn_evaluation.py` | Entwürfe, Ruhewert, Live-Läufe, Wertkarten, Wartezeit-Orakel |
| `sdn_precomputed.py`, `sdn_tabellen.json`, `tools/sdn_tabellen.py` | vorgerechnete Tabelle, Lesen und Erzeugen |
| `sdn_urteile.py`, `sdn_visualization.py`, `sdn_presets.py`, `sdn_layout.py`, `sdn_constants.py` | Texte, Diagramme, Voreinstellungen, fester Kopf, Konstanten |
| `tests/` | Testsuite |

## Bewusst nicht umgesetzt

* Kein neuronales Netz, keine Funktionsnäherung, keine Eligibility-Traces, keine Zählerboni (Neugier-Bonus, gelbes Stück 11 der Reihe) und keine Fortschrittsboni (Stück 5).
* Keine Belohnungsformung durch Potenziale (Stück 3), keine falsch spezifizierte Belohnung (Stück 1).
* Kein freier Anfangswert nahe am Ruhewert (Gleichstandstoleranz): der Regler hat ein Gitter, das nie fein um den Ruhewert liegt.

## Lokal ausführen

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

Die Suite hat 186 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14 (gemessen bei starker paralleler Last des Rechners: 15 Minuten 47 Sekunden; ohne Last deutlich weniger); die Linux-CI läuft mit Python 3.12 und war für den ersten veröffentlichten Stand grün. Die beiden AppTests mit allen Reglern am Maximum (10 × 10, 10 Läufe, Obergrenze 2 000 Episoden) brauchen rund 30 s Rechenzeit; der Test prüft die Rechenzeit des Prozesses (unter 120 s), nicht die Wanduhr. Die längsten Tests sind die Nachrechnungen in `tests/test_claims.py` (Skalenäquivalenz, Falle im Live-Versuch, je rund 1 bis 2 Minuten bei Last) und der Geometrie-Test des ersten Treffers (rund 30 s).

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
