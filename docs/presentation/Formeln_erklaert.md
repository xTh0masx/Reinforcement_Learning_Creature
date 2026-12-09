# Die Formeln der Präsentation – genau erklärt

Spickzettel für den Vortrag. Alle Zahlen sind mit dem Code abgeglichen:
`sim/locomotion_env.py` (Lauf-Belohnung), `sim/creature_env.py` (Jagd-Belohnung),
`train_locomotion.py` / `train.py` (PPO), `sim/symmetry.py` (Spiegel-Zusatz), `eval_all_checkpoints.py` (Bewertung).

---

## 1. Lauf-Belohnung (Folie „So wird Laufen belohnt“)

```
r = T × (0,2 + 0,8 · Ä) × Q          50-mal pro Sekunde
```

**Die Idee in einem Satz:** Punkte gibt es nur, wenn das Tier *gleichzeitig* das richtige Tempo läuft,
dabei wie das Vorbild-Tier aussieht und sauber läuft. Jeder Faktor liegt zwischen 0 und 1.

### Warum multiplizieren statt addieren?
- Addiert (frühe Versionen: Belohnung minus Strafen) lohnte sich **Stillstehen**: Wer sich nicht bewegt,
  stolpert nicht, zappelt nicht und verliert am wenigsten Punkte.
- Multipliziert: Ist ein Faktor fast 0, ist das ganze Produkt fast 0. Stillstehen bei Lauf-Auftrag macht
  T klein, also gibt es nichts, egal wie ruhig das Tier steht.

### T – Tempo-Treue: „Macht das Tier, was das Jagd-Gehirn will?“
```
T = exp(−Δv² / τ²) · exp(−Δω² / τ′²)
τ  = 0,5 · |v_soll| + 0,1 m/s        (Tempo)
τ′ = 0,5 · |ω_soll| + 0,15 rad/s     (Drehung)
```
- Δv = Ist-Tempo minus Soll-Tempo (genau genommen kommt das seitliche Rutschen noch dazu), Δω = Fehler der Drehgeschwindigkeit.
- `exp(−x²)` ist eine Glockenkurve: 0 Fehler → 1, Fehler = τ → 0,37, doppelter Fehler → 0,02.
- **τ wächst mit dem Tempo:** Bei 4 m/s darf man absolut mehr danebenliegen als bei 0,6 m/s. Das ist fair,
  weil ein Fehler relativ zum Auftrag zählt.
- **Stillstehen:** Soll 0,6 m/s, Ist 0 → τ = 0,4 → T = exp(−(0,6/0,4)²) = exp(−2,25) ≈ **0,11**.
  (Auf der Folie steht „T ≈ 0“, genauer sind es rund 10 %.)

### Ä – Tierähnlichkeit: „Läuft es wie ein Insekt bzw. ein Wolf?“
Ä ist der **Mittelwert** mehrerer Teilnoten zwischen 0 und 1:
- **Takt** = Anteil Standbeine, die laut innerer Uhr unten sein sollen und unten sind, plus Anteil Schwungbeine,
  die oben sein sollen und oben sind, minus 1 (mindestens 0). Beide perfekt → 1 + 1 − 1 = 1; Zufall → etwa 0.
  Die *innere Uhr* (Gangtakt) sagt für jedes Bein, wann es am Boden sein soll – beim Myrranox zwei Dreiergruppen
  im Wechsel, beim DC die Wolf-Reihenfolge.
- **Rhythmus** = exp(−mittlerer Gelenkfehler² / 0,35²): Wie nah schwingen Hüfte, Knie, Knöchel an einer
  Vorlage-Bewegung? 0,35 rad ≈ 20° Fehler ergibt 0,37.
- **Takt zählt doppelt** (ab Version 12): Er steht zweimal in der Liste der Teilnoten.
- **DC zusätzlich:** Hinterpfote tritt in die Spur der Vorderpfote, Arme in Ruhehaltung, und bis 1,2 m/s die
  **Wolf-Regeln** (gleicher Takt vorn/hinten, immer ≥ 2 Pfoten am Boden, flache Schritte ≤ 8 cm, Kopf tief).
- **Warum 0,2 + 0,8 · Ä?** Auch ein Tier mit falschem Gang behält 20 % der Punkte. So lernt es zuerst
  überhaupt vorwärtszukommen und danach schöner zu laufen. (Früher waren es 40 %, das war zu bequem.)

### Q – Qualität: „Ruhiger Rumpf, kein Stolpern, wenig Kraft“
```
Q = exp(−Σ cᵢ · pᵢ)
```
- pᵢ = gemessene Unschönheit (z. B. Neigung des Rumpfs, Wippen = Auf-und-ab-Geschwindigkeit, Ruck = Gelenkbeschleunigung,
  Rutschen der Füße, Bauch am Boden, Energie = mechanische Leistung).
- cᵢ = wie teuer sie ist: Neigung 6, Wippen 3 (DC ab v12: 5), Ruck 1, Rutschen 1, Bauch am Boden 1, Energie 0,08.
  Es gibt noch rund 15 weitere kleine Posten (z. B. Kopf ruhig halten beim DC, Antippen statt Schritt, Gelenk am Anschlag).
- Keine Unschönheit → exp(0) = 1. Summe 0,3 → 0,74. Summe 1 → 0,37. Wird nie negativ.
- Beim Sprint zählen die Kosten weniger (ab 1,2 m/s langsam ausgeblendet, voll ab 2,5 m/s), weil Sprinten von Natur aus wilder ist.
- **Sturz:** Die Übung endet sofort und es gibt **−10 Punkte**. (Auf der Folie steht nur „beendet die Übung“.)

### Rechenbeispiel (von der Folie)
Soll 0,6 m/s, Ist 0,5 m/s, Drehung stimmt:
- τ = 0,5 · 0,6 + 0,1 = 0,4 → T = exp(−(0,1/0,4)²) = exp(−0,0625) = **0,94**
- Ä = 0,8 → 0,2 + 0,8 · 0,8 = **0,84**
- Σ cᵢpᵢ = 0,3 → Q = exp(−0,3) = **0,74**
- r = 0,94 × 0,84 × 0,74 ≈ **0,58** Punkte für diesen einen Fünfzigstel-Sekunden-Schritt.

---

## 2. Jagd-Belohnung (Folie „So wird Jagen belohnt“)

10-mal pro Sekunde (alle 0,1 s) wird zusammengezählt (hier wird **addiert** – das Jagd-Gehirn steuert nur
Richtung und Tempo, die Stillstand-Falle gab es hier nicht):

| Ereignis | Punkte |
|---|---|
| Beute gefangen | +1,0 × Hunger (Hunger 0…1: wer hungrig ist, profitiert mehr) |
| Satt sein | +0,01 × (1 − Hunger) pro Schritt |
| Näher an die Beute | Φ_neu − Φ_alt |
| Müde am Ruheplatz | +0,02 |
| Eindringling im eigenen Revier anlaufen (≤ 8 m) | +0,02 pro Schritt *(nicht auf der Folie)* |
| Eindringling vertrieben | +0,5 |
| Näher als 2 m an einem Rivalen | −0,1 pro Schritt *(nicht auf der Folie)* |
| Außerhalb des Reviers | −0,01 × (1 + d/10 m), höchstens × 3 |
| Im fremden Revier | −0,01 |
| Gegen ein Hindernis | −0,5 je Stoß |
| Hunger bei 100 % | −0,02 |
| Verhungert (60 s bei 100 %) | −5 und Ende |

### Das Potential Φ (Führung zur Beute)
```
Φ = −2 · Hunger · d / 30 m        d = Abstand zur nächsten sichtbaren Beute, höchstens 30 m
Belohnung pro Schritt: Φ_neu − Φ_alt
```
- Φ ist immer ≤ 0; näher an der Beute = weniger negativ = besser. Je hungriger, desto steiler.
- **Beispiel:** Hunger 0,8, von 20 m auf 19 m: Φ von −1,067 auf −1,013 → **+0,053** Punkte.
  Wieder 1 m weg: −0,053. Hin und her laufen bringt also nichts.
- **Warum ändert das das Ziel nicht?** Über eine ganze Episode summieren sich die Differenzen zu
  Φ_Ende − Φ_Start (Teleskopsumme). Diese Summe hängt nur von Anfang und Ende ab, nicht vom Weg; man kann sie
  nicht „farmen“. Deshalb bleibt das beste Verhalten dasselbe wie ohne Führung (Potential-Shaping, Ng et al. 1999).
  Die Führung macht nur das Finden schneller.
- Detail: Es wird **ohne Abzinsung** (γ = 1 im Shaping) gerechnet. Mit γ < 1 hätte ein negatives Φ beim
  Stillstehen rund +4 Punkte pro Episode geschenkt.

---

## 3. PPO (Folie „PPO und vier Zusätze“)

```
L(θ) = E[ min( r · Â , clip(r, 1−ε, 1+ε) · Â ) ]
r = π_neu(a|s) / π_alt(a|s)      ε = 0,2
```

**Begriffe:**
- **π(a|s)** – die *Policy*, also das Gehirn: Wahrscheinlichkeit, in Lage s die Aktion a zu wählen.
- **r** – wie viel wahrscheinlicher die neue Version des Gehirns die gleiche Aktion wählt als die alte.
  r = 1,3 heißt: 30 % wahrscheinlicher.
- **Â (Vorteil)** – war die Aktion besser (Â > 0) oder schlechter (Â < 0) als erwartet?
- **Actor** = der Teil, der die Bewegung wählt (π). **Critic** = der Teil, der schätzt, wie gut die Lage ist (V(s)).
  Der Critic liefert die „Erwartung“, mit der Â berechnet wird.

**Was die Formel tut:** Gute Aktionen wahrscheinlicher machen, schlechte unwahrscheinlicher – aber pro Lernrunde
höchstens um ±20 %.
- Gute Aktion, Â = +2, r = 1,3: ohne Grenze 2,6, mit Grenze 1,2 · 2 = 2,4 → min = **2,4**. Über +20 % hinaus
  gibt es keinen Anreiz mehr.
- Schlechte Aktion, Â = −1, r = 0,7: 0,7 · (−1) = −0,7, geklippt 0,8 · (−1) = −0,8 → min = **−0,8**.
  Das `min` nimmt immer die vorsichtigere Schätzung.
- **Warum?** Ohne Grenze kann ein einziger großer Lernschritt ein schon gut laufendes Gehirn zerstören.

**GAE (λ = 0,95)** – so wird Â geschätzt:
```
δ_t = r_t + γ · V(s_t+1) − V(s_t)                (Überraschung in einem Schritt)
Â_t = δ_t + (γλ) · δ_t+1 + (γλ)² · δ_t+2 + …    (gewichtete Summe der nächsten Überraschungen)
```
- γ = Abzinsung: Wie viel zählt die Zukunft? 0,99 beim Laufen (Horizont ≈ 100 Schritte = 2 s),
  0,995 beim Jagen (≈ 200 Schritte = 20 s, denn Jagen braucht Geduld).
- λ = 0,95 mischt kurze (genau, aber kurzsichtig) und lange (weitsichtig, aber verrauscht) Schätzungen.

**Einstellungen:**
- Lauf-Gehirn: 2 × 256 Neuronen (Actor und Critic getrennt), 8 Welten parallel, Lernrate 0,0003, γ = 0,99,
  512 Schritte je Welt pro Runde, 5 Lern-Durchgänge, Abbruch der Runde, wenn sich das Gehirn zu stark ändert (KL > 0,03).
- Jagd-Gehirn: 2 × 128 Neuronen, Lernrate 0,0003, γ = 0,995, 2048 Schritte je Welt, 10 Durchgänge,
  kleiner Neugier-Bonus (Entropie 0,005).

### Die vier Zusätze
1. **Spiegel-Symmetrie:** Zusatz-Verlust `w · ‖μ(spiegel(s)) − spiegel(μ(s))‖²` mit w = 1.
   μ = die Bewegung, die das Gehirn wählt. Spiegelt man die Lage (links ↔ rechts), muss auch die Antwort gespiegelt
   sein. So lernen linke und rechte Beine dasselbe und das Tier hinkt nicht.
2. **Curriculum:** Strafen werden langsam eingeblendet, Tempo stufenweise erhöht (gehen → traben → sprinten),
   wie in einer Schule: erst das Einfache.
3. **Schrittgenerator + Korrektur (Myrranox v10):** Ein fester Taktgeber gibt den Dreifuß-Gang vor;
   das Gehirn lernt nur Korrekturen bis ±0,45 rad (≈ 26°) dazu. Deshalb gelang der Gang in 3 Mio. Schritten.
4. **Normierung:** Beobachtungen und Belohnungen werden laufend auf Mittelwert 0 und Streuung 1 gebracht
   (Beobachtungen danach auf ±10 begrenzt). Neuronale Netze lernen am besten mit Zahlen in dieser Größenordnung.

---

## 4. Bewertung aller Gehirne (Folien „Lernkurve“ und „So wurde jedes Gehirn bewertet“)

```
Lauf-Qualität = Tempo × ruhiger Rumpf × gleichmäßiger Takt × 0,5^Stürze
Tempo  = exp(−((v − 0,6) / 0,3)²)
Rumpf  = exp(−Wippen / 4 cm)          Wippen = mittlerer Höhenunterschied des Rumpfs je Sekunde
Takt   = exp(−Streuung / 40 %)        Streuung = Schwankung der Schrittdauer (Standardabweichung / Mittelwert)
```
- **Wichtig:** Das ist *nicht* die Trainings-Belohnung, sondern ein fester Test für alle 363 gespeicherten Gehirne
  (gehen mit 0,6 m/s, gleiche Startbedingungen). Nötig, weil sich die Belohnung von Version zu Version änderte –
  die Trainingspunkte zweier Versionen sind nicht vergleichbar.
- Ein Gehirn, das gar nicht tritt, bekommt Streuung 100 % → Takt 0,08.
- Jeder Sturz halbiert das Ergebnis.

**Rückgerechnet am DC v12 (61,6 %):**
- Tempo 0,99 → nur 3 cm/s neben 0,6 m/s
- Rumpf 0,63 → wippt 1,8 cm
- Takt 0,99 → Schrittdauer schwankt nur ≈ 0,4 %
- 0,99 × 0,63 × 0,99 = 0,616

**Myrranox v10 ★ (26,5 %):**
- Tempo 0,97 → 5 cm/s daneben
- Rumpf 0,77 → wippt 1 cm
- Takt 0,36 → Schrittdauer schwankt ≈ 41 % (die Schwachstelle)
- 0,97 × 0,77 × 0,36 ≈ 0,27

**Grenze des Tests:** Er prüft Tempo, Ruhe und Takt, aber nicht, ob alle Beine benutzt werden. Deshalb hat
Myrranox v1 (trippelt auf drei Beinen) 41 %.

---

## Mögliche Fragen aus dem Publikum

- **„Warum exp?“** Weil exp(−x) aus einem Fehler ≥ 0 immer eine Note zwischen 0 und 1 macht: kein Fehler → 1,
  großer Fehler → gegen 0, nie negativ. Damit kann man Noten sauber multiplizieren.
- **„Warum ist 0,6 m/s der Test?“** Gemütliches Gehen, das beide Tiere können sollen. Sprint wird nicht getestet.
- **„Woher kommen die Gewichte cᵢ?“** Ausprobiert und nachgeschärft: Am 13. Okt. kosteten 11° Neigung nur 5 % der
  Punkte – deshalb wurden Neigung, Wippen und Rutschen verdreifacht.
- **„Ist PPO das Neueste?“** Nein, aber der robuste Standard für Laufroboter: stabil, wenig Feintuning, läuft auf einem Laptop.
