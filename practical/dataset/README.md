# Attribute der Bankdatensätze

`BankA.csv`, `BankB.csv` und `BankC.csv` enthalten Personenprofile mit dem Zielmerkmal `income`. Jede Datei repräsentiert einen Client für das geplante Federated Learning. Alle drei Dateien haben dieselben 15 Spalten: 13 beschreibende Merkmale, eine Bankzuordnung und ein Label.

| Datei | Zeilen | `institute` |
|---|---:|---|
| `BankA.csv` | 226.456 | `Bank A` |
| `BankB.csv` | 402.923 | `Bank B` |
| `BankC.csv` | 170.620 | `Bank C` |
| Gesamt | 799.999 | Drei Clients |

Die Spalten entsprechen weitgehend dem Adult-Datensatz. Die lokale [Adult-Beschreibung](../../theoretical/project/dataset/old.adult.names) nennt die US-Census-Daten von 1994 als Ursprung des **Originaldatensatzes**. Wie daraus die drei deutlich größeren Bankdateien entstanden sind, ist damit nicht dokumentiert. Die Dateien enthalten keine Kunden-ID; eine Zeile ist deshalb nicht automatisch ein eindeutig identifizierbarer Kunde.

## Attributübersicht

Wertebereiche sind die tatsächlich beobachteten Minima und Maxima über alle drei Bankdateien, keine allgemeinen Validierungsgrenzen. Kategorische Werte sind Bezeichnungen und besitzen keine numerische Reihenfolge.

| Attribut | Typ und Rolle | Bedeutung | Beobachtete Werte oder Beispiele |
|---|---|---|---|
| `institute` | Kategorisch, Client-Zuordnung | Bank, der die Zeile zugeordnet ist. | `Bank A`, `Bank B`, `Bank C` |
| `age` | Ganzzahlig, numerisches Feature | Alter in Jahren. | 17–90 |
| `workclass` | Kategorisch, Feature | Beschäftigungsform beziehungsweise Arbeitgebersektor; nicht der ausgeübte Beruf. | `Private`, `Self-emp-inc`, `State-gov`; unbekannt: `?` |
| `education` | Kategorisch, Feature | Bezeichnung des Bildungsabschlusses beziehungsweise Bildungsstands. | `HS-grad`, `Bachelors`, `Masters`; 16 Kategorien |
| `educational-num` | Ganzzahlig, ordinales Feature | Numerischer Bildungsstufen-Code. Höhere Werte stehen in der vorgesehenen Adult-Codierung für höhere Bildungsstufen. Kein verlässlich gemessener Zeitraum in Jahren. | 1–16; Zuordnung zu `education` ist nicht durchgehend konsistent |
| `marital-status` | Kategorisch, Feature | Familienstand. | `Never-married`, `Divorced`, `Married-civ-spouse` |
| `occupation` | Kategorisch, Feature | Berufsgruppe. | `Sales`, `Tech-support`, `Exec-managerial`; unbekannt: `?` |
| `relationship` | Kategorisch, Feature | Familiäre beziehungsweise Haushaltsrolle der Person. | `Husband`, `Wife`, `Own-child`, `Not-in-family` |
| `race` | Kategorisch, Auditfeld im aktuellen PoC | Historische Bevölkerungsgruppenkategorie des Datensatzes. Die englischen Originalbezeichnungen werden unverändert gespeichert. | `White`, `Black`, `Asian-Pac-Islander`, `Amer-Indian-Eskimo`, `Other` |
| `gender` | Kategorisch, Auditfeld im aktuellen PoC | In den Bankdateien gespeicherte Geschlechtskategorie; das entsprechende Originalfeld heißt `sex`. | `Female`, `Male` |
| `capital-gain` | Ganzzahlig, numerisches Feature | Erfasster Kapitalgewinn; kein Kontostand oder Gesamtvermögen. | 0–99.999 |
| `capital-loss` | Ganzzahlig, numerisches Feature | Erfasster Kapitalverlust als nicht negativer Betrag. | 0–3.683 |
| `hours-per-week` | Ganzzahlig, numerisches Feature | Arbeitsstunden pro Woche. | 1–99 |
| `native-country` | Kategorisch, Auditfeld im aktuellen PoC | Herkunftsland beziehungsweise Herkunftsgebiet laut Datensatz. Daraus keine aktuelle Staatsangehörigkeit oder Wohnadresse ableiten. | `United-States`, `Germany`, `Mexico`; 40 benannte Kategorien sowie `?` und `*` |
| `income` | Kategorisch, Zielvariable | Einkommensklasse. Im Adult-Original: Jahreseinkommen über beziehungsweise bis einschließlich 50.000 US-Dollar. | `<=50K`, `>50K` |

Die genaue Einheit und Bezugsperiode von `capital-gain` und `capital-loss` sind in den lokalen Beschreibungen nicht ausdrücklich definiert. Vor einer fachlichen Verwendung als Geldbeträge muss dies für die Bankdateien bestätigt werden.

## Bedeutung der Kategorien

### Beschäftigungsform

| `workclass` | Bedeutung |
|---|---|
| `Private` | Beschäftigung im privaten Sektor |
| `Self-emp-not-inc` | Selbstständig ohne eingetragene Kapitalgesellschaft |
| `Self-emp-inc` | Selbstständig mit eingetragener Kapitalgesellschaft |
| `Federal-gov` | Beschäftigung bei der US-Bundesverwaltung |
| `State-gov` | Beschäftigung bei einer US-Bundesstaatsverwaltung |
| `Local-gov` | Beschäftigung bei einer lokalen Verwaltung |
| `Without-pay` | Tätigkeit ohne Bezahlung |
| `Never-worked` | Als bisher nie erwerbstätig erfasst |

### Bildungsstand

Die folgenden Bezeichnungen erläutern die Kategorien. Die Reihenfolge der Tabelle ist keine aus den Bankdaten abgeleitete Codierung von `educational-num`.

| `education` | Bedeutung |
|---|---|
| `Preschool` | Vorschulniveau |
| `1st-4th`, `5th-6th`, `7th-8th` | Entsprechende US-Schulklassen |
| `9th`, `10th`, `11th`, `12th` | Entsprechende US-Schulklasse; eigene Kategorie neben `HS-grad` |
| `HS-grad` | High-School-Abschluss |
| `Some-college` | College-Besuch ohne hier ausgewiesenen Abschluss |
| `Assoc-voc` | Berufsbezogener Associate-Abschluss |
| `Assoc-acdm` | Akademisch ausgerichteter Associate-Abschluss |
| `Bachelors` | Bachelorabschluss |
| `Masters` | Masterabschluss |
| `Prof-school` | Berufsqualifizierender Professional-School-Abschluss |
| `Doctorate` | Doktorgrad |

**Datenauffälligkeit:** `education` und `educational-num` sind nicht vollständig redundant. Beispielsweise kommt `Bachelors` sowohl mit Code 10 als auch mit Code 13 vor. Die Spalten dürfen deshalb nicht ohne Prüfung gegenseitig rekonstruiert oder automatisch „korrigiert“ werden. Das aktuelle Notebook verwendet nur `educational-num` als vorläufige Feature-Auswahl; welche Darstellung verlässlicher ist, bleibt zu klären.

### Familienstand und Haushaltsrolle

| `marital-status` | Bedeutung |
|---|---|
| `Never-married` | Nie verheiratet |
| `Married-civ-spouse` | Verheiratet, ziviler Ehepartner; Kategorie des Adult-Schemas |
| `Married-AF-spouse` | Verheiratet mit einem Angehörigen der Streitkräfte (`AF`: Armed Forces) |
| `Married-spouse-absent` | Verheiratet, Ehepartner abwesend |
| `Separated` | Getrennt lebend |
| `Divorced` | Geschieden |
| `Widowed` | Verwitwet |

`relationship` ergänzt den Familienstand um die Haushaltsrolle: `Husband` = Ehemann, `Wife` = Ehefrau, `Own-child` = eigenes Kind innerhalb der Haushaltsklassifikation, `Other-relative` = andere verwandte Person, `Not-in-family` = außerhalb einer Familienzuordnung und `Unmarried` = unverheiratete Haushaltsrolle. `Unmarried` ist nicht automatisch mit `Never-married` gleichzusetzen: Es handelt sich um verschiedene Felder.

### Berufsgruppen

| `occupation` | Bedeutung |
|---|---|
| `Adm-clerical` | Verwaltung und Büro |
| `Armed-Forces` | Streitkräfte |
| `Craft-repair` | Handwerk und Reparatur |
| `Exec-managerial` | Geschäftsführung und Management |
| `Farming-fishing` | Landwirtschaft und Fischerei |
| `Handlers-cleaners` | Hilfstätigkeiten im Warenumschlag und in der Reinigung |
| `Machine-op-inspct` | Maschinenbedienung und Inspektion |
| `Other-service` | Sonstige Dienstleistungen |
| `Priv-house-serv` | Dienstleistungen in Privathaushalten |
| `Prof-specialty` | Spezialisierte Fachberufe |
| `Protective-serv` | Schutz- und Sicherheitsdienste |
| `Sales` | Verkauf und Vertrieb |
| `Tech-support` | Technische Unterstützung |
| `Transport-moving` | Transport und Beförderung |

Die Länderwerte in `native-country` bleiben in ihrer Originalschreibweise erhalten, etwa `Columbia`, `Trinadad&Tobago`, `Hong` und `South`. Mehrdeutige oder historische Bezeichnungen sollten ohne zusätzliche Metadaten nicht auf heutige Länderkennungen abgebildet werden.

## Fehlende und unbekannte Werte

Die Rohdateien verwenden `?` für unbekannte Werte. Zusätzlich steht in `native-country` vereinzelt `*`. Dessen genaue Bedeutung ist nicht dokumentiert; das Notebook behandelt es vorläufig ebenfalls als unbekannt.

| Bank | `workclass`: `?` | `occupation`: `?` | `native-country`: `?` | `native-country`: `*` |
|---|---:|---:|---:|---:|
| A | 10.078 | 10.116 | 4.905 | 7 |
| B | 24.039 | 24.203 | 6.403 | 10 |
| C | 13.196 | 13.359 | 3.095 | 1 |

Im [Notebook](../notebook.ipynb) werden nach dem Entfernen äußerer Leerzeichen `?`, `*` und leere Zeichenketten in fehlende Werte umgewandelt. Numerische Nullen sind gültige Werte und keine Missing-Marker. Insbesondere bedeutet ein Kapitalwert von 0 einen erfassten Nullbetrag.

## Verwendung im aktuellen Notebook

- **Ziel:** `income`, codiert als `<=50K → 0` und `>50K → 1`.
- **Client-Zuordnung:** `institute`; wird nicht als Modellfeature verwendet.
- **Numerische Features:** `age`, `educational-num`, `capital-gain`, `capital-loss`, `hours-per-week`. Fehlende Werte werden mit dem jeweiligen lokalen Trainingsmedian ersetzt; Kapitalwerte zusätzlich mit `log1p` transformiert.
- **Kategorische Features:** `workclass`, `marital-status`, `occupation`, `relationship`. Fehlende Werte werden als `Unknown` behandelt und anschließend mit einer gemeinsamen Hashing-Konfiguration codiert.
- **Vorläufig weggelassen:** `education`; die festgestellten Inkonsistenzen müssen vor der endgültigen Feature-Auswahl bewertet werden.
- **Lokal für Gruppenanalysen behalten:** `race`, `gender`, `native-country`. Sie sind keine Eingaben des aktuellen Modells. Ihr Ausschluss allein garantiert keine Fairness.

`income` beschreibt eine Einkommensklasse. Schulden, Ausgaben, Vermögen und Zahlungsausfälle fehlen; eine umfassende Aussage über „Financial Health“ oder Kreditwürdigkeit lässt sich daraus nicht ableiten.

## Bezug zum Adult Original

Die Feldnamen unterscheiden sich an mehreren Stellen: Das Original nennt `education-num`, `sex` und `class`; die Bankdateien verwenden `educational-num`, `gender` und `income`. Das ursprüngliche Gewichtungsfeld `fnlwgt` fehlt, während `institute` hinzugefügt wurde. Aus dem Original beschriebene Zeilenzahlen und Klassenanteile gelten daher nicht automatisch für die Bankdateien.

Grundlage für die ursprünglichen Feldbezeichnungen sind [old.adult.names](../../theoretical/project/dataset/old.adult.names) und [adult.names](../../theoretical/project/dataset/adult.names). Zeilenzahlen, Kategorien, Wertebereiche, Missing-Marker und Bildungsabweichungen wurden direkt in den drei Bankdateien geprüft.
