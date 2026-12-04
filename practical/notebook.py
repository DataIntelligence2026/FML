# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Financial Health: Datenanalyse & Feature Engineering
#
# **Vendor Proof of Concept · Bank A, B und C als drei spätere FL-Clients**
#
# Dieses Notebook zeigt einen ersten reproduzierbaren Weg von den Rohdaten zu kompatiblen
# Feature-Matrizen. Führe die Zellen von oben nach unten aus (**Run All**).
# Benötigt werden `pandas`, `numpy`, `matplotlib`, `scipy`, `scikit-learn` und `ipykernel`;
# die Projektabhängigkeiten stehen in `../requirements.txt`.
#
# **Was wird vorhergesagt?** `income` ist eine binäre Einkommensklasse (`<=50K` / `>50K`).
# Sie beschreibt weder Zahlungsfähigkeit noch Vermögen oder eine umfassende finanzielle Gesundheit.
# Der PoC soll zunächst diese vorgegebene Zielvariable vorhersagen; die fachliche Eignung als
# „Financial Health“-Indikator muss der Kunde separat bestätigen.
#
# **Scope:** Datenqualität → lokale Splits → EDA auf Trainingsdaten → Feature Engineering →
# Prüfungen. Das eigentliche FL-Training und die Präsentation folgen später.

# %%
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from scipy import sparse
from sklearn.feature_extraction import FeatureHasher
from sklearn.impute import SimpleImputer

pd.set_option('display.max_columns', 25)
plt.rcParams.update({'figure.figsize': (10, 4), 'axes.grid': False})

# Unterstützt Notebook-Start aus practical/, FML/ oder dem Workspace-Root.
DATA_DIR = next((p for p in [Path('dataset'), Path('practical/dataset'),
                           Path('FML/practical/dataset')]
                 if all((p / f'Bank{bank}.csv').exists() for bank in 'ABC')), None)
if DATA_DIR is None:
    raise FileNotFoundError('BankA.csv, BankB.csv und BankC.csv nicht gefunden.')

TARGET = 'income'
NUMERIC = ['age', 'educational-num', 'capital-gain', 'capital-loss', 'hours-per-week']
CATEGORICAL_ALL = ['workclass', 'education', 'marital-status', 'occupation',
                   'relationship', 'race', 'gender', 'native-country']
PROFILE_COLUMNS = NUMERIC + CATEGORICAL_ALL
BANKS = {f'Bank {b}': f'Bank{b}.csv' for b in 'ABC'}

# %% [markdown]
# ## 1. Laden, bereinigen und Schema prüfen
#
# Jede Bank bleibt ein eigener DataFrame. Leerzeichen sowie `?`, `*` und leere Zeichenketten
# behandeln wir als fehlend; die Interpretation von `*` als unbekannt ist eine zu bestätigende
# Datenannahme. Labels werden vereinheitlicht und danach strikt geprüft.
#
# Alle Daten liegen hier für eine **lokale Simulation** vor. In einem echten FL-System läuft
# dieser Code je Bank vor Ort. Rohdaten, Profil-Hashes und transformierte Kundendaten werden
# nicht an einen FL-Server gesendet. Diese Simulation implementiert noch keine Sicherheitsmaßnahmen.

# %%
banks = {}
quality_rows = []
for bank, filename in BANKS.items():
    df = pd.read_csv(DATA_DIR / filename, skipinitialspace=True)
    expected = set(PROFILE_COLUMNS + ['institute', TARGET])
    if set(df.columns) != expected:
        raise ValueError(f'{bank}: Unerwartetes Schema: {list(df.columns)}')
    for col in df.select_dtypes(include='object'):
        df[col] = df[col].str.strip().replace({'?': np.nan, '*': np.nan, '': np.nan})
    df[TARGET] = df[TARGET].str.rstrip('.')
    if df[TARGET].isna().any() or not df[TARGET].isin(['<=50K', '>50K']).all():
        raise ValueError(f'{bank}: Fehlende oder unbekannte income-Labels')
    if not df['institute'].eq(bank).all():
        raise ValueError(f'{bank}: Unerwarteter institute-Wert')
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors='raise')
    present = df[NUMERIC]
    assert not np.isinf(present.to_numpy()).any(), f'{bank}: Unendliche Zahlenwerte'
    assert (present.drop(columns=['age', 'educational-num', 'hours-per-week'])
            .fillna(0) >= 0).all().all(), f'{bank}: Negative Kapitalwerte'
    banks[bank] = df
    quality_rows.append({
        'bank': bank, 'rows': len(df), 'columns': df.shape[1],
        'rows_with_missing_pct': 100 * df.isna().any(axis=1).mean(),
        'identical_rows_beyond_first': df.duplicated().sum(),
        'identical_profiles_beyond_first': df.duplicated(PROFILE_COLUMNS).sum(),
    })

quality = pd.DataFrame(quality_rows).set_index('bank')
display(quality.round(2))
display(banks['Bank A'].head(3))

# %% [markdown]
# ### Fehlende Werte und Mehrfachvorkommen
#
# Ein identisches Profil ist **kein Beweis für dieselbe Person**: Kunden-IDs und Herkunftsangaben
# fehlen. Deshalb löschen wir Duplikate zunächst nicht. Sie können aber Kennzahlen und Training
# stark gewichten. Vor dem Modellvergleich sollte geklärt werden, ob die Daten vervielfältigt oder
# synthetisch erzeugt wurden und ob eine Analyse mit deduplizierten Daten erforderlich ist.
#
# Die folgende Überschneidungsanalyse dient nur dem lokalen Daten-Audit. Solche Profil-Fingerprints
# sind keine Anonymisierung und sollten in einem echten Bankensystem nicht ausgetauscht werden.

# %%
missing_pct = pd.DataFrame({bank: df[PROFILE_COLUMNS].isna().mean() * 100
                            for bank, df in banks.items()}).T
display(missing_pct.loc[:, missing_pct.gt(0).any()].round(2))

# Gleiche Feldreihenfolge und pandas-Version bei allen Clients vorausgesetzt.
# index=False: Zeilennummern beeinflussen die Profilidentität nicht.
profile_hashes = {
    bank: pd.util.hash_pandas_object(df[PROFILE_COLUMNS], index=False)
    for bank, df in banks.items()
}
profile_sets = {bank: set(hashes) for bank, hashes in profile_hashes.items()}
display(pd.DataFrame([
    {'bank_1': a, 'bank_2': b, 'shared_distinct_profiles': len(profile_sets[a] & profile_sets[b])}
    for a, b in combinations(banks, 2)
]))

conflicting = {}
for bank, df in banks.items():
    audit = pd.DataFrame({'profile': profile_hashes[bank], 'income': df[TARGET]})
    conflicting[bank] = int(audit.groupby('profile')['income'].nunique().gt(1).sum())
display(pd.Series(conflicting, name='profiles_with_both_labels').to_frame())

# %% [markdown]
# ## 2. Trainings-, Validierungs- und Testdaten vor der EDA festlegen
#
# **70 / 15 / 15 auf Profilebene:** Ein deterministischer Hash weist jedes Profil einem Split zu.
# Gleiche Profile landen dadurch auch bankübergreifend im gleichen Split, selbst bei verschiedenen
# Labels. Dafür werden keine Rohdaten zwischen Banken ausgetauscht. Die tatsächlichen Zeilenanteile
# können wegen Mehrfachvorkommen von 70/15/15 abweichen; der Split ist nicht exakt stratifiziert.
#
# Die folgenden inhaltlichen Analysen verwenden ausschließlich **Trainingsdaten**.
# Validierung ist später für Modellauswahl gedacht; der Test bleibt bis zur finalen Bewertung gesperrt.
# Diese Gruppierung verhindert nur die hier erkennbaren Profilüberschneidungen. Ohne Kunden-ID
# kann dieselbe Person mit veränderten Merkmalen weiterhin in mehreren Splits vorkommen.
#
# Für spätere reproduzierbare Experimente pandas-Version und Split-Zuordnung festhalten.
# Die Hashes dienen ausschließlich der lokalen Gruppierung, nicht als Modellfeatures.

# %%
splits = {}
split_rows = []
for bank, df in banks.items():
    bucket = profile_hashes[bank] % 100
    masks = {'train': bucket < 70, 'validation': (bucket >= 70) & (bucket < 85),
             'test': bucket >= 85}
    splits[bank] = {name: df.loc[mask].copy() for name, mask in masks.items()}
    assert sum(len(part) for part in splits[bank].values()) == len(df)
    for name, part in splits[bank].items():
        assert not part.empty and part[TARGET].nunique() == 2
        split_rows.append({'bank': bank, 'split': name, 'rows': len(part),
                           'row_pct': 100 * len(part) / len(df)})

# Prüft auch Überschneidungen zwischen unterschiedlichen Banken und Splits.
split_profile_sets = {
    name: set().union(*(set(profile_hashes[bank].loc[part[name].index])
                       for bank, part in splits.items()))
    for name in ['train', 'validation', 'test']
}
for a, b in combinations(split_profile_sets, 2):
    assert split_profile_sets[a].isdisjoint(split_profile_sets[b]), f'Leakage: {a}/{b}'

display(pd.DataFrame(split_rows).set_index(['bank', 'split']).round(2))
train = {bank: parts['train'] for bank, parts in splits.items()}

# %% [markdown]
# ## 3. Zielvariable und Unterschiede zwischen Banken
#
# **Leitfragen:** Wie groß sind die Clients? Wie häufig ist `>50K`? Reicht Accuracy als Metrik?
# Ein Modell, das immer `<=50K` vorhersagt, kann bei ungleichen Klassen bereits hohe Accuracy
# erreichen. Später deshalb zusätzlich Balanced Accuracy, Precision/Recall und PR-AUC sowie
# Ergebnisse je Bank berichten. Die positive Klasse ist `>50K`.

# %%
target_summary = pd.DataFrame({
    bank: {'training_rows': len(df), 'income_above_50k_pct': 100 * df[TARGET].eq('>50K').mean(),
           'majority_baseline_accuracy': df[TARGET].value_counts(normalize=True).max()}
    for bank, df in train.items()
}).T
display(target_summary.round(3))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
target_summary['training_rows'].plot.bar(ax=axes[0], color=['#2874A6', '#17A589', '#AF7AC5'])
axes[0].set(title='Unterschiedliche Client-Größen', ylabel='Trainingszeilen', xlabel='')
label_shares = pd.DataFrame({bank: df[TARGET].value_counts(normalize=True)
                             for bank, df in train.items()}).T.reindex(columns=['<=50K', '>50K'])
label_shares.plot.bar(stacked=True, ax=axes[1], color=['#BFC9CA', '#2874A6'])
axes[1].set(title='Klassenverteilung je Bank (Training)', ylabel='Anteil', xlabel='', ylim=(0, 1))
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Numerische Features: Verteilungen und Ausreißer
#
# Nicht nur Mittelwerte vergleichen: Kapitalgewinne und -verluste können viele Nullen und wenige
# große Werte enthalten. Große Werte werden nicht automatisch gelöscht. `log1p` erhält die Null
# und komprimiert den Wertebereich. Für Histogramme geben wir alle Zeilen mit gleicher Gewichtung ein.

# %%
numeric_summary = pd.concat({bank: df[NUMERIC].describe().T
                              for bank, df in train.items()}, names=['bank', 'feature'])
display(numeric_summary.round(2))

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for bank, df in train.items():
    axes[0].hist(df['age'].dropna(), bins=np.arange(15, 96, 5), density=True,
                 histtype='step', linewidth=1.5, label=bank)
    axes[1].hist(df['hours-per-week'].dropna(), bins=np.arange(0, 106, 5), density=True,
                 histtype='step', linewidth=1.5, label=bank)
    axes[2].hist(np.log1p(df['capital-gain'].dropna()), bins=np.linspace(0, 12, 25),
                 density=True, histtype='step', linewidth=1.5, label=bank)
for ax, title in zip(axes, ['Alter', 'Arbeitsstunden / Woche', 'log(1 + Kapitalgewinn)']):
    ax.set(title=title, ylabel='Dichte')
    ax.legend()
plt.tight_layout()
plt.show()

display(pd.DataFrame({bank: df[['capital-gain', 'capital-loss']].eq(0).mean() * 100
                      for bank, df in train.items()}).T.rename_axis('bank').round(2))

# %% [markdown]
# ### Kategorische Features und Bildungsinformation
#
# Vergleiche relative Anteile statt Rohzahlen, da Bank B mehr Daten enthält.
# Unterschiedliche Label- und Featureverteilungen sind Anzeichen für **Non-IID-Daten**:
# Ein globales Modell muss sich später bei jeder Bank bewähren.
#
# `education` und `educational-num` beschreiben vermutlich dieselbe Bildungsinformation.
# Die Zuordnung unten prüfen wir auf dem Training; für den ersten Feature-Satz behalten wir
# die geordnete numerische Darstellung und lassen den redundanten Text weg.

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for col, ax in zip(['education', 'workclass'], axes):
    shares = pd.DataFrame({bank: df[col].fillna('Unknown').value_counts(normalize=True)
                            for bank, df in train.items()}).fillna(0)
    shares.plot.bar(ax=ax)
    ax.set(title=f'{col}: relative Häufigkeiten (Training)', ylabel='Anteil', xlabel='')
plt.tight_layout()
plt.show()

education_mapping = pd.concat([
    df[['education', 'educational-num']].drop_duplicates() for df in train.values()
]).drop_duplicates().sort_values('educational-num')
display(education_mapping.reset_index(drop=True))
display(education_mapping.groupby('education')['educational-num'].nunique()
        .rename('distinct_numeric_values').to_frame())

# %% [markdown]
# ## 4. Feature-Entscheidungen für den ersten PoC
#
# | Feld | Behandlung | Begründung |
# |---|---|---|
# | `income` | `<=50K → 0`, `>50K → 1` | Zielvariable, niemals Eingabefeature |
# | `institute` | Nur Client-Zuordnung | Kein Kundensignal für ein bankübergreifendes Modell |
# | `education` | Weglassen | Zunächst `educational-num` als geordnete Darstellung nutzen |
# | `age`, `educational-num`, `hours-per-week` | Lokaler Trainingsmedian, feste Skalierung | Kein Fit auf Validierung oder Test |
# | `capital-gain`, `capital-loss` | Lokaler Trainingsmedian, `log1p`, feste Skalierung | Schiefe Verteilungen und Nullen berücksichtigen |
# | Alle numerischen Felder | Je ein Missing-Indikator | Fehlende Information bleibt sichtbar |
# | Kapitalwerte | Zusätzlich `has_capital_gain`, `has_capital_loss` | Auftreten getrennt von Höhe darstellen |
# | `workclass`, `marital-status`, `occupation`, `relationship` | Fehlend → `Unknown`, Feature Hashing | Identische Dimensionen ohne gemeinsames Kunden-Vokabular |
# | `race`, `gender`, `native-country` | Im ersten Modell ausschließen, lokal für Audit behalten | Bewusste Startentscheidung; verbleibende Features können weiterhin Gruppenunterschiede abbilden |
#
# **Warum Hashing?** Separat gefittete One-Hot-Encoder können bei den Banken unterschiedliche
# Spalten erzeugen. Ein gemeinsam festgelegter `FeatureHasher` erzeugt überall dieselbe Abbildung
# ohne Fit oder Austausch von Kategorienlisten. Hier nutzen wir **256 Hash-Spalten** und Tokens
# wie `occupation=Sales`; der Spaltenname ist Bestandteil des Tokens.
#
# **Trade-off:** Verschiedene Kategorien können auf dieselbe Spalte fallen. Das schränkt die
# Interpretierbarkeit ein. Ein gemeinsam versioniertes One-Hot-Vokabular wäre eine spätere Alternative.
# Hashing bietet keinen Datenschutz; die Features bleiben lokal.
#
# Die numerischen Skalierungsfaktoren unten sind feste PoC-Konstanten und keine aus allen Banken
# geschätzten Statistiken. Werte werden nicht abgeschnitten; die Skalierung erzwingt kein [0,1]-Intervall.
# Ein lokaler Median kann je Bank unterschiedlich sein, die Bedeutung und Reihenfolge der Spalten
# bleibt jedoch gleich. Imputationsstrategie später anhand der Validierungsdaten vergleichen.

# %%
CATEGORICAL = ['workclass', 'marital-status', 'occupation', 'relationship']
HASH_DIM = 256
hasher = FeatureHasher(n_features=HASH_DIM, input_type='string', alternate_sign=False)
numeric_feature_names = [
    'age_scaled', 'education_scaled', 'log_capital_gain_scaled',
    'log_capital_loss_scaled', 'hours_scaled',
] + [f'{col}_missing' for col in NUMERIC] + ['has_capital_gain', 'has_capital_loss']
feature_names = numeric_feature_names + [f'category_hash_{i:03d}' for i in range(HASH_DIM)]

def transform_features(df, imputer):
    # Der Imputer wird ausschließlich auf dem Training der jeweiligen Bank gefittet.
    values = imputer.transform(df[NUMERIC]).astype(np.float32)
    missing = df[NUMERIC].isna().to_numpy(dtype=np.float32)
    positive_capital = (values[:, [2, 3]] > 0).astype(np.float32)
    values[:, [2, 3]] = np.log1p(values[:, [2, 3]])
    values /= np.array([100, 16, 12, 12, 100], dtype=np.float32)
    numeric = sparse.csr_matrix(np.column_stack([values, missing, positive_capital]))
    categories = df[CATEGORICAL].fillna('Unknown')
    tokens = ([f'{col}={value}' for col, value in zip(CATEGORICAL, row)]
              for row in categories.itertuples(index=False, name=None))
    categorical = hasher.transform(tokens).astype(np.float32)
    return sparse.hstack([numeric, categorical], format='csr', dtype=np.float32)

# Client-lokale Objekte; später bei der jeweiligen Bank speichern, nicht zentral hochladen.
client_data = {}
imputers = {}
for bank, parts in splits.items():
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    imputer.fit(parts['train'][NUMERIC])
    imputers[bank] = imputer
    client_data[bank] = {
        name: {'X': transform_features(df, imputer),
               'y': df[TARGET].eq('>50K').to_numpy(dtype=np.int64)}
        for name, df in parts.items()
    }

feature_summary = pd.DataFrame([
    {'bank': bank, 'split': name, 'rows': data['X'].shape[0],
     'features': data['X'].shape[1],
     'matrix_MB': (data['X'].data.nbytes + data['X'].indices.nbytes
                   + data['X'].indptr.nbytes) / 1024**2}
    for bank, parts in client_data.items() for name, data in parts.items()
])
display(feature_summary.set_index(['bank', 'split']).round(2))
print('Zugriff für späteres FL-Training: client_data["Bank A"]["train"]["X"] / ["y"]')

# %% [markdown]
# ## 5. Vor dem Training: Pipeline prüfen
#
# Wir prüfen gleiche Dimensionen, endliche Werte, gültige Labels und identische Transformation
# desselben vollständigen Kundenprofils bei allen Banken. Ein künstlicher neuer Kategorienwert
# zeigt, dass später unbekannte Kategorien ohne Schemaänderung verarbeitet werden.

# %%
assert len(feature_names) == len(set(feature_names))
assert not set([TARGET, 'institute', 'education', 'race', 'gender', 'native-country']) & set(CATEGORICAL)
for bank, parts in client_data.items():
    for name, data in parts.items():
        X, y = data['X'], data['y']
        assert X.shape == (len(y), len(feature_names))
        assert np.isfinite(X.data).all()
        assert set(np.unique(y)) == {0, 1}
        expected_medians = splits[bank]['train'][NUMERIC].median().fillna(0).to_numpy()
        np.testing.assert_allclose(imputers[bank].statistics_, expected_medians)

probe = train['Bank A'].dropna(subset=NUMERIC).iloc[[0]].copy()
reference = transform_features(probe, imputers['Bank A'])
for imputer in imputers.values():
    assert (reference != transform_features(probe, imputer)).nnz == 0

probe.loc[:, 'occupation'] = '__unseen_occupation__'
probe.loc[:, 'workclass'] = np.nan
probe['capital-gain'] = np.nan
for imputer in imputers.values():
    transformed = transform_features(probe, imputer)
    assert transformed.shape == (1, len(feature_names))
    assert np.isfinite(transformed.data).all()
    assert transformed[0, numeric_feature_names.index('capital-gain_missing')] == 1

# Informative Kollisionsdiagnose ausschließlich anhand der Trainingskategorien.
# Nur im lokalen Audit; im echten FL keine Kategorie-Inventare zusammentragen.
known_tokens = sorted({f'{col}={value}' for df in train.values() for col in CATEGORICAL
                       for value in df[col].fillna('Unknown').unique()})
hashed_tokens = hasher.transform([[token] for token in known_tokens])
occupied = np.unique(hashed_tokens.indices).size
print(f'{len(known_tokens)} unterschiedliche Trainingstokens belegen {occupied} Hash-Spalten; '
      f'{len(known_tokens) - occupied} zusätzliche Tokens teilen eine bereits belegte Spalte.')
print('Alle Pipeline-Prüfungen erfolgreich. Kein Modell trainiert, keine Testmetriken berechnet.')

# %% [markdown]
# ## 6. Erkenntnisse formulieren und nächste Schritte
#
# Nutze die ausgegebenen Tabellen und Grafiken, um die folgenden Aussagen zu belegen:
#
# 1. **Datenqualität:** Welche Felder fehlen? Wie viele Profile wiederholen sich? Herkunft und
#    Mehrfachvorkommen vor dem finalen Benchmark mit dem Kunden klären.
# 2. **Heterogenität:** Client-Größen, Einkommensanteile und Bildungsverteilungen unterscheiden sich.
#    Später Ergebnisse pro Bank und sowohl zeilen- als auch bankgewichtete Kennzahlen zeigen.
# 3. **Feature Engineering:** 268 gemeinsame Features; numerische Imputation nur auf lokalem Training,
#    feste Transformationen und Hashing ohne gemeinsames Daten-Fitting. Die Auswahl ist ein erster
#    Ansatz, dessen Nutzen und Kollisions-Trade-off noch empirisch zu prüfen sind.
# 4. **Evaluation:** Mehrheitsbaseline → lokale Modelle → FL-Modell. Einen zentralen Vergleich
#    ausschließlich als gesondert erlaubte Simulation kennzeichnen. Identische Splits verwenden.
# 5. **Geschäftlicher Nutzen:** Ziel und Fehlentscheidungskosten klären, z. B. ob `>50K` überhaupt
#    ein geeigneter Indikator ist. Keine Aussage über Kreditwürdigkeit aus diesem Label ableiten.
# 6. **FL-Implementierung:** Ein gemeinsames Modell mit derselben Feature-Reihenfolge je Client
#    trainieren; Sparse-Matrizen erst batchweise in Tensoren umwandeln. Versionierung des
#    Preprocessings festlegen und Kommunikation, Laufzeit und Qualität pro Bank messen.
# 7. **Verantwortung:** Gruppenmetriken anhand der lokal zurückbehaltenen Auditfelder prüfen.
#    Das Weglassen von `race`/`gender` garantiert keine Fairness. FL allein garantiert auch keinen
#    Datenschutz; Schutz von Updates und Betriebskonzept gehören in den späteren Vorschlag.
#
# **Noch offen:** Datenherkunft und -zeitpunkt, Bedeutung von `*`, Personen-IDs, unabhängige
# Testdaten, Modellleistung, Gruppenmetriken und tatsächliches FL-Training. Dieses Notebook
# liefert die Datenbasis, noch keinen Nachweis eines wirtschaftlichen Nutzens oder sicheren Betriebs.
