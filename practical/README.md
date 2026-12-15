# Income prediction at three banks

The pilot predicts whether a synthetic customer's annual income exceeds USD 50,000.
It does not estimate creditworthiness.

| Notebook | Final models |
| --- | --- |
| [08 • Neural networks](notebooks/08_jonas_experiment.ipynb) | One central network, three smaller local networks and one Flower FedAvg network |
| [09 • XGBoost](notebooks/09_xgboost.ipynb) | One central booster, three local boosters, one Flower bagging model and one Flower cyclic model |
| [10 • Linear SVM](notebooks/10_svm.ipynb) | One central support vector machine, three local SVMs and one Flower FedAvg SVM |

## Results from 2026-12-15

The [network and tree scores](pilot/test_scores_2026-12-15.csv) and [SVM scores](pilot/svm_scores_2026-12-15.csv) cover the same 119,655 cases.
The table shows F1 as a percentage. Each bank uses its own test rows for every comparison.
The mean gives each bank the same weight.

| Model | Bank A | Bank B | Bank C | Mean |
| --- | ---: | ---: | ---: | ---: |
| Local neural network | 77.01 | 63.64 | 63.32 | 67.99 |
| Central neural network | 77.06 | 64.07 | 64.00 | 68.38 |
| FedAvg neural network | 77.03 | 63.93 | 64.11 | 68.36 |
| Local SVM | 77.74 | 65.47 | 65.56 | 69.59 |
| Central SVM | 77.59 | 65.44 | 65.83 | 69.62 |
| FedAvg SVM | 77.59 | 65.46 | 65.78 | 69.61 |
| Local XGBoost | 78.53 | 66.55 | 66.36 | 70.48 |
| Central XGBoost | 78.68 | 66.66 | 67.15 | 70.83 |
| Flower XGBoost bagging | 78.36 | 66.13 | 66.74 | 70.41 |
| Flower XGBoost cyclic | 78.38 | 66.25 | 66.65 | 70.43 |

**Keep local XGBoost as the reference for a bank decision.** It scored higher than both FedAvg models at every bank.
Bank C was the only bank with a higher F1 for both shared tree models than for local XGBoost.
Both of its 95% intervals included zero. Bagging at C avoided 363 false alarms and missed 156 more cases.
If the banks require one shared model, cyclic XGBoost had the highest mean F1 among the shared models.
Its lead over bagging was only 0.02 percentage points. The central models require pooled training rows.

The shared SVM scored higher than the shared neural network at all three banks.
Each SVM update contained 6,640 bytes of parameters. Each network update contained 77,316 bytes.
With 12 SVM rounds and 8 network rounds, parameter volume fell by 87% per bank, excluding message overhead.
Only Bank C gained F1 relative to its local SVM. All three SVM intervals included zero.

## Run the selected models

1. Use the root [Python 3.12 environment](../pyproject.toml) with the [locked versions](../uv.lock).
   The separate requirements file in this folder covers the original bank notebook only.
2. Run [notebook 02](notebooks/02_data_processing.ipynb) once if the processed files are missing.
   It creates the manifest, sparse matrices, labels and test metadata in `practical/artifacts/processed/`.
3. Open notebook 08, 09 or 10, select **Python (FML venv)** and click **Run All**.
   Each notebook trains its own models from scratch. Use a fresh kernel for each notebook.

The equivalent PowerShell commands from the repository root are below.

```powershell
.venv/Scripts/python.exe -u practical/notebooks/08_jonas_experiment.py
.venv/Scripts/python.exe -u practical/notebooks/09_xgboost.py
.venv/Scripts/python.exe -u practical/notebooks/10_svm.py
```

Flower 1.46 uses the project's Python simulation launcher with Ray. The launcher can show a deprecation warning
and a warning about Windows. Each run starts a local simulation on the CPU. The output folder appears after training.
The [XGBoost training function](pilot/boosting.py) uses three CPU threads for every fit.
This keeps row sampling consistent across the validation search, the notebooks and the Flower clients.
After each fit, the function restores the previous OpenMP thread limit.

## How we selected the models

- Use the profile splits from notebook 02. Only the central reference pools the synthetic training rows.
- Train each local model on its bank's training rows. Select its settings on that bank's validation rows.
- For a shared model, calculate validation F1 separately for each bank and take the arithmetic mean.
  This gives each bank the same influence on model selection.
- Check probability thresholds from 0.10 to 0.80 in steps of 0.01 for the network and tree models.
  For SVMs, check signed margins from −1.20 to +1.20 in steps of 0.02. Select the configuration, budget and single threshold
  with the highest mean validation F1 over seeds 42, 137 and 2026. A shorter budget wins a tie.
- Use seed 42 for every final fit. Before the test, reload each saved model and check both its predictions
  and its validation F1 against the recorded fit. The search never reads test data.
- The [selection records](pilot/selection/) contain the search scores and the chosen settings.
  Candidate numbers start at zero in the corresponding Python list. No trial checkpoints are required.

| Model | Search and budget |
| --- | --- |
| Central and local networks | Three combinations of layer sizes, dropout, learning rate and batch size. Check 4, 8, 12 and 16 epochs. Check 24 and 32 if the winner reaches 16. |
| FedAvg network | Two combinations of network and local training settings. Check 3, 5, 8 and 10 communication rounds. |
| Central and local XGBoost | Three combinations of depth, learning rate and regularization. Check 60, 120, 210, 300 and 450 trees. Check 600 and 750 if the winner reaches 450. |
| Bagging | Two parameter sets. Check 20, 40, 60 and 90 rounds. Three banks each supply one tree per round. |
| Cyclic | Two parameter sets. Check 12, 24, 42, 60 and 90 turns. One bank supplies five trees per turn. The order is A, B, C. |
| Central and local SVMs | Six configurations. Check 4, 12 and 24 epochs. Check 48 if the winner reaches 24. |
| FedAvg SVM | The same six configurations. Check 2, 4, 8 and 12 rounds with two local epochs per round. |

The network runs use AdamW, binary cross entropy and dropout. The local optimizer restarts at each federated round.
[Flower FedAvg](pilot/federation.py) weights the updates by training row count. The validation score still gives each bank equal weight.

The [tree search](pilot/tune_updates.py) runs the client functions on separate matrices in one process to reduce startup costs.
It uses Flower's tree aggregation for bagging and passes the full booster for cyclic training.
The final notebook uses Flower clients and the [FedXgbBagging and FedXgbCyclic strategies](https://flower.ai/docs/examples/xgboost-comprehensive.html)
with Ray. [Each client](pilot/tree_updates.py) continues the shared model. Notebook 05 is an independent score ensemble.

The [SVM search](pilot/tune_svm.py) compares hinge and squared hinge loss, two learning rates and two L2 penalties.
All five selected models keep the original 268 inputs and add 561 fixed indicator columns for numeric ranges.
The [SVM code](pilot/svm.py) uses the same range boundaries at all banks. Each client starts each round
from the shared weights and intercept. It trains on its own rows and returns the updated parameters.
Flower weights these updates by training row count.

## Read the results

After validation and scoring, the notebook saves a dated folder under `practical/artifacts/pilot/` in `nn/`, `xgb/` or `svm/`.
The project excludes these generated files from Git.

- `comparison.csv` contains one row per bank and applicable model. F1 uses the positive income class.
  The formula is `F1 = 2 TP / (2 TP + FP + FN)`.
  The file reports precision and recall at the selected threshold. It also reports F1 at the standard boundary
  of 0.50 for networks and trees or 0.00 for SVMs.
- `f1_change.png` shows the change from the local model in percentage points.
  The 95% intervals use 1,000 paired bootstrap draws within each bank. Each draw keeps identical profiles together.
  The intervals reflect uncertainty in the test sample with fixed models. They exclude training variation.
- `*_rounds.csv` records client identities, training counts and model fingerprints. A missing, duplicate or stale update stops training.
- `settings.json` records package versions, feature order, seed and selected settings. The weights use PyTorch `.pt`, XGBoost `.ubj` or NumPy `.npz`.

Model capacity, training budgets and thresholds can differ. This comparison measures the selected systems as a whole.
A single test run does not establish a general advantage. Cyclic results can depend on bank order.
Local simulation does not establish deployment privacy. Model updates can carry information about the training data.

## Repeat the search only if needed

The commands below replace the selection files. The three notebooks do not run this search.
After a new search, check the selected settings and update the interpretation before reporting results.

```powershell
.venv/Scripts/python.exe -m practical.pilot.tune nn_central
.venv/Scripts/python.exe -m practical.pilot.tune nn_local
.venv/Scripts/python.exe -m practical.pilot.tune nn_federated
.venv/Scripts/python.exe -m practical.pilot.tune xgb_central
.venv/Scripts/python.exe -m practical.pilot.tune xgb_local
.venv/Scripts/python.exe -m practical.pilot.tune_updates bagging
.venv/Scripts/python.exe -m practical.pilot.tune_updates cyclic
.venv/Scripts/python.exe -m practical.pilot.tune_svm central
.venv/Scripts/python.exe -m practical.pilot.tune_svm local
.venv/Scripts/python.exe -m practical.pilot.tune_svm federated
.venv/Scripts/python.exe -m unittest practical.pilot.test_pilot -v
```
