# Roadmap — Federated XGBoost on the Bank A/B/C datasets

**Project:** FML · Group 6 · practical bank project  
**Status:** implemented · 2026-12-10 · see `practical/notebooks/` and `practical/README.md`  
**Method:** Coverdale process and target circle  
**Goal in one sentence:** Audit the three bank datasets, build a reproducible XGBoost baseline, train one local model per bank through a single reused client class, federate those models in a realistic simulation, and evaluate whether federation approaches the pooled baseline without moving raw data.

---

## 0. Scope and assumptions

- Three clients: **Bank A** (226,456 rows), **Bank B** (402,923 rows), **Bank C** (170,620 rows); target `income >50K`.
- `theoretical/` stays the methodological reference. New implementation lives in `practical/`.
- **XGBoost** is the model, **Flower simulation** is the federation runtime.
- This is a local simulation, not a production FL deployment.
- One concern per notebook; notebooks communicate through saved artifacts, not hidden kernel state.
- **All notebooks live in `practical/notebooks/`.** Shared data stays in `practical/dataset/`, generated artifacts go to `practical/artifacts/`.
- Reuse the existing work: `practical/notebook.ipynb` already contains most of the audit and feature engineering. Split and harden it into the new notebook folder instead of rewriting it.

**Repository layout:**

```text
practical/
├── dataset/                  # BankA.csv, BankB.csv, BankC.csv (read-only)
├── notebooks/                # all project notebooks (01–07)
├── artifacts/                # generated data, models, metrics (gitignored)
├── bank_client.py            # one shared client class, reused per bank
└── requirements.txt
```

**Out of scope:** secure aggregation, differential privacy, real bank deployment, credit scoring, frontend work, deep learning.

---

## 1. Coverdale target circle

| Field | Guiding question | Answer for this project |
|---|---|---|
| **Stakeholders** | For whom? | Course team (Group 6), lecturer, the three banks as data owners, end customers, auditors/regulators. |
| **Purpose** | Why? | Show whether federated XGBoost can approach a pooled model without centralising raw bank data, and document where it fails. |
| **End result** | What must exist at the end? | Seven runnable notebooks, one shared client class, processed data artifacts, central/local/federated models, a metrics table with plots, and a written review/presentation. |
| **Criteria** | How is success measured? | Reproducible run-all, no data leakage, per-bank evaluation, F1 within 2 percentage points of the central baseline (provisional), documented limitations. |

**Dependency:** stakeholder needs define the purpose, the purpose defines the end result, and the end result defines the criteria. A criterion that cannot be measured means the result is not defined yet.

---

## 2. Coverdale process → project phases

| Coverdale step | Phase | Deliverable |
|---|---|---|
| 1. Clarify the brief | Phase 0 — Setup | Agreed scope, roles, repo structure, environment. |
| 2. Agree goals | Phase 0 — Setup | Target circle above, acceptance criteria, out-of-scope list. |
| 3. Collect information | Phase 1 — Data audit | Complete per-bank audit: schema, missing values, duplicates, overlaps, label conflicts, distributions. |
| 4. Plan | Phase 2 — Data processing | Fixed feature set, splits, preprocessing contract, saved artifacts. |
| 5. Do | Phases 3–6 — Learning & evaluation | Central baseline, local models, federated simulation, comparison. |
| 6. Review | Phase 7 — Review | Criteria checked, lessons learned, next steps. |

---

## 3. Notebook map — one concern per notebook

All notebooks live in `practical/notebooks/` and must run top-to-bottom from a clean kernel. From inside that folder, the datasets are at `../dataset/` and artifacts at `../artifacts/`.

| # | Notebook | Single concern | Main outputs | Done when |
|---|---|---|---|---|
| 01 | `practical/notebooks/01_data_audit.ipynb` | Bank audit and EDA | Quality table, overlap analysis, label-conflict analysis, missing-value and distribution plots | Every data issue is listed with a decision or an open question. |
| 02 | `practical/notebooks/02_data_processing.ipynb` | Cleaning, features, splits | Processed parquet per bank/split, fitted preprocessing artifact, split manifest | Leakage checks pass; later notebooks can load artifacts without touching raw CSVs. |
| 03 | `practical/notebooks/03_central_learning.ipynb` | Central XGBoost baseline | Tuned model, validation threshold, test metrics | Model and metrics are saved; test set is used once. |
| 04 | `practical/notebooks/04_local_learning.ipynb` | Siloed per-bank XGBoost | Three local models and metrics | Each bank is trained through the same shared client class. |
| 05 | `practical/notebooks/05_federated_learning.ipynb` | Federated simulation | Global model, round history, per-bank metrics | Three-bank Flower run is reproducible from a clean kernel. |
| 06 | `practical/notebooks/06_evaluation.ipynb` | Comparison and analysis | Final tables, fairness/calibration plots, communication cost | Central, local-only and federated results are reported side by side. |
| 07 | `practical/notebooks/07_review.ipynb` | Review and reflection | Criteria check, surprises, limitations, next steps | Review answers are written down, not just discussed. |

**File contract:** `practical/artifacts/` holds processed data, models and metrics. Add it to `.gitignore`; regenerate it with the notebooks. Notebooks never write beside themselves.

---

## 4. Shared client class — one implementation, three banks

Copy the client class from the theoretical project into `practical/bank_client.py`:

- Source: `theoretical/federated_tree.py` (`GradientBoostingClient`; the same class also appears in `theoretical/project/federated_iid.ipynb`).
- Keep **one class** and instantiate it once per bank:
  - `BankClient("Bank A", X_a, y_a, params, seed)`
  - `BankClient("Bank B", X_b, y_b, params, seed)`
  - `BankClient("Bank C", X_c, y_c, params, seed)`
- Do **not** define the class again inside notebooks and do **not** create per-bank subclasses.
- Replace the internal estimator with `xgboost.XGBClassifier`; keep the existing interface (`fit`, `predict_proba`, `num_examples`, `class_counts`, best parameters).
- Add a feature-schema assertion so all three clients see the same column order and dimensions.

**Why:** one place for training logic, identical treatment of all banks, and a reusable component for the federated simulation.

---

## 5. Work packages

### Phase 0 — Setup (≈ 1 week)

- [ ] Confirm the target circle, acceptance criteria and out-of-scope list with the team/lecturer.
- [ ] Create `practical/notebooks/` and the notebook skeletons from section 3.
- [ ] Consolidate the Python environment: root `requirements.txt` and `practical/requirements.txt`.
- [ ] Add `xgboost` (pin the version) and `flwr[simulation]` to the practical environment.
- [ ] Add `practical/artifacts/` to `.gitignore`.
- [ ] Smoke-test that the existing `practical/notebook.ipynb` still runs before splitting it.

### Phase 1 — Data audit (≈ 1 week) → `practical/notebooks/01_data_audit.ipynb`

- [ ] Load all three banks; verify schema and row counts.
- [ ] Treat `?`, `*` and empty strings as missing; keep numeric `0` as a valid value.
- [ ] Quantify missing values per bank and column.
- [ ] Quantify duplicate rows and duplicate profiles; document that a profile is not a person.
- [ ] Check cross-bank profile overlap and profiles with conflicting labels.
- [ ] Analyse class balance, numeric ranges, categorical cardinality and bank differences.
- [ ] Check `education` vs `educational-num` inconsistency and decide the feature.
- [ ] Keep `race`, `gender`, `native-country` as audit fields only, not model inputs.
- [ ] Record every decision in the notebook.

### Phase 2 — Data processing (≈ 1 week) → `practical/notebooks/02_data_processing.ipynb`

- [ ] Clean strings, unify labels and validate the target.
- [ ] Split 70/15/15 by profile hash, identically across banks; lock the test set.
- [ ] Assert there is no profile overlap between train/validation/test.
- [ ] Fit numeric imputation per bank; transform capital gain/loss with `log1p`.
- [ ] Encode categoricals with the existing shared hashing configuration (or a documented shared vocabulary).
- [ ] Save `X`/`y` per bank and split as parquet plus the preprocessing artifact.
- [ ] Assert identical feature dimensions and column order across banks.
- [ ] Save a split manifest (row counts, hash seed, pandas version).

### Phase 3 — Central learning (≈ 1 week) → `practical/notebooks/03_central_learning.ipynb`

- [ ] Pool the three training splits only for this baseline.
- [ ] Tune XGBoost on training/validation (no test leakage).
- [ ] Select the decision threshold on validation for F1; report both 0.5 and tuned.
- [ ] Evaluate once on the pooled test split.
- [ ] Save the model, threshold and metrics.
- [ ] Label this result as the **upper bound**, not a deployable solution.

### Phase 4 — Local learning (≈ 0.5 week) → `practical/notebooks/04_local_learning.ipynb`

- [ ] Instantiate the shared `BankClient` once per bank.
- [ ] Train each bank only on its own data.
- [ ] Evaluate each local model on its own test split.
- [ ] Save local models and per-bank metrics.
- [ ] This is the **no-collaboration baseline**.

### Phase 5 — Federated learning (≈ 1 week) → `practical/notebooks/05_federated_learning.ipynb`

- [ ] Start the Flower simulation with three clients, one per bank.
- [ ] Reuse the tree-merge logic from `theoretical/federated_tree.py`; do not invent a second federation algorithm.
- [ ] Train local XGBoost models and merge their tree lists/margins on the server.
- [ ] Run a realistic scenario: real bank sizes, natural non-IID label mix, per-bank preprocessing.
- [ ] Optional control: synthetic IID split to isolate the non-IID effect.
- [ ] Record rounds, runtime, model size and per-bank metrics.
- [ ] Document clearly: tree merge is **not** SecureBoost and **not** secure aggregation.

### Phase 6 — Evaluation (≈ 1 week) → `practical/notebooks/06_evaluation.ipynb`

- [ ] Compare central, local-only and federated results on the same test profiles.
- [ ] Report overall and per bank: F1 (primary), precision, recall, ROC-AUC, PR-AUC, balanced accuracy, Brier score.
- [ ] Report the F1 gap to the central baseline per bank and as a macro average.
- [ ] Run at least three seeds; report mean ± standard deviation.
- [ ] Add fairness slices (`race`, `gender`) and calibration plots.
- [ ] Add communication cost: rounds × model size, plus runtime.
- [ ] State limitations: no customer ID, duplicate profiles, 1994 Adult data, no real financial-health claim, no privacy guarantee.

### Phase 7 — Review (≈ 0.5 week) → `practical/notebooks/07_review.ipynb`

- [ ] Check every acceptance criterion.
- [ ] What worked, what surprised us, what would we change?
- [ ] Which decisions were provisional and must be confirmed?
- [ ] Feed the result into the presentation and the written report.

---

## 6. Definition of done

- [ ] All notebooks run top-to-bottom from a clean kernel.
- [ ] The same test profiles are used for central, local and federated evaluation.
- [ ] No raw bank data is sent to the server; only model parameters/trees and metrics move.
- [ ] Each bank is trained through the same `BankClient` class.
- [ ] Results are reproducible with fixed seeds and saved artifacts.
- [ ] Per-bank metrics and the central-to-federated gap are documented.
- [ ] Limitations and non-claims are explicit.
- [ ] Provisional target: federated F1 is at least 0.70 and within 2 percentage points of the central F1; confirm the final threshold in Phase 0.

---

## 7. Realistic federation scenario

The simulation should not be an artificial balanced split. It should reflect the actual data situation:

1. **Different bank sizes:** A, B and C keep their real row counts.
2. **Different local data quality:** missing values and duplicates differ per bank.
3. **Natural label skew:** the positive rate differs by bank and is not artificially equalised.
4. **Local preprocessing:** imputation and encoding are fitted per bank; only the feature contract is shared.
5. **Local evaluation:** each bank evaluates the global model on its own test split; the server aggregates metrics only.
6. **Optional stress test:** synthetic IID and stronger label skew, to show how sensitive the result is.

---

## 8. Risks and open decisions

| Risk / decision | Impact | Mitigation |
|---|---|---|
| Duplicate profiles and no customer ID | Leakage and overstated metrics | Profile-hash split; run a deduplicated sensitivity check. |
| `education` vs `educational-num` inconsistency | Wrong or unstable feature | Use `educational-num`; document the decision after the audit. |
| XGBoost not in the environment | Notebooks fail | Pin the version and add it to both requirements files. |
| Hashing collisions / mismatched feature space | Invalid federation | Fixed hashing config plus a schema assertion in `BankClient`. |
| Non-IID data hurts federation | Federated model loses to local/central | Report per bank; use size-weighted merge; show the IID control. |
| Tree merge is mistaken for privacy protection | Misleading claim | Document that it is not SecureBoost, secure aggregation or DP. |
| Runtime and memory on ~800k rows | Slow experiments | Histogram tree method, subsampling, limited depth; start with one seed. |
| Scope creep | Missed deadline | Keep the out-of-scope list visible; one concern per notebook. |
| Notebook state drift | Results not reproducible | Run-all checks, saved artifacts, fixed seeds. |

**Open decisions to close in Phase 0/1:**

- Drop duplicate profiles or keep them and report both?
- Final feature set: `educational-num` only, or a corrected `education` mapping?
- Federation method: tree-list merge, margin averaging, or a Flower FedAvg variant? (Recommendation: reuse the existing tree merge.)
- Final acceptance threshold for the federated-vs-central gap.
- Do we need the synthetic IID control, or is the natural bank split enough?

---

## 9. Timeline (relative, estimates)

| Phase | Duration | Depends on |
|---|---:|---|
| 0 — Setup | 1 week | — |
| 1 — Data audit | 1 week | Phase 0 |
| 2 — Data processing | 1 week | Phase 1 decisions |
| 3 — Central learning | 1 week | Phase 2 artifacts |
| 4 — Local learning | 0.5 week | Phase 2, `BankClient` |
| 5 — Federated learning | 1 week | Phase 4 |
| 6 — Evaluation | 1 week | Phases 3–5 |
| 7 — Review | 0.5 week | Phase 6 |
| **Total** | **≈ 7 weeks** | |

---

## 10. Review questions

- Did we answer the original question, or only build a pipeline?
- Which data decision had the largest effect on the result?
- Is the federated model close enough to the central baseline to be useful?
- Where does federation lose performance: per bank, class or feature?
- What would we do differently with real bank data and real security requirements?
- What is the smallest next step that would make this project stronger?
