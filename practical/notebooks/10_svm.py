# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python (FML venv)
#     language: python
#     name: fml
# ---

# %% [markdown]
# # 10 | Can a small federated SVM predict income?
#
# **Question.** Can three banks share a support vector machine (SVM) that beats their own local models?
# The positive class is annual income above USD 50,000. The banks use synthetic data based on
# [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult). The target measures income. It cannot establish creditworthiness.
#
# Run [notebook 02](02_data_processing.ipynb) once. Choose **Python (FML venv)** and click **Run All**.
# This notebook trains five selected models from scratch. It uses the same rows as
# [the neural networks](08_jonas_experiment.ipynb) and [XGBoost](09_xgboost.ipynb).
#
# ## 1. Why use a linear SVM?
#
# - The banks have 558,661 training rows. The fit time of a standard
#   [kernel SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)
#   grows at least quadratically with the number of rows.
# - A [linear SVM](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDClassifier.html)
#   can train directly on sparse inputs. Each bank sends a vector of weights and one intercept.
# - XGBoost can learn interactions between inputs. Tree models performed well in a
#   [benchmark of 45 tabular datasets](https://papers.nips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html).
#   The last section compares the actual results for these banks.
#
# The SVM multiplies each input by its weight, adds the products and adds the intercept.
# The result is a signed score called a **margin**. A margin of 0.30 does not mean a 30% probability.
# The standard decision boundary is zero. We choose a threshold on validation data to maximize F1.
# For example, a score of −0.10 exceeds the selected shared threshold of −0.28. It predicts income above USD 50,000.
# If the banks need probabilities, [logistic regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)
# is another option. Check its [calibration](https://scikit-learn.org/stable/modules/calibration.html) at each bank.

# %%
import os
import sys
from pathlib import Path

import pandas as pd
from IPython.display import display

os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")
os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")

here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for root in (here, *here.parents, Path(sys.prefix).parent):
    if (root / "practical/bank_data.py").is_file():
        break
else:
    raise FileNotFoundError("Open the notebook in the FML repository with the FML kernel.")
sys.path.insert(0, str(root))

from practical.bank_data import load_manifest
from practical.pilot.svm import fit_svm
from practical.pilot.validation import BANKS, selected, selection_table

manifest = load_manifest()
for bank in BANKS:
    count = manifest["rows"][bank]["train"]
    rate = manifest["positive_rate"][bank]["train"]
    print(f"{bank} | {count:,} training rows | {rate:.1%} above USD 50,000")

# %% [markdown]
# ## 2. Train the central reference
#
# Only the central reference pools training rows. The [training code](../pilot/svm.py) uses stochastic gradient
# descent. Hinge loss penalizes mistakes and correct predictions too close to the boundary.
# [Squared hinge loss](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)
# squares this penalty. L2 regularization limits large weights.
#
# The original 268 inputs give one weight to each numeric value. This can miss changes across age groups.
# The [search](../pilot/tune_svm.py) also tried [one-hot bands](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_discretization.html).
# For example, a 42-year-old activates the 40–44 column. Each band can have its own weight.
# The bands cover age, education, capital gain, capital loss and weekly hours. All banks use the same fixed boundaries.
#
# We compared six configurations and three seeds (42, 137 and 2026). We checked 4, 12 and 24 epochs.
# If 24 won, we also checked 48. We tried margins from −1.20 to +1.20 in steps of 0.02.
# For central and shared models, one threshold applies to all banks. Each bank has equal weight in validation F1.
# The final fit uses seed 42. The notebook only trains the selected configurations.

# %%
central_recipe = selected("svm_central")
display(selection_table(["svm_central"]).rename(columns={"budget": "epochs"}))
print("Loss", central_recipe["loss"], "| Learning rate", central_recipe["learning_rate"])
print("L2 penalty", central_recipe["alpha"], "| Extra bands", central_recipe["use_bands"])

central = fit_svm("central", central_recipe)
print("Central weights", central.weights.size)

# %% [markdown]
# ## 3. Train one independent SVM at each bank
#
# Each local SVM starts with zero weights. Each bank selects its settings using only its own validation rows.
# The table shows the selected epoch count, threshold, mean validation F1 and standard deviation across seeds.

# %%
local = {}
local_names = []
for bank in BANKS:
    name = "svm_" + bank.replace(" ", "")
    local_names.append(name)
    recipe = selected(name)
    local[bank] = fit_svm(bank, recipe)
    print(bank, "|", recipe["loss"], "| Extra bands", recipe["use_bands"])

display(selection_table(local_names).rename(columns={"budget": "epochs"}))

# %% [markdown]
# ## 4. Train one shared SVM with Flower
#
# 1. The server sends the same starting weights and intercept to each bank.
# 2. Each bank continues training for two passes over its own rows. It averages the steps within that fit.
# 3. [FedAvg](https://proceedings.mlr.press/v54/mcmahan17a.html) averages the three returned models.
#    Each bank's share equals its share of training rows. Bank B has about half of the total.
# 4. The next round starts from the new shared model. Only the first round starts from zero.
#
# We compared 2, 4, 8 and 12 rounds. The [Flower code](../pilot/federation.py) uses three clients on this computer.
# Both the search and the final fit use Flower. The simulation demonstrates model exchange.
# It provides no isolation between bank files. Model updates can also reveal information about training data.
#
# **What helped during selection?** At 12 rounds, the numeric bands raised mean validation F1 from 66.58% to 69.37%.
# Both trials used squared hinge loss, the same learning rate and the same L2 penalty. Each selected its own threshold.
# With bands, 4 and 12 rounds both scored 69.37% after rounding. The unrounded score selected 12 rounds.
# See [validation results](../pilot/selection/svm_federated.csv) for candidates 1 and 3.

# %%
from practical.pilot.federation import federated_svm

shared_recipe = selected("svm_federated")
display(selection_table(["svm_federated"]).rename(columns={"budget": "rounds"}))
print("Loss", shared_recipe["loss"], "| Extra bands", shared_recipe["use_bands"])
shared, rounds = federated_svm(shared_recipe)

# %% [markdown]
# The server checks every client's model fingerprint and training row count.
# Compare the first server output with all three inputs in round 2. The table shows the first 12 characters.
# The byte count covers the weights and intercept in one update. It excludes message headers.

# %%
first_output = rounds.loc[rounds["step"] == 1, "server_after"].iloc[0]
second_round = rounds.loc[rounds["step"] == 2].set_index("bank")
handoff = second_round[["training_rows"]].copy()
handoff["round_2_input"] = second_round["loaded"].str[:12]
print("Round 1 output", first_output[:12])
display(handoff)

update_bytes = shared.weights.nbytes + shared.intercept.nbytes
print(f"{shared.weights.size} weights and one intercept | {update_bytes:,} bytes per update")

# %% [markdown]
# ## 5. Does federation help each bank?
#
# The [evaluation code](../pilot/report.py) reloads all five models. It verifies their validation scores
# before it opens any test split. Each bank compares the three models on the same test rows.
# F1 combines precision and recall for the higher income class. Higher values are better.

# %%
from practical.pilot.report import evaluate

models = {"central": central, **local, "federated": shared}
results, folder = evaluate("svm", models, {"federated": rounds})
f1_by_bank = results.pivot(index="bank", columns="method", values="f1")
display(f1_by_bank[["local", "central", "federated"]].round(4))

# %% [markdown]
# Each dot shows the difference between shared and local F1 in percentage points.
# Each line shows a 95% interval from 1,000 paired bootstrap samples of customer profiles.
# A line across zero leaves the direction uncertain. The interval holds the trained models fixed.

# %%
from practical.pilot.uncertainty import plot_changes

plot_changes(results, folder)
changes = results[results["method"] == "federated"].set_index("bank")
display(changes[["change_pp", "lower_pp", "upper_pp"]].round(3))

# %% [markdown]
# A lower threshold can reduce missed cases (FN) and increase false alarms (FP).
# Compare F1 at the standard boundary of zero with F1 at the selected threshold.

# %%
error_columns = ["threshold", "f1_at_0.0", "f1", "precision", "recall", "fp", "fn", "test_rows"]
display(results.set_index(["bank", "method"])[error_columns].round(4))

# %% [markdown]
# ## 6. Which shared model performed best?
#
# Compare this run with the [saved scores for notebooks 08 and 09](../pilot/test_scores_2026-12-15.csv).
# The table reports F1 in percent and gives each bank the same weight in the mean.
# Local XGBoost is an independent reference. The other four rows use federated training.
# The comparisons use different training budgets, features and thresholds. They measure complete systems.

# %%
previous = pd.read_csv(root / "practical/pilot/test_scores_2026-12-15.csv")
previous_f1 = previous.pivot(index="bank", columns=["family", "method"], values="f1")
comparison = pd.DataFrame({
    "Local XGBoost": previous_f1["xgb", "local"],
    "FedAvg network": previous_f1["nn", "federated"],
    "FedAvg SVM": f1_by_bank["federated"],
    "XGBoost bagging": previous_f1["xgb", "bagging"],
    "XGBoost cyclic": previous_f1["xgb", "cyclic"],
}).T
comparison["Mean"] = comparison.mean(axis=1)
display((100 * comparison).round(2))

# %% [markdown]
# ## 7. What did we learn on 2026-12-15?
#
# The [SVM test results](../pilot/svm_scores_2026-12-15.csv) cover 119,655 cases.
# Each change below compares the shared SVM with the bank's own SVM.
#
# | Bank | Local F1 | Shared F1 | Change in points | Change in false alarms | Change in missed cases |
# | --- | ---: | ---: | ---: | ---: | ---: |
# | A | 77.74% | 77.59% | −0.15 | +695 | −409 |
# | B | 65.47% | 65.46% | −0.01 | −355 | +174 |
# | C | 65.56% | 65.78% | +0.22 | −14 | −8 |
#
# Only Bank C had fewer errors of both types. All three intervals included zero.
# The data give no clear evidence of an F1 gain for any bank from sharing this SVM.
#
# **For the pilot, choose cyclic XGBoost if mean F1 is the priority.** It led the shared SVM by 0.82 percentage points.
# Its advantage over bagging was only 0.02 points. Local XGBoost still scored highest among these options at A and B.
#
# **The SVM is a compact alternative.** Its mean F1 was 69.61%, compared with 68.36% for the shared neural network.
# One bank sent 6,640 bytes of SVM parameters per round, compared with 77,316 bytes for the network.
# Across 12 SVM rounds and 8 network rounds, this reduced parameter bytes per bank by 87%.
# This calculation excludes protocol overhead. The same test profiles served all three notebooks.
# Use a new sample to confirm the final model choice.
