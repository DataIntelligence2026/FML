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
# # 08 | Jonas experiment - Neural networks
#
# **Does a shared network improve F1 for income above USD 50,000 at each bank?**
#
# Run [notebook 02](02_data_processing.ipynb) once. Select **Python (FML venv)** and click **Run All**.
# The cells train the selected models from scratch. The [validation search](../pilot/tune.py) runs separately.
#
# ## 1. Train a central reference
#
# The central model can see all 558,661 synthetic training rows. This gives us a lab reference.
# Notebook 02 keeps matching profiles in the same split. The test rows stay outside model selection.
#
# We compared three network designs after 4, 8, 12 and 16 epochs. An epoch is one pass through the training rows.
# The top design reached the 16-epoch limit, so we also tested 24 and 32 epochs.
# The best mean score came at 32 epochs. This is the upper limit of this search.
# The selection score gives each bank the same weight. It averages validation F1 over seeds 42, 137 and 2026.
# The table shows the winner and the standard deviation across seeds. We use seed 42 for the final fit.

# %%
import os
import sys
from pathlib import Path

from IPython.display import display

os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")
os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")

# Support both the notebook folder and the project root.
here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for root in (here, *here.parents, Path(sys.prefix).parent):
    if (root / "practical/bank_data.py").is_file():
        break
else:
    raise FileNotFoundError("Open the notebook in the FML repository with the FML kernel.")
sys.path.insert(0, str(root))

from practical.pilot.validation import BANKS, selected, selection_table
from practical.pilot.networks import fit_network

import torch

torch.set_num_threads(1)
central_recipe = selected("nn_central")
display(selection_table(["nn_central"]).rename(columns={"budget": "epochs"}))
print("Learning rate", central_recipe["lr"], "| Batch size", central_recipe["batch"])

# %% [markdown]
# Each layer learns combinations of the 268 inputs. Dropout switches off some units during training.
# AdamW adjusts the weights in small batches. The output is a single score for each customer.
# The sigmoid function converts this score to a probability.

# %%
central = fit_network("central", central_recipe)
print(central)

# %% [markdown]
# ## 2. Give each bank its own small network
#
# Only the bank's own training rows update its model. Only its validation rows set the threshold.
# A threshold of 0.37 means that the model predicts the positive class at a probability of 37% or higher.
# We checked 24 and 32 epochs when a bank reached the first limit of 16.
#
# Banks A and C selected 24 epochs. Bank B selected 12. Extra training did not improve every model.

# %%
local = {}
local_names = []
for bank in BANKS:
    name = "nn_" + bank.replace(" ", "")
    local_names.append(name)
    recipe = selected(name)
    print(bank, recipe["hidden"], "hidden units |", recipe["budget"], "epochs", flush=True)
    local[bank] = fit_network(bank, recipe)

display(selection_table(local_names).rename(columns={"budget": "epochs"}))

# %% [markdown]
# ## 3. Train one shared network with Flower
#
# **FedAvg** sends the same starting weights to all three banks. Each bank trains for two epochs.
# Flower multiplies each update by the bank's share of training rows, then adds the results.
# The shared model returns to all three banks in the next round.
#
# Bank B supplies about half of the training rows, so it contributes about half of each update.
# Each bank still has one vote in the validation score. This prevents size alone from deciding model selection.
#
# The validation search compared two training plans at 3, 5, 8 and 10 rounds.
# The selected network has 64 and 32 hidden units. Eight rounds give each row 16 passes.
# The local optimizer restarts each round. The network keeps the shared weights.
#
# See [network_update and run_rounds](../pilot/federation.py) for the actual client and server code.
# The simulation runs locally with Ray. Flower can show warnings about Windows and the Python launcher.

# %%
from practical.pilot.federation import federated_network

shared_recipe = selected("nn_federated")
display(selection_table(["nn_federated"]).rename(columns={"budget": "rounds"}))
shared, rounds = federated_network(shared_recipe)

# %% [markdown]
# **Check the handoff.** The server checks every bank's fingerprint after the bank loads the weights.
# Each value in round 2 must match the server's output from round 1. This view shows 12 characters.

# %%
first_output = rounds.loc[rounds.step == 1, "server_after"].iloc[0]
second_round = rounds.loc[rounds.step == 2].set_index("bank")
assert set(second_round.index) == set(BANKS)
assert second_round.loaded.eq(first_output).all()
print("Round 1 output:", first_output[:12])
handoff = second_round[["training_rows"]].copy()
handoff["round_2_input"] = second_round["loaded"].str[:12]
display(handoff)

# %% [markdown]
# ## 4. Compare the selected models on test rows
#
# Each bank tests the models on the same customers. F1 combines precision and recall.
# A positive change means that the shared model achieved a higher F1 than the bank's own model.
# The change is in percentage points. Check the false alarms (FP) and missed cases (FN) as well.
#
# The code reloads every checkpoint and checks its predictions and validation score before the test.
# The error table also shows F1 at a common threshold of 0.50. This helps identify the effect of threshold selection.

# %%
from practical.pilot.report import evaluate

models = {"central": central, **local, "federated": shared}
results, folder = evaluate("nn", models, {"federated": rounds})
f1_by_bank = results.pivot(index="bank", columns="method", values="f1")
display(f1_by_bank[["local", "central", "federated"]].round(4))

# %% [markdown]
# The dot shows the F1 difference for each bank. The line shows a 95% interval from 1,000 paired
# bootstrap samples. We sample whole customer profiles because some profiles occur more than once.
# A line that crosses zero means the direction of the difference is uncertain on these test cases.
# The interval keeps the trained models fixed. It does not cover training variation.

# %%
from practical.pilot.uncertainty import plot_changes

plot_changes(results, folder)
changes = results[results["method"] == "federated"]
intervals = changes.set_index(["bank", "method"])
display(intervals[["change_pp", "lower_pp", "upper_pp"]].round(3))

# %% [markdown]
# A higher F1 can come with more false alarms. Compare FP and FN before recommending a model.

# %%
error_columns = ["test_rows", "threshold", "precision", "recall", "tp", "fp", "fn", "tn", "f1_at_0.5"]
by_model = results.set_index(["bank", "method"])
display(by_model[error_columns].round(4))

# %% [markdown]
# The comparison uses one final seed. The validation scores cover three seeds on the same splits.
# Model sizes and training budgets differ. The comparison measures the selected systems as a whole.
# It cannot isolate the effect of collaboration. A local simulation cannot prove privacy in production.

# %% [markdown]
# ## 5. What changed in the 2026-12-15 run?
#
# The [test scores](../pilot/test_scores_2026-12-15.csv) use seed 42.
# Each row compares FedAvg with that bank's selected local network.
#
# | Bank | Local F1 | FedAvg F1 | Change in points | Change in false alarms | Change in missed cases |
# | --- | ---: | ---: | ---: | ---: | ---: |
# | A | 77.01% | 77.03% | +0.02 | +685 | -434 |
# | B | 63.64% | 63.93% | +0.29 | -912 | +365 |
# | C | 63.32% | 64.11% | +0.79 | -111 | -2 |
#
# **Bank C had the clearest gain.** The shared model made 111 fewer false alarms and missed two fewer cases.
# Bank A's interval included zero. Bank B reduced false alarms at the cost of more missed cases.
# Different costs for these two errors can change the bank's decision.
