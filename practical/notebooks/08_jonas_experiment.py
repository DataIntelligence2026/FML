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
# **Does a shared model find more customers with income above USD 50,000 at each bank?**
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
root = next(folder for folder in (here, *here.parents, Path(sys.prefix).parent)
            if (folder / "practical/bank_data.py").is_file())
sys.path.insert(0, str(root))

from practical.pilot.validation import BANKS, selected, selection_table
from practical.pilot.networks import fit_network

import torch

torch.set_num_threads(1)
central_recipe = selected("nn_central")
display(selection_table(["nn_central"]))
print(central_recipe)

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
names = []
for bank in BANKS:
    name = "nn_" + bank.replace(" ", "")
    names.append(name)
    recipe = selected(name)
    print(bank, recipe["hidden"], "hidden units |", recipe["budget"], "epochs", flush=True)
    local[bank] = fit_network(bank, recipe)

display(selection_table(names))

# %% [markdown]
# ## 3. Train one shared network with Flower
#
# **FedAvg** sends the same starting weights to all three banks. Each bank trains for two epochs.
# Flower multiplies each update by the bank's share of training rows, then adds the results.
# The shared model returns to all three banks in the next round.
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
display(selection_table(["nn_federated"]))
shared, rounds = federated_network(shared_recipe)

# %% [markdown]
# **Check the handoff.** The server checks every bank's fingerprint after the bank loads the weights.
# Each value in round 2 must match the server's output from round 1. This view shows 12 characters.

# %%
first_output = rounds.loc[rounds.step == 1, "server_after"].iloc[0]
second_round = rounds.loc[rounds.step == 2].set_index("bank")
assert set(second_round.index) == set(BANKS) and second_round.loaded.eq(first_output).all()
print("Round 1 output:", first_output[:12])
display(second_round.assign(loaded=second_round.loaded.str[:12])[["training_rows", "loaded"]])

# %% [markdown]
# ## 4. Compare the selected models on test rows
#
# Each bank tests the models on the same customers. F1 combines precision and recall.
# A positive change means that the shared model achieved a higher F1 than the bank's own model.
# The change is in percentage points. Check the false alarms (FP) and missed cases (FN) as well.
#
# The code reloads every checkpoint and checks its predictions and validation score before the test.
# The last table also shows F1 at a common threshold of 0.50. This helps identify the effect of threshold selection.

# %%
from practical.pilot.report import evaluate

models = {"central": central, **local, "federated": shared}
results, folder = evaluate("nn", models, {"federated": rounds})
display(results.pivot(index="bank", columns="method", values="f1").round(4))

# %%
changes = results[results.method.isin(["federated"])]
display(changes.pivot(index="bank", columns="method", values="change_pp").round(2))
display(results.set_index(["bank", "method"])[
    ["test_rows", "threshold", "precision", "recall", "tp", "fp", "fn", "f1_at_0.5"]
].round(4))

# %% [markdown]
# The comparison uses one final seed. The validation scores cover three seeds on the same splits.
# Model sizes and training budgets differ. The comparison measures the selected systems as a whole.
# It cannot isolate the effect of collaboration. A local simulation cannot prove privacy in production.
