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
# # 09 | XGBoost across three banks
#
# **Does it help to build new trees together?** Compare each bank's own model with a central reference,
# a model that combines parallel updates and a model that passes from bank to bank.
#
# Run [notebook 02](02_data_processing.ipynb) once. Select **Python (FML venv)** and click **Run All**.
# The same prepared rows also feed [the neural networks](08_jonas_experiment.ipynb).
# The [validation search](../pilot/tune.py) runs separately. Only the selected models train here.
#
# ## 1. Train a central reference
#
# Only this model pools the three synthetic training splits. Each new tree corrects errors in the current model.
# Depth controls how many decisions a tree can make in a path. The learning rate limits each tree's effect.
#
# We compared depths 4, 6 and 8 with different learning rates and regularization.
# Larger models can fit more detail. We used validation F1 to decide when to stop.
# The selected central model has 450 trees. Neither 600 nor 750 trees improved the three-seed mean.
#
# The selection score gives each bank the same weight. We average validation F1 over seeds 42, 137 and 2026.
# The table shows the winning tree count, decision threshold, mean F1 and standard deviation across seeds.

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
from practical.pilot.boosting import fit_booster

central_recipe = selected("xgb_central")
display(selection_table(["xgb_central"]).rename(columns={"budget": "trees"}))
print(central_recipe)

# %%
central = fit_booster("central", central_recipe)
print("Central trees:", central.num_boosted_rounds())

# %% [markdown]
# ## 2. Train one independent model per bank
#
# The three banks start from the same search space. Each uses only its own training and validation rows.
# The best trees for Bank A were shallower than those for B and C. Each threshold came from that bank's
# validation predictions. Thresholds affect the balance between false alarms and missed cases.

# %%
local = {}
names = []
for bank in BANKS:
    name = "xgb_" + bank.replace(" ", "")
    names.append(name)
    recipe = selected(name)
    local[bank] = fit_booster(bank, recipe)
    print(bank, "| depth", recipe["depth"], "| trees", local[bank].num_boosted_rounds())

display(selection_table(names).rename(columns={"budget": "trees"}))

# %% [markdown]
# ## 3. Combine updates with Flower bagging
#
# Notebook 05 scores fixed local ensembles. Here each bank starts a round with the same shared booster.
# It builds **one new tree** on its own training rows and sends only that tree to Flower.
# The server appends all three trees. Every bank uses that combined model in the next round.
# A round adds three trees, irrespective of how many customers a bank has.
#
# The [validation search](../pilot/tune_updates.py) checks budgets locally with the same tree updates.
# The selected run below uses [Flower and Ray](../pilot/federation.py) on this computer.
# The server checks the incoming model fingerprint and the training count for every reply.

# %%
from practical.pilot.tree_updates import federated_booster

bagging_recipe = selected("xgb_bagging")
display(selection_table(["xgb_bagging"]).rename(columns={"budget": "rounds"}))
bagging, bagging_rounds = federated_booster(bagging_recipe)
print("Trees in the shared model:", bagging.num_boosted_rounds())

# %%
first_output = bagging_rounds.loc[bagging_rounds.step == 1, "server_after"].iloc[0]
next_inputs = bagging_rounds.loc[bagging_rounds.step == 2].set_index("bank").loaded
assert set(next_inputs.index) == set(BANKS) and next_inputs.eq(first_output).all()
print("Round 1 output:", first_output[:12])
display(next_inputs.str[:12].rename("Round 2 input").to_frame())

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

models = {"central": central, **local, "bagging": bagging}
results, folder = evaluate("xgb", models, {"bagging": bagging_rounds})
display(results.pivot(index="bank", columns="method", values="f1").round(4))

# %%
changes = results[results.method.isin(["bagging"])]
display(changes.pivot(index="bank", columns="method", values="change_pp").round(2))
display(results.set_index(["bank", "method"])[
    ["test_rows", "threshold", "precision", "recall", "tp", "fp", "fn", "f1_at_0.5"]
].round(4))

# %% [markdown]
# The comparison uses one final seed. The validation scores cover three seeds on the same splits.
# Model sizes and training budgets differ. The comparison measures the selected systems as a whole.
# It cannot isolate the effect of collaboration. A local simulation cannot prove privacy in production.
