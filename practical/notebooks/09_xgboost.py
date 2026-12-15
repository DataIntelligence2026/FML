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
for root in (here, *here.parents, Path(sys.prefix).parent):
    if (root / "practical/bank_data.py").is_file():
        break
else:
    raise FileNotFoundError("Open the notebook in the FML repository with the FML kernel.")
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
local_names = []
for bank in BANKS:
    name = "xgb_" + bank.replace(" ", "")
    local_names.append(name)
    recipe = selected(name)
    local[bank] = fit_booster(bank, recipe)
    print(bank, "| depth", recipe["depth"], "| trees", local[bank].num_boosted_rounds())

display(selection_table(local_names).rename(columns={"budget": "trees"}))

# %% [markdown]
# ## 3. Train two shared models with Flower
#
# Notebook 05 scores fixed local ensembles. Here each bank builds new trees on the shared model.
# The server checks the fingerprint of each incoming model and the training count for every reply.
# See the [bank updates](../pilot/tree_updates.py) and the [Flower server](../pilot/federation.py).
#
# | Strategy | What happens in one step? | What returns to the server? |
# | --- | --- | --- |
# | Bagging | A, B and C start from the same model. Each bank adds one tree. | Three new trees in total |
# | Cyclic | One bank adds five trees. The next bank receives the updated model. | The complete model |
#
# Bagging gives each bank the same number of trees. The number of rows does not determine its share.
# Cyclic training always uses the order A, B, C. We check only complete cycles so each bank gets equal turns.
# The last bank can affect the final result. We did not compare other orders.
#
# The search selected 90 rounds for bagging and 90 turns for cyclic training.
# That gives 270 and 450 trees respectively. Both runs reached their search limits.
#
# The [validation search](../pilot/tune_updates.py) screens budgets locally. It uses the same client functions
# and tree aggregation without Ray. The final models use Flower and Ray. They start independently.
# Each starts with a probability of 0.5. The tree count and learning rate can differ.
# Flower can show warnings about Windows and the Python launcher.

# %%
from practical.pilot.federation import federated_boosters

bagging_recipe = selected("xgb_bagging")
cyclic_recipe = selected("xgb_cyclic")
display(selection_table(["xgb_bagging", "xgb_cyclic"]).rename(columns={"budget": "steps"}))
print("Bagging rounds:", bagging_recipe["budget"])
cycles = cyclic_recipe["budget"] // len(BANKS)
print("Cyclic turns:", cyclic_recipe["budget"], "| Full cycles:", cycles)

# %%
# Start Ray once. Each strategy starts with an empty ensemble.
bagging_run, cyclic_run = federated_boosters([bagging_recipe, cyclic_recipe])
bagging, bagging_rounds = bagging_run
cyclic, cyclic_rounds = cyclic_run

# %% [markdown]
# ### Bagging | Check the first handoff
#
# Compare the first server output with all three inputs in round 2. They must match.
# The server checks the full fingerprint. The table shows its first 12 characters.

# %%
print("Bagging trees:", bagging.num_boosted_rounds())
first_output = bagging_rounds.loc[bagging_rounds.step == 1, "server_after"].iloc[0]
next_inputs = bagging_rounds.loc[bagging_rounds.step == 2].set_index("bank").loaded
assert set(next_inputs.index) == set(BANKS)
assert next_inputs.eq(first_output).all()
print("Round 1 output:", first_output[:12])
display(next_inputs.str[:12].rename("Round 2 input").to_frame())

# %% [markdown]
# ### Cyclic | Follow the shared model from A to B to C and back to A
#
# In each row after the first, the incoming fingerprint must match the preceding server output.
# If a bank started from scratch, this check would fail.

# %%
print("Cyclic trees:", cyclic.num_boosted_rounds())
incoming = cyclic_rounds.loaded.tolist()
outgoing = cyclic_rounds.server_after.tolist()
assert incoming[1:] == outgoing[:-1]
turns = cyclic_rounds[["step", "bank"]].head(6).copy()
turns["incoming"] = cyclic_rounds.loaded.str[:12]
turns["outgoing"] = cyclic_rounds.server_after.str[:12]
turns["trees_after"] = turns.step * cyclic_recipe["trees_per_turn"]
display(turns)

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

models = {"central": central, **local, "bagging": bagging, "cyclic": cyclic}
histories = {"bagging": bagging_rounds, "cyclic": cyclic_rounds}
results, folder = evaluate("xgb", models, histories)
f1_by_bank = results.pivot(index="bank", columns="method", values="f1")
display(f1_by_bank[["local", "central", "bagging", "cyclic"]].round(4))

# %% [markdown]
# The dot shows the F1 difference for each bank. The line shows a 95% interval from 1,000 paired
# bootstrap samples. We sample whole customer profiles because some profiles occur more than once.
# A line that crosses zero means the direction of the difference is uncertain on these test cases.
# The interval keeps the trained models fixed. It does not cover training variation.

# %%
from practical.pilot.uncertainty import plot_changes

plot_changes(results, folder)
changes = results[results["method"].isin(["bagging", "cyclic"])]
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
# The [test scores](../pilot/test_scores_2026-12-15.csv) use seed 42. Each change is in F1 percentage points
# relative to the bank's own XGBoost model. The central model is a lab reference.
#
# | Bank | Local F1 | Central F1 | Bagging F1 | Bagging change | Cyclic F1 | Cyclic change |
# | --- | ---: | ---: | ---: | ---: | ---: | ---: |
# | A | 78.53% | 78.68% | 78.36% | -0.17 | 78.38% | -0.14 |
# | B | 66.55% | 66.66% | 66.13% | -0.42 | 66.25% | -0.31 |
# | C | 66.36% | 67.15% | 66.74% | +0.37 | 66.65% | +0.29 |
#
# **Bank C was the only bank with a higher F1 for both shared tree models.** Its intervals included zero.
# Bagging reduced false alarms by 363 but missed 156 more cases. Cyclic training reduced false alarms
# by 326 but missed 143 more cases. Check the cost of each error before choosing either model.
#
# Bank A's intervals also included zero. Both intervals for Bank B were below zero.
# At Bank B the three models used the same 0.36 threshold. The cyclic model missed 62 more cases
# and prevented only one false alarm. The local model is the stronger choice there.
