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
display(selection_table(["xgb_central"]))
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

display(selection_table(names))
