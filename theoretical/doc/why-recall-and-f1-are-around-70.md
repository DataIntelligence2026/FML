# Why are recall and F1 around 70%?

This project predicts whether a person earns more than 50K (`income >50K`).
On the official test split, the current default 5-client / 10-round run gives:

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| Central GBM @ 0.42 | 0.739 | 0.679 | **0.707** |
| Federated GBM tree merge @ 0.42 | 0.734 | 0.673 | **0.702** |
| Central MLP @ 0.50 | 0.594 | 0.822 | 0.689 |
| Federated MLP @ 0.50 | 0.568 | 0.846 | **0.680** |

The central GBM still has the best F1 and lands near the familiar 70% mark. The
merged GBM is close behind. The federated MLP deliberately leans toward recall,
so its recall is higher but its precision and F1 are lower.

Across three seeds the federated MLP stays at F1 0.678 ± 0.002 for IID and
0.676 ± 0.002 for label skew, and the central GBM is 0.707 ± 0.000, so the
default runs are representative. The tree-merge row is one default seed-42 IID
run, not a 3-seed mean.

## The smoke detector analogy

Think of the model as a smoke detector for high earners.

- **Recall** answers: *of all the real high earners, how many did we find?*
  - Recall = 0.70 means we find 70 out of 100 real high earners and miss 30.
- **Precision** answers: *of everyone we flagged as a high earner, how many
  really are?*
  - Precision = 0.70 means 70 out of 100 flags are correct and 30 are false alarms.
- **F1** combines precision and recall into one score. When both are around
  70%, F1 is also around 70%.

## Why the central GBM is around 70 F1

The GBM has a sensitivity knob: the decision threshold, `GBM_THRESHOLD = 0.42`.

- **Lower the threshold** → the model flags more people.
  - Recall goes up: fewer high earners are missed.
  - Precision goes down: more false alarms.
- **Raise the threshold** → the model flags fewer people.
  - Precision goes up: fewer false alarms.
  - Recall goes down: more high earners are missed.

The 0.42 value was chosen by testing values from 0.20 to 0.60 on out-of-fold
training predictions and picking the one with the best F1. That balance lands
near F1 0.70, with about 74% precision and 68% recall on the test split.

## Why the federated GBM tree merge is close to the central GBM

In Federated GBM (tree merge) mode, every client trains an independent GBM.
The server combines the local tree lists into one model:

```text
score(x) = average_i (base_i + learning_rate_i * sum_t tree_it(x))
```

The default run averages those raw scores by client row count, so the result is
one deployable tree ensemble. Because the default partitions are IID and all
clients start from the same server GBM parameters, the merged model reaches F1
0.702, close to the central GBM's 0.707.

This is not FedAvg and not joint SecureBoost/FedTree training. Clients finish
their own models first, and tree structures are sent to the server. A client
uses the server parameters only when its "Use server GBM params" checkbox is on;
otherwise it uses its own local parameters, optionally tuned with a 3-fold F1
grid search.

## Why the federated MLP has higher recall and lower F1

The federated model is a small neural network trained with FedAvg. Each client
uses `BCEWithLogitsLoss` with a positive-class weight (`pos_weight`) to stop the
majority `<=50K` class from dominating. That weighting acts like lowering the
threshold: the model becomes eager to flag high earners.

- Recall rises to roughly **0.85**.
- Precision falls to roughly **0.57**.
- F1 ends up around **0.68**, below the central GBM's 0.72.

This is not a bug. It is a different operating point. The MLP threshold is
`THRESHOLD = 0.50` and has not been tuned for F1 yet. Tuning it on validation
predictions would move the trade-off toward precision and usually raise F1.

## Why not 95% recall and 95% precision?

Two reasons:

1. **The classes overlap.** Many people have similar age, education, occupation,
   and working hours but different incomes. The model cannot separate all of
   them perfectly. The central GBM reaches ROC-AUC ≈ 0.921, the merged GBM
   ≈ 0.919, and the federated MLP ≈ 0.909. All rank reasonably well but not
   perfectly.
2. **The data is imbalanced.** Only about 24% of the training rows are high
   earners. A model that always predicts "not a high earner" would be about 76%
   accurate but would have 0% recall. Real progress means trading some
   precision for recall, or vice versa.

## How to change the result

- **Want higher recall?** Lower the threshold. You will catch more high
  earners, but also raise more false alarms.
- **Want higher precision / F1?** Raise the MLP threshold, or tune it on a
  validation split instead of using the default 0.50.
- **Want both to improve?** You need better features, more data, or a
  cost-sensitive objective that reflects the real cost of a missed high earner
  versus a false alarm.

## Where this lives in the code

- Central GBM threshold: `GBM_THRESHOLD = 0.42` in
  `theoretical/federated_core.py`
- Federated MLP threshold: `THRESHOLD = 0.50` in
  `theoretical/federated_core.py`
- GBM tree merge and merged predictions: `theoretical/federated_tree.py`
- Per-client GBM parameters: `CLIENT_PARAMS`, `CLIENT_OPTIMIZED`, and
  `CLIENT_USE_SERVER_PARAMS` in `theoretical/federated_core.py`
- Class weighting: `pos_weight` in `theoretical/federated_model.py`
- Metric calculation: `metrics_from_probs` in `theoretical/federated_core.py`
- Threshold selection for the GBM: `choose_threshold` in
  `theoretical/project/model_evaluation.py`
