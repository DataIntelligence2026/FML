# Federated income prediction on UCI Adult

**Simon Koller, Florian Schmid, and Jonas Beer** · Group 6

## Research question

Can we train one model to predict whether a person earns more than $50,000 per year when different clients hold different training rows? We used UCI Adult to test how the number of clients, the size of their data sets, and the share of high incomes affect the result. Each client was a simulated participant with part of the training set.

## Why we trained a shared model

We first trained one gradient boosting model per client in the [original notebook](https://github.com/DataIntelligence2026/FML/blob/main/theoretical/project/federated_iid.ipynb). Each client scored the same test rows. We then averaged those predictions once. We compared giving all clients the same weight with giving larger clients more weight.

| Original presentation: five clients, one seed | Equal F1 | Weighted F1 |
| --- | ---: | ---: |
| IID | 0.714 | 0.714 |
| Unequal client sizes and income shares | 0.684 | 0.716 |

In the [presentation](https://github.com/DataIntelligence2026/FML/blob/main/theoretical/project/presentation/slides.md), we reported a central gradient boosting F1 of 0.720. In the unequal split, weighting increased recall from 0.599 to 0.697 and reduced precision from 0.796 to 0.735. We changed client size and income mix together, so we could not measure the effect of each factor separately.

We switched to a small multilayer perceptron (MLP) to train one shared model over several rounds. At the start of each round, we give each client the same model. Each client trains on its own rows and returns its updated weights. We average these weights to produce the model for the next round. This gives us one model that can score new rows without asking every client for a prediction. Our approach follows [McMahan et al. (2017)](https://proceedings.mlr.press/v54/mcmahan17a.html). We kept tree merging as a separate option in the app.

## Data and method

We used the original split of [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult), with 32,561 training rows and 16,281 test rows. Income above $50,000 was the positive class. It accounted for 24.1% of the training rows and 23.6% of the test rows. We kept records with unknown values. We removed the census weight and the duplicate education category, added indicators for capital gains and losses, encoded categories, and scaled numeric values. We fitted these steps on the training set before we split it among the clients. This gave us 93 model inputs. We tested all models on the same held-out rows.

| Factor | Settings |
| --- | --- |
| Clients and seeds | 3, 5, and 10 clients. Seeds 42, 43, and 44. |
| IID split | Shuffle the rows and give each client nearly the same number. |
| Other splits | Vary size alone, income mix alone, or both. Size weights range from 1 to 3. To vary income mix, assign positive rows in proportion to the size weight times a factor from 0.55 to 1.65. |
| Model and training | Hidden layers of 64 and 32 units, dropout of 0.20, Adam with a learning rate of 0.001, batches of 256, and 10 rounds. We tested one and two passes through each client’s rows per round. |

We used the same starting weights for all methods with a given seed. We trained the central baseline on all training rows. For the local baseline, we trained one model per client and averaged their test scores. Both baselines made 10 or 20 passes over their training data, to match the total number of passes in the federated settings.

We compared two full training runs for each setting. One gave each client a weight proportional to its row count. The other gave each client the same weight in every round. We also measured what the app calls **Federated MLP simple**: we took the last client updates from the weighted run and averaged them equally. That score uses the weighted model’s training history. We used a cut-off of 0.50 and reported F1, which combines precision and recall for the high-income class.

For context, [UCI’s published results](https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.names) report 84.46% accuracy for C4.5 and 85.90% for NBTree after removing rows with unknown values. Our central MLP reached 81.4% accuracy after 10 passes. We used a different model and kept those rows, so we use the published scores as a reference.

## Results

We tested 72 settings and completed 144 full federated training runs. For one local pass per round, we first averaged over the three client counts for each seed. We then calculated the mean and sample standard deviation across the three seed means.

| Data split | Local MLP | Weighted | Equal in all rounds | Equal at end |
| --- | ---: | ---: | ---: | ---: |
| IID | 0.674 (0.001) | 0.675 (0.001) | 0.675 (0.001) | 0.675 (0.001) |
| Size only | 0.673 (0.001) | 0.677 (0.002) | 0.676 (0.001) | 0.677 (0.002) |
| Income mix only | 0.675 (0.003) | 0.677 (0.001) | 0.677 (0.001) | 0.677 (0.001) |
| Both | 0.674 (0.002) | 0.677 (0.001) | 0.676 (0.001) | 0.677 (0.001) |

Our central MLP scored 0.684 (0.006) after 10 passes and 0.689 (0.003) after 20 passes. The next table gives the mean F1 across the three seeds. Each cell gives the weighted score first and the equal score second.

| Data split | Clients | One local pass | Two local passes |
| --- | ---: | ---: | ---: |
| IID | 3 | 0.677 / 0.677 | 0.683 / 0.683 |
| IID | 5 | 0.677 / 0.677 | 0.680 / 0.680 |
| IID | 10 | 0.672 / 0.672 | 0.677 / 0.677 |
| Size only | 3 | 0.679 / 0.677 | 0.683 / 0.682 |
| Size only | 5 | 0.677 / 0.677 | 0.681 / 0.679 |
| Size only | 10 | 0.674 / 0.672 | 0.678 / 0.677 |
| Income mix only | 3 | 0.680 / 0.680 | 0.682 / 0.682 |
| Income mix only | 5 | 0.680 / 0.680 | 0.679 / 0.679 |
| Income mix only | 10 | 0.672 / 0.672 | 0.678 / 0.678 |
| Both | 3 | 0.681 / 0.679 | 0.683 / 0.683 |
| Both | 5 | 0.676 / 0.676 | 0.680 / 0.680 |
| Both | 10 | 0.673 / 0.673 | 0.679 / 0.678 |

## Discussion and conclusion

We saw a much smaller effect of row weighting in the MLP than in the original boosting experiment. With one local pass, weighting increased mean F1 by 0.11 percentage points when we varied size alone and by 0.09 points when we varied both size and income mix. When clients had almost the same number of rows, the two rules gave each client almost the same influence. When both factors varied, the weighted model scored higher in 13 of 18 matched settings across both pass counts.

We got a higher mean weighted F1 with two local passes in 11 of 12 combinations of client count and data split. This also increased training work. In the combined split with one local pass, the weighted MLP scored 0.677 F1, above the mean local score of 0.674 and below the central score of 0.684. It reached 0.860 recall and 0.558 precision. The model found many high earners, but many of its positive predictions were false. Our training loss gives extra weight to errors on the less common class. The [metric note](https://github.com/DataIntelligence2026/FML/blob/main/theoretical/doc/why-recall-and-f1-are-around-70.md) explains this choice and gives examples from other runs.

We used a single-process simulation. We did not measure network cost, protection of client records, or performance at individual sites. We also fitted preprocessing on all training rows before the split. Three seeds show variation within our setup. As a next step, we would fit preprocessing locally and use validation data to choose the cut-off before we test it on a fresh set.

## Roadmaps and reproducibility

In our frontend roadmap, we planned separate tabs for settings and results, links to select clients, data shares for each client, and model settings. The app uses the selected client IDs and settings to run the experiment. The [root roadmap](https://github.com/DataIntelligence2026/FML/blob/main/ROADMAP.md) covers Part 2: data audit, preprocessing, central, local and federated training, per-bank evaluation, and review for Banks A, B and C. Its XGBoost tree merge and F1 targets are plans for those data sets. We used only Adult in this report.

We used the training code in the [FML repository](https://github.com/DataIntelligence2026/FML/tree/main/theoretical) with Python 3.12.16, PyTorch 2.15.0, and scikit-learn 1.10.0. We used one CPU thread for training. To repeat the bulk run, use `theoretical/project/part1_bulk.py` from the repository root with `--out theoretical/doc/part1-bulk-results.json`. The results file records all scores, client row counts, data identifiers, and software versions.
