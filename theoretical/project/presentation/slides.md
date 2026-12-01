---
theme: default
title: Federated Gradient Boosting on UCI Adult
info: Research project presentation on federated gradient boosting
colorSchema: light
aspectRatio: 16/9
canvasWidth: 1280
transition: fade
---

<div class="cover">
  <div class="eyebrow">FML · Research project</div>
  <h1>Federated<br><span>gradient boosting</span></h1>
  <p>Income prediction on the UCI Adult dataset</p>
  <div class="cover-rule"></div>
  <div class="cover-foot">3 December 2026 · On-site</div>
</div>

<!-- 0:30 · Introduce the research question: how close can five local models get to one central model? -->

---

# Research question and data

<div class="lead">Can an average of local models approach a centrally trained gradient boosting model?</div>

<div class="facts">
  <div><strong>32,561</strong><span>training rows</span></div>
  <div><strong>16,281</strong><span>test rows</span></div>
  <div><strong>24.08%</strong><span>income &gt;50K in training</span></div>
</div>

<p class="bodyline">Binary target: annual income <strong>&gt;50K</strong>. The official test split is used for the final comparison.</p>

<!-- 0:50 · Explain the target and the class imbalance. The positive class is the minority, so accuracy alone is insufficient. -->

---

# Why gradient boosting?

<p class="subhead">Five-fold stratified cross-validation on the training set</p>

| Candidate | Mean F1 | Mean ROC AUC |
|:--|--:|--:|
| Gradient boosting | **0.713** | **0.928** |
| Logistic regression | 0.668 | 0.910 |
| Majority-class baseline | 0.000 | 0.500 |

<p class="aside">Gradient boosting leads the candidate models on both measures shown here. F1 matters because the positive class is less common.</p>

<!-- 1:00 · The full screening covered seven models. Show representative alternatives and explain why F1 guided the choice. The table reports training-only CV results. -->

---

# Tuning the central baseline

<div class="tuning">
  <div><span>Grid search</span><strong>5-fold CV</strong></div>
  <div><span>Chosen decision threshold</span><strong>0.42</strong></div>
  <div><span>Final test F1</span><strong>0.720</strong></div>
  <div><span>Final test ROC AUC</span><strong>0.927</strong></div>
</div>

<p class="aside">Hyperparameters and threshold come from training-set validation. The same settings are used in the federated comparison.</p>

<!-- 1:00 · Grid search selected learning rate 0.05, 400 iterations, 31 leaf nodes, minimum leaf size 40 and L2 regularization 10. Threshold 0.42 came from out-of-fold training predictions. -->

---

# Federated experiment

<div class="experiment">
  <div><strong>5 clients</strong><span>Seeded random partition; 6,512 rows each, with 6,513 for the last client</span></div>
  <div><strong>1 round</strong><span>Each client fits its own histogram gradient boosting model</span></div>
  <div><strong>93 features</strong><span>Shared feature engineering and one-hot column layout</span></div>
</div>

<p class="aside">Equal client weights and a seeded shuffle produce an approximately IID split.</p>

<!-- 1:10 · Clarify the actual run: equal client shares, one Flower simulation round, local tuning disabled. The notebook text mentions unequal shares as an option, but the executed configuration uses equal weights. -->

---

# What the server aggregates

<div class="aggregation">
  <div><span>Each client</span><strong>predicts probabilities</strong><small>on the same test feature matrix</small></div>
  <div><span>Flower FedAvg</span><strong>takes a weighted mean</strong><small>using each client's training row count</small></div>
  <div><span>Final decision</span><strong>uses threshold 0.42</strong><small>for the income &gt;50K class</small></div>
</div>

<p class="aside">This averages predictions, <strong>not tree parameters</strong>. It is a federated prediction ensemble in this simulation.</p>

<!-- 1:15 · Explain why conventional parameter FedAvg is unsuitable for independent tree ensembles. Here Flower aggregates arrays of predicted probabilities weighted by sample counts. -->

---

# Central versus federated

| Metric | Central GBM | Federated average |
|:--|--:|--:|
| Accuracy | 0.868 | 0.864 |
| Precision | 0.722 | 0.711 |
| Recall | 0.718 | 0.716 |
| **F1** | **0.720** | **0.714** |
| ROC AUC | 0.927 | 0.924 |

<p class="aside">Same test set and decision threshold. The federated F1 is lower by about <strong>0.006</strong> in this run.</p>

<!-- 1:30 · Compare F1 first, then ROC AUC. The gap is small in this single approximately IID run. Do not claim statistical equivalence or a privacy guarantee. -->

---

# What the result supports

<div class="hero-metric"><strong>0.714</strong><span>federated F1 after one round</span></div>

<div class="interpretation">
  <p>The prediction average comes close to the central model's <strong>0.720 F1</strong>.</p>
  <p>This finding is limited to <strong>one seeded, approximately IID partition</strong> with five almost equally sized clients.</p>
</div>

<!-- 0:55 · State the result without extrapolating to non-IID clients, other client counts, or repeated runs. -->

---

# Problems and challenges

<div class="challenges">
  <div><strong>Unequal classes</strong><span>Only 24.08% of training labels are &gt;50K. We used F1 and ROC AUC alongside accuracy.</span></div>
  <div><strong>Simulation scope</strong><span>One round and one approximately IID split cannot show robustness under non-IID data or repeated runs.</span></div>
  <div><strong>Privacy claim</strong><span>Preprocessing is fitted before partitioning, and clients score a shared test matrix. This setup does not establish end-to-end privacy.</span></div>
</div>

<!-- 1:20 · Mention the additional evaluation caveat if time permits: model_evaluation.py also displays an initial test-set model comparison before the training-only CV choice. For a strict final estimate, keep a separate untouched holdout after model selection. -->

---

# Takeaways · Q&A

<div class="takeaways">
  <p><strong>Gradient boosting was selected by training-set CV</strong> and tuned to a 0.42 decision threshold.</p>
  <p><strong>Federated prediction averaging reached 0.714 F1</strong>, compared with 0.720 for the central model.</p>
  <p><strong>Next test:</strong> repeat the experiment with non-IID client data and multiple seeds.</p>
</div>

<!-- 0:30 · Summarize the result and the most important limitation. Invite questions. Total talk time: 10:00; Q&A: 5:00. -->
