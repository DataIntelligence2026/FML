---
theme: default
title: Federated Gradient Boosting — IID and Non-IID
info: Research project presentation on federated gradient boosting
colorSchema: light
aspectRatio: 16/9
canvasWidth: 1280
transition: fade
---

<div class="cover">
  <div class="eyebrow">FML · Gruppe 6 · Research project</div>
  <h1>Federated<br><span>gradient boosting</span></h1>
  <p>IID vs non-IID income prediction on UCI Adult</p>
  <div class="cover-rule"></div>
  <div class="cover-foot">Simon Koller · Florian Schmid · Jonas Beer</div>
</div>

<!-- 0:30 · Introduce the research question: how do client sizes and label shares affect simple versus weighted prediction aggregation? -->

---

# Research question and data

<div class="lead">How do client data splits and aggregation weights affect the federated prediction?</div>

<div class="facts">
  <div><strong>32,561</strong><span>training rows</span></div>
  <div><strong>16,281</strong><span>test rows</span></div>
  <div><strong>24.08%</strong><span>income &gt;50K in training</span></div>
</div>

<p class="bodyline">Binary target: annual income <strong>&gt;50K</strong>. We compare a central model with equal-size IID clients and uneven Non-IID clients on the same test set.</p>

<!-- 0:50 · Explain the target and class imbalance. The same official test set is used for the central, IID and non-IID comparisons. -->

---

# Why gradient boosting?

<p class="subhead">Mean F1 · five-fold stratified cross-validation on training data</p>

<div class="bar-chart cv-chart">
  <div class="chart-row"><span>Gradient boosting</span><div class="chart-track"><div class="chart-bar" style="--pct:71.3%"></div></div><strong>0.713</strong></div>
  <div class="chart-row"><span>Logistic regression</span><div class="chart-track"><div class="chart-bar secondary" style="--pct:66.8%"></div></div><strong>0.668</strong></div>
  <div class="chart-row"><span>Majority baseline</span><div class="chart-track"><div class="chart-bar secondary" style="--pct:0%"></div></div><strong>0.000</strong></div>
  <div class="chart-axis"><span>0</span><span>0.5</span><span>1.0</span></div>
</div>

<p class="aside">Gradient boosting also had the highest mean ROC AUC in the candidate comparison: <strong>0.928</strong>.</p>

<!-- 1:00 · The full screening covered seven models; this graph shows representative alternatives. F1 guided the choice because the positive class is less common. -->

---

# Tuning the central baseline

<div class="tuning">
  <div><span>Grid search</span><strong>5-fold CV</strong></div>
  <div><span>Chosen decision threshold</span><strong>0.42</strong></div>
  <div><span>Final test F1</span><strong>0.720</strong></div>
  <div><span>Final test ROC AUC</span><strong>0.927</strong></div>
</div>

<p class="aside">Hyperparameters and threshold come from training-set validation. All three experiments use the same settings.</p>

<!-- 1:00 · Grid search selected learning rate 0.05, 400 iterations, 31 leaf nodes, minimum leaf size 40 and L2 regularization 10. Threshold 0.42 came from out-of-fold training predictions. -->

---

# Two client splits

<div class="experiment">
  <div><strong>5 clients</strong><span>IID: 6,512–6,513 rows · Non-IID: 3,256–9,769 rows</span></div>
  <div><strong>1 round</strong><span>Each client fits its own histogram gradient boosting model</span></div>
  <div><strong>2 splits</strong><span>IID: seeded shuffle · Non-IID: unequal sizes and income-label shares</span></div>
</div>

<p class="aside">Both runs use the same 93-column feature layout, model parameters and decision threshold.</p>

<!-- 1:10 · The IID run uses nearly equal client sizes. The Non-IID run changes both client size and label share, making aggregation weights consequential. Both runs use one Flower round and no local hyperparameter tuning. -->

---

# IID vs non-IID label distribution

<p class="subhead">Share of client rows with income &gt;50K</p>

<div class="distribution-pair">
  <div class="distribution-panel">
    <h2>IID · seeded shuffle</h2>
    <div class="chart-row"><span>Client 0</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar secondary" style="--pct:40.6%"></div></div><strong>24.4%</strong></div>
    <div class="chart-row"><span>Client 1</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar secondary" style="--pct:40.8%"></div></div><strong>24.5%</strong></div>
    <div class="chart-row"><span>Client 2</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar secondary" style="--pct:38.3%"></div></div><strong>23.0%</strong></div>
    <div class="chart-row"><span>Client 3</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar secondary" style="--pct:40.6%"></div></div><strong>24.4%</strong></div>
    <div class="chart-row"><span>Client 4</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar secondary" style="--pct:40.3%"></div></div><strong>24.2%</strong></div>
    <div class="chart-axis"><span>0%</span><span>30%</span><span>60%</span></div>
  </div>
  <div class="distribution-panel">
    <h2>Non-IID · size and label skew</h2>
    <div class="chart-row"><span>Client 0</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar warning" style="--pct:8.0%"></div></div><strong>4.8%</strong></div>
    <div class="chart-row"><span>Client 1</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar warning" style="--pct:16.0%"></div></div><strong>9.6%</strong></div>
    <div class="chart-row"><span>Client 2</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar warning" style="--pct:24.1%"></div></div><strong>14.4%</strong></div>
    <div class="chart-row"><span>Client 3</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar warning" style="--pct:40.1%"></div></div><strong>24.1%</strong></div>
    <div class="chart-row"><span>Client 4</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar warning" style="--pct:73.6%"></div></div><strong>44.2%</strong></div>
    <div class="chart-axis"><span>0%</span><span>30%</span><span>60%</span></div>
  </div>
</div>

<p class="aside">Dashed line: overall training rate of <strong>24.1%</strong>. Non-IID client sizes range from 3,256 to 9,769 rows.</p>

<!-- 1:15 · The IID clients remain close to the overall 24.1% positive rate. The Non-IID clients range from 4.8% to 44.2%, and their row counts differ. Both size and label share vary between runs. -->

---

# Simple vs weighted aggregation

<div class="experiment">
  <div><strong>Simple</strong><span>Every client's prediction counts equally.</span></div>
  <div><strong>Weighted</strong><span>Clients with more training rows have more influence.</span></div>
  <div><strong>In this run</strong><span>Non-IID clients differ in size, and the methods produce different F1 scores.</span></div>
</div>

<!-- 0:55 · The server combines client predictions. Simple averaging treats clients equally; weighted averaging uses the number of training rows per client. Unequal Non-IID client sizes make these choices meaningfully different. -->

---

# Weighting lifted Non-IID F1 from 0.684 to 0.716

<p class="subhead">F1 below central GBM (0.720) · smaller is better</p>

<div class="bar-chart gap-chart">
  <div class="chart-row"><span>IID simple</span><div class="chart-track"><div class="chart-bar secondary" style="--pct:15.9%"></div></div><strong>−0.006</strong></div>
  <div class="chart-row"><span>IID weighted</span><div class="chart-track"><div class="chart-bar" style="--pct:15.9%"></div></div><strong>−0.006</strong></div>
  <div class="chart-row"><span>Non-IID simple</span><div class="chart-track"><div class="chart-bar warning" style="--pct:90.5%"></div></div><strong>−0.036</strong></div>
  <div class="chart-row"><span>Non-IID weighted</span><div class="chart-track"><div class="chart-bar" style="--pct:10.6%"></div></div><strong>−0.004</strong></div>
  <div class="chart-axis"><span>0</span><span>0.02</span><span>0.04</span></div>
</div>

<p class="aside">IID stays at <strong>0.714</strong> with either method. The Non-IID split changes both client size and label share; its F1 gap cannot be attributed to label skew alone.</p>

<!-- 1:30 · The same five Non-IID client models yield F1 0.684 with equal weighting and 0.716 when weighted by training rows. IID is 0.714 with both methods. This compares aggregation within each split; the IID versus Non-IID comparison combines different client sizes and label shares. -->

---

# Problems and challenges

<div class="challenges">
  <div><strong>Metric trade-off</strong><span>Non-IID weighting raises recall from 0.599 to 0.697 while precision falls from 0.796 to 0.735.</span></div>
  <div><strong>Limited evidence</strong><span>Client size and label share both change; one seed and one round provide no uncertainty estimate.</span></div>
  <div><strong>Privacy scope</strong><span>Preprocessing is fitted before partitioning; clients score a shared test matrix. This is not an end-to-end privacy test.</span></div>
</div>

<!-- 1:20 · Mention the additional evaluation caveat if time permits: model_evaluation.py also displays an initial test-set model comparison before the training-only CV choice. For a strict final estimate, keep a separate untouched holdout after model selection. -->

---

# Takeaways · Q&A

<div class="takeaways">
  <p><strong>Gradient boosting was selected by training-set CV</strong> and tuned to a 0.42 decision threshold.</p>
  <p><strong>Weighted aggregation raised Non-IID F1 from 0.684 to 0.716</strong>; the central model scored 0.720.</p>
  <p><strong>Next test:</strong> vary client sizes and label shares separately across multiple seeds.</p>
</div>

<!-- 0:30 · Summarize the result and the most important limitation. Invite questions. Total talk time: 10:00; Q&A: 5:00. -->
