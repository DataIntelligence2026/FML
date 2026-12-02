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
  <div class="eyebrow">FML · Research project</div>
  <h1>Federated<br><span>gradient boosting</span></h1>
  <p>IID vs non-IID income prediction on UCI Adult</p>
  <div class="cover-rule"></div>
  <div class="cover-foot">Simon Koller · Florian Schmid · Jonas Beer</div>
</div>

<!-- 0:30 · Introduce the research question: how does label skew change the gap between local prediction averaging and a central model? -->

---

# Research question and data

<div class="lead">How does the client data split affect a federated prediction average?</div>

<div class="facts">
  <div><strong>32,561</strong><span>training rows</span></div>
  <div><strong>16,281</strong><span>test rows</span></div>
  <div><strong>24.08%</strong><span>income &gt;50K in training</span></div>
</div>

<p class="bodyline">Binary target: annual income <strong>&gt;50K</strong>. We compare a central model with IID and label-skewed client splits on the same test set.</p>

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
  <div><strong>5 clients</strong><span>Nearly equal sizes in both runs: 6,512–6,513 training rows each</span></div>
  <div><strong>1 round</strong><span>Each client fits its own histogram gradient boosting model</span></div>
  <div><strong>2 splits</strong><span>IID: seeded shuffle · Non-IID: deliberately different income-label shares</span></div>
</div>

<p class="aside">Both runs use the same 93-column feature layout, model parameters and decision threshold.</p>

<!-- 1:10 · Client sizes remain nearly equal, so the intended change is label distribution. Both runs use one Flower round and no local hyperparameter tuning. -->

---

# IID vs non-IID label distribution

<p class="subhead">Share of client rows with income &gt;50K · equal client sizes</p>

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
    <h2>Non-IID · label skew</h2>
    <div class="chart-row"><span>Client 0</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar warning" style="--pct:10%"></div></div><strong>6.0%</strong></div>
    <div class="chart-row"><span>Client 1</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar warning" style="--pct:20%"></div></div><strong>12.0%</strong></div>
    <div class="chart-row"><span>Client 2</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar warning" style="--pct:30.1%"></div></div><strong>18.1%</strong></div>
    <div class="chart-row"><span>Client 3</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar warning" style="--pct:50.2%"></div></div><strong>30.1%</strong></div>
    <div class="chart-row"><span>Client 4</span><div class="chart-track"><i class="reference-line"></i><div class="chart-bar warning" style="--pct:90.3%"></div></div><strong>54.2%</strong></div>
    <div class="chart-axis"><span>0%</span><span>30%</span><span>60%</span></div>
  </div>
</div>

<p class="aside">Dashed line: overall training rate of <strong>24.1%</strong>. Both splits have 6,512–6,513 rows per client.</p>

<!-- 1:15 · The IID clients remain close to the overall 24.1% positive rate. The non-IID clients range from 6.0% to 54.2%, with the same client sizes. Only the row allocation changes. -->

---

# Two aggregation methods

<div class="aggregation">
  <div><span>Each client</span><strong>predicts probabilities</strong><small>on the same test feature matrix</small></div>
  <div><span>Simple mean</span><strong>Σ p<sub>k</sub> / K</strong><small>each client contributes equally</small></div>
  <div><span>Weighted mean</span><strong>Σ n<sub>k</sub>p<sub>k</sub> / Σ n<sub>k</sub></strong><small>n<sub>k</sub> = training rows on client k</small></div>
</div>

<p class="aside">Both methods average predictions, <strong>not tree parameters</strong>. The same threshold of 0.42 turns each mean into a class prediction.</p>

<!-- 0:55 · Tree parameters are not averaged. The simple mean assigns every client the same weight. Flower FedAvg uses each client's training row count. -->

---

# Label skew widened the F1 gap

<p class="subhead">F1 below central GBM (0.720) · smaller is better</p>

<div class="bar-chart gap-chart">
  <div class="chart-row"><span>IID average</span><div class="chart-track"><div class="chart-bar" style="--pct:31.7%"></div></div><strong>−0.006</strong></div>
  <div class="chart-row"><span>Non-IID average</span><div class="chart-track"><div class="chart-bar warning" style="--pct:73.1%"></div></div><strong>−0.015</strong></div>
  <div class="chart-axis"><span>0</span><span>0.01</span><span>0.02</span></div>
</div>

<div class="result-line"><span>F1</span><strong>Central 0.720</strong><strong>IID 0.714</strong><strong>Non-IID 0.705</strong></div>
<div class="result-line"><span>ROC AUC</span><strong>Central 0.927</strong><strong>IID 0.924</strong><strong>Non-IID 0.923</strong></div>

<p class="aside">Both federated results come from one seeded run each. The wider gap is an observation for this split, not a general estimate.</p>

<!-- 1:30 · The non-IID F1 gap from central is about 0.015 versus 0.006 for IID. ROC AUC also decreases slightly. Avoid statistical claims from one run. -->

---

# Problems and challenges

<div class="challenges">
  <div><strong>Metric trade-off</strong><span>Non-IID accuracy is higher (0.867 vs 0.864), but recall is lower (0.675 vs 0.716).</span></div>
  <div><strong>Limited runs</strong><span>One seed and one round per split provide no uncertainty estimate or evidence across other skew profiles.</span></div>
  <div><strong>Privacy scope</strong><span>Preprocessing is fitted before partitioning; clients score a shared test matrix. This is not an end-to-end privacy test.</span></div>
</div>

<!-- 1:20 · Mention the additional evaluation caveat if time permits: model_evaluation.py also displays an initial test-set model comparison before the training-only CV choice. For a strict final estimate, keep a separate untouched holdout after model selection. -->

---

# Takeaways · Q&A

<div class="takeaways">
  <p><strong>Gradient boosting was selected by training-set CV</strong> and tuned to a 0.42 decision threshold.</p>
  <p><strong>F1 fell from 0.714 (IID) to 0.705 (Non-IID)</strong> in the label-skewed run; the central model scored 0.720.</p>
  <p><strong>Next test:</strong> repeat both splits with multiple seeds and stronger variations in client data.</p>
</div>

<!-- 0:30 · Summarize the result and the most important limitation. Invite questions. Total talk time: 10:00; Q&A: 5:00. -->
