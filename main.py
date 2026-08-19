"""
=====================================================================
 MINI PROJECT: XAI-Based Loan Approval and Credit Scoring System
 (Explainable AI + Responsible AI)
=====================================================================
 Course   : Explainable AI and Responsible AI (VAC5001)
 Maps to  : CO1, CO2, CO3, CO4, CO5

 This single script covers the full pipeline:
   1. Dataset creation (synthetic, realistic loan-approval data)
   2. Model building (RandomForest credit-scoring classifier)
   3. Model evaluation
   4. Explainable AI (XAI):
        - Feature Importance
        - Partial Dependence Plot (PDP) / ICE
        - SHAP  (global + local explanation)
        - LIME  (local explanation)
   5. Responsible AI (RAI):
        - Fairness auditing across a protected attribute (Gender)
        - Disparate Impact, Demographic Parity, Equal Opportunity
        - Bias mitigation (reweighing) and re-audit

 NOTE ON LIBRARIES
 ------------------
 scikit-learn / pandas / numpy / matplotlib are used directly and
 will always run. SHAP and LIME need extra packages:
     pip install shap lime
 (as recommended in Module 5 of the course, using Google Colab).
 The script auto-detects whether they are installed; if not, it
 skips that block with a clear message instead of crashing, so you
 can still run everything else offline and simply add `pip install
 shap lime` when you move to Colab / your own machine.
=====================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

RNG = np.random.default_rng(42)
OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------
# 1. DATASET CREATION
# ---------------------------------------------------------------
# A synthetic but realistic loan-approval dataset is generated so the
# project is fully self-contained and reproducible (no external
# download needed). "Gender" is kept ONLY as a protected attribute for
# the Responsible-AI fairness audit below -- it is explicitly EXCLUDED
# from the features used to train the model (a core Responsible-AI
# practice), while still being used to check the model's real-world
# outcomes for bias.

N = 6000

age              = RNG.integers(21, 65, N)
gender           = RNG.choice(["Male", "Female"], size=N, p=[0.55, 0.45])
# A realistic (and unfortunately common) income gap is correlated with
# gender here on purpose -- so bias can leak into the model INDIRECTLY
# through a feature that looks perfectly legitimate (income), even
# though gender itself is never used for training. This is exactly the
# kind of hidden proxy bias a Responsible-AI audit is meant to catch.
income_base      = RNG.normal(55000, 18000, N).clip(12000, 200000)
income           = np.where(gender == "Female", income_base * 0.85, income_base)
credit_score     = RNG.normal(650, 80, N).clip(300, 850)
loan_amount      = RNG.normal(150000, 60000, N).clip(5000, 500000)
employment_years = RNG.integers(0, 35, N)
existing_loans   = RNG.integers(0, 5, N)
debt_to_income   = RNG.normal(0.35, 0.12, N).clip(0.01, 0.95)

# True underlying approval logic (fair, based only on financial merit)
score = (
    0.0009 * credit_score
    + 0.000006 * income
    - 0.0000015 * loan_amount
    + 0.02 * employment_years
    - 1.8 * debt_to_income
    - 0.12 * existing_loans
)
prob_approve = 1 / (1 + np.exp(-(score - score.mean()) * 3))

# Inject a small historical bias against "Female" applicants into the
# LABELS ONLY (simulating biased historical decisions in real-world
# credit data) -- the model is trained on these biased labels, so the
# fairness audit later has something real to detect and correct.
bias_penalty = np.where(gender == "Female", 0.12, 0.0)
prob_approve_biased = np.clip(prob_approve - bias_penalty, 0, 1)
loan_approved = (RNG.random(N) < prob_approve_biased).astype(int)

df = pd.DataFrame({
    "age": age,
    "income": income.round(0),
    "credit_score": credit_score.round(0),
    "loan_amount": loan_amount.round(0),
    "employment_years": employment_years,
    "existing_loans": existing_loans,
    "debt_to_income": debt_to_income.round(3),
    "gender": gender,                 # kept aside for fairness audit
    "loan_approved": loan_approved,   # target
})

df.to_csv("loan_dataset.csv", index=False)
print("Dataset created:", df.shape)
print(df.head(), "\n")

# ---------------------------------------------------------------
# 2. MODEL BUILDING (credit-scoring classifier)
# ---------------------------------------------------------------
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)

FEATURES = ["age", "income", "credit_score", "loan_amount",
            "employment_years", "existing_loans", "debt_to_income"]
X = df[FEATURES]
y = df["loan_approved"]
gender_all = df["gender"]

X_train, X_test, y_train, y_test, gtrain, gtest = train_test_split(
    X, y, gender_all, test_size=0.25, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("=== MODEL EVALUATION ===")
print("Accuracy :", round(accuracy_score(y_test, y_pred), 3))
print("Precision:", round(precision_score(y_test, y_pred), 3))
print("Recall   :", round(recall_score(y_test, y_pred), 3))
print("F1-score :", round(f1_score(y_test, y_pred), 3))
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(4.5, 4))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix - Loan Approval Model")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.xticks([0, 1], ["Rejected", "Approved"])
plt.yticks([0, 1], ["Rejected", "Approved"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="black")
plt.colorbar()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 3. EXPLAINABLE AI (XAI)
# ---------------------------------------------------------------

# 3a. Feature Importance (Gini importance from the RandomForest)
importances = model.feature_importances_
order = np.argsort(importances)[::-1]
plt.figure(figsize=(7, 4))
plt.bar(np.array(FEATURES)[order], importances[order], color="#2b6cb0")
plt.xticks(rotation=40, ha="right")
plt.ylabel("Importance")
plt.title("Feature Importance - Loan Approval Model")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/feature_importance.png", dpi=150)
plt.close()
print("\nTop features by importance:")
for f, imp in zip(np.array(FEATURES)[order], importances[order]):
    print(f"  {f:18s}: {imp:.3f}")

# 3b. Permutation Feature Importance (model-agnostic, more robust)
from sklearn.inspection import permutation_importance
perm = permutation_importance(model, X_test, y_test, n_repeats=15, random_state=42)
plt.figure(figsize=(7, 4))
porder = np.argsort(perm.importances_mean)[::-1]
plt.bar(np.array(FEATURES)[porder], perm.importances_mean[porder], color="#805ad5")
plt.xticks(rotation=40, ha="right")
plt.ylabel("Mean decrease in accuracy")
plt.title("Permutation Feature Importance")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/permutation_importance.png", dpi=150)
plt.close()

# 3c. Partial Dependence Plot (PDP) + ICE for the most important feature
from sklearn.inspection import PartialDependenceDisplay
top_feature_idx = FEATURES.index(np.array(FEATURES)[order][0])
fig, ax = plt.subplots(figsize=(6, 4.5))
PartialDependenceDisplay.from_estimator(
    model, X_train, [top_feature_idx], kind="both", ax=ax
)
plt.title(f"PDP + ICE: {FEATURES[top_feature_idx]}")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/pdp_ice.png", dpi=150)
plt.close()

# 3d. SHAP (global + local explanation) -- requires `pip install shap`
try:
    import shap
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    # shap_values for binary RF: list [class0, class1] or array depending on version
    sv = shap_values[1] if isinstance(shap_values, list) else shap_values

    plt.figure()
    shap.summary_plot(sv, X_test, show=False)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/shap_summary.png", dpi=150)
    plt.close()

    # Local explanation for a single applicant (test row 0)
    plt.figure()
    shap.force_plot(explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray))
                     else explainer.expected_value,
                     sv[0], X_test.iloc[0], matplotlib=True, show=False)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/shap_local_instance0.png", dpi=150)
    plt.close()
    print("\nSHAP explanations generated in figures/")
except ImportError:
    print("\n[SHAP not installed here] -> run `pip install shap` (e.g. in Google "
          "Colab) to generate shap_summary.png and the local force-plot. "
          "The code above is complete and will run as-is once installed.")

# 3e. LIME (local explanation) -- requires `pip install lime`
try:
    import lime
    import lime.lime_tabular
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train.values,
        feature_names=FEATURES,
        class_names=["Rejected", "Approved"],
        mode="classification",
    )
    exp = lime_explainer.explain_instance(
        X_test.iloc[0].values, model.predict_proba, num_features=7
    )
    exp.save_to_file(f"{OUT_DIR}/lime_explanation_instance0.html")
    print("LIME explanation saved to figures/lime_explanation_instance0.html")
except ImportError:
    print("[LIME not installed here] -> run `pip install lime` (e.g. in Google "
          "Colab) to generate the local LIME explanation. The code above is "
          "complete and will run as-is once installed.")

# ---------------------------------------------------------------
# 4. RESPONSIBLE AI (RAI) -- FAIRNESS AUDIT
# ---------------------------------------------------------------
# NOTE: "gender" was NOT used as a training feature. We now check
# whether the model's predictions are still unequal across gender
# groups (bias can leak in indirectly through correlated features
# such as income or credit history -- this is exactly why an audit
# on the OUTCOME, not just the inputs, is required).

audit = pd.DataFrame({
    "gender": gtest.values,
    "y_true": y_test.values,
    "y_pred": y_pred,
})

def fairness_report(frame, pred_col="y_pred", label=""):
    rows = []
    for g in frame["gender"].unique():
        sub = frame[frame["gender"] == g]
        approval_rate = sub[pred_col].mean()
        tp = ((sub[pred_col] == 1) & (sub["y_true"] == 1)).sum()
        actual_pos = (sub["y_true"] == 1).sum()
        tpr = tp / actual_pos if actual_pos > 0 else np.nan
        rows.append({"gender": g, "approval_rate": approval_rate, "TPR": tpr, "n": len(sub)})
    rep = pd.DataFrame(rows)
    ar = rep.set_index("gender")["approval_rate"]
    tpr_s = rep.set_index("gender")["TPR"]
    disparate_impact = ar.min() / ar.max()
    demographic_parity_diff = ar.max() - ar.min()
    equal_opportunity_diff = tpr_s.max() - tpr_s.min()
    print(f"\n=== FAIRNESS REPORT {label} ===")
    print(rep.to_string(index=False))
    print(f"Disparate Impact Ratio      : {disparate_impact:.3f}  (fair if >= 0.80, per 80% legal rule of thumb)")
    print(f"Demographic Parity Diff     : {demographic_parity_diff:.3f}  (fair if close to 0)")
    print(f"Equal Opportunity Diff (TPR): {equal_opportunity_diff:.3f}  (fair if close to 0)")
    return rep, disparate_impact, demographic_parity_diff, equal_opportunity_diff

rep_before, di_before, dpd_before, eod_before = fairness_report(audit, label="(Before Mitigation)")

plt.figure(figsize=(5, 4))
plt.bar(rep_before["gender"], rep_before["approval_rate"], color=["#3182ce", "#e53e3e"])
plt.ylabel("Model Approval Rate")
plt.title("Approval Rate by Gender - Before Mitigation")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fairness_before.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 5. BIAS MITIGATION (reweighing the training samples)
# ---------------------------------------------------------------
# Simple, well-known "reweighing" pre-processing technique: give
# training samples from the under-approved group extra weight so the
# model is penalised more for misclassifying them, correcting for the
# historical bias baked into the labels.

group_approve_rate = df.groupby("gender")["loan_approved"].transform("mean")
overall_rate = df["loan_approved"].mean()
df["sample_weight"] = overall_rate / group_approve_rate  # up-weight under-approved group

w_train = df.loc[X_train.index, "sample_weight"]

model_fair = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42)
model_fair.fit(X_train, y_train, sample_weight=w_train)
y_pred_fair = model_fair.predict(X_test)

audit_fair = pd.DataFrame({
    "gender": gtest.values,
    "y_true": y_test.values,
    "y_pred": y_pred_fair,
})
rep_after, di_after, dpd_after, eod_after = fairness_report(audit_fair, label="(After Reweighing Mitigation)")

print("\n=== ACCURACY TRADE-OFF ===")
print("Accuracy before mitigation:", round(accuracy_score(y_test, y_pred), 3))
print("Accuracy after  mitigation:", round(accuracy_score(y_test, y_pred_fair), 3))

plt.figure(figsize=(5, 4))
plt.bar(rep_after["gender"], rep_after["approval_rate"], color=["#3182ce", "#e53e3e"])
plt.ylabel("Model Approval Rate")
plt.title("Approval Rate by Gender - After Reweighing Mitigation")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fairness_after.png", dpi=150)
plt.close()

# Summary comparison chart
labels = ["Disparate Impact\n(closer to 1 = fairer)", "Demographic Parity Diff\n(closer to 0 = fairer)",
          "Equal Opportunity Diff\n(closer to 0 = fairer)"]
before_vals = [di_before, dpd_before, eod_before]
after_vals = [di_after, dpd_after, eod_after]
x = np.arange(len(labels))
plt.figure(figsize=(8, 4.5))
plt.bar(x - 0.18, before_vals, width=0.35, label="Before Mitigation", color="#e53e3e")
plt.bar(x + 0.18, after_vals, width=0.35, label="After Mitigation", color="#38a169")
plt.xticks(x, labels)
plt.legend()
plt.title("Fairness Metrics: Before vs After Bias Mitigation")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fairness_comparison.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 5b. BIAS MITIGATION -- POST-PROCESSING (group-specific thresholds)
# ---------------------------------------------------------------
# Reweighing alone only partially closes the gap here because the bias
# is mediated through a correlated feature (income), not the label
# distribution alone. A second, complementary Responsible-AI technique
# is post-processing: calibrate a separate decision threshold per
# group so both groups reach the same approval rate (demographic
# parity), instead of using one global 0.5 cutoff for everyone.

proba_test = model.predict_proba(X_test)[:, 1]
audit["proba"] = proba_test

target_rate = audit["y_pred"].mean()  # equalize to overall average approval rate
thresholds = {}
y_pred_postproc = np.zeros(len(audit), dtype=int)
for g in audit["gender"].unique():
    mask = (audit["gender"] == g).values
    group_scores = proba_test[mask]
    # pick the threshold that yields the target approval rate for this group
    thresh = np.quantile(group_scores, 1 - target_rate)
    thresholds[g] = thresh
    y_pred_postproc[mask] = (group_scores >= thresh).astype(int)

audit_post = pd.DataFrame({
    "gender": gtest.values,
    "y_true": y_test.values,
    "y_pred": y_pred_postproc,
})
print("\nPer-group thresholds chosen:", {k: round(v, 3) for k, v in thresholds.items()})
rep_post, di_post, dpd_post, eod_post = fairness_report(audit_post, label="(After Post-Processing Threshold Mitigation)")
print("Accuracy after post-processing:", round(accuracy_score(y_test, y_pred_postproc), 3))

plt.figure(figsize=(5, 4))
plt.bar(rep_post["gender"], rep_post["approval_rate"], color=["#3182ce", "#e53e3e"])
plt.ylabel("Model Approval Rate")
plt.title("Approval Rate by Gender - After Post-Processing")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fairness_after_postprocessing.png", dpi=150)
plt.close()

print("\nAll figures saved in the 'figures/' folder.")
print("Project complete.")
