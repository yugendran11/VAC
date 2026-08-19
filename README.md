# XAI-Based Loan Approval and Credit Scoring System
### (Explainable AI + Responsible AI Mini Project)

## How to run in VS Code

1. **Open this folder** in VS Code: `File → Open Folder → LoanXAI_RAI_Project`
2. **Open a terminal** in VS Code: `Terminal → New Terminal`
3. **(Recommended) Create a virtual environment:**
   ```
   python -m venv venv
   venv\Scripts\activate        (Windows)
   source venv/bin/activate     (Mac/Linux)
   ```
4. **Install dependencies:**
   ```
   pip install -r requirements.txt
   ```
5. **Run the project:**
   ```
   python main.py
   ```

That's it — no other setup, no external dataset download. The script generates its own
synthetic-but-realistic loan dataset (`loan_dataset.csv`) on every run.

## What happens when you run it

- Builds a Random Forest loan-approval model
- Prints accuracy / precision / recall / F1 to the terminal
- Saves all charts into a `figures/` folder that gets created automatically:
  - `confusion_matrix.png`
  - `feature_importance.png`
  - `permutation_importance.png`
  - `pdp_ice.png`
  - `shap_summary.png`, `shap_local_instance0.png` *(only if `shap` is installed)*
  - `lime_explanation_instance0.html` *(only if `lime` is installed)*
  - `fairness_before.png`, `fairness_after.png`, `fairness_after_postprocessing.png`, `fairness_comparison.png`
- Runs a full Responsible AI fairness audit (Disparate Impact, Demographic Parity,
  Equal Opportunity) across a protected attribute, then applies two bias-mitigation
  techniques (reweighing + post-processing thresholds) and re-audits.

## Folder contents

```
LoanXAI_RAI_Project/
├── main.py            <- the entire project (single file)
├── requirements.txt
├── README.md
├── loan_dataset.csv   <- created after first run
└── figures/            <- created after first run
```

## Note on SHAP / LIME

`shap` and `lime` sometimes fail to `pip install` on very old Python versions or
restricted networks. If either is missing, `main.py` detects it automatically,
prints a short message, and simply skips that one block — everything else
(model, evaluation, feature importance, PDP/ICE, fairness audit, mitigation)
still runs normally.
