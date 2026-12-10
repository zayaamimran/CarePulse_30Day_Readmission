# CarePulse 30-Day Hospital Readmission Prediction

Capital Youth Expo 2026 · Competition 06 · Applied AI/ML Challenge (Main Event)

Binary classification of unplanned 30-day readmission (`readmitted_30d`) for hospital discharges. The metric is **Macro F1**.

## Problem
- **Train:** 9,600 discharges (Q1–Q3), 17.29% readmitted
- **Test:** 2,400 discharges (Q4 winter surge)
- **Features:** 25 tabular columns covering demographics, utilization history, vitals, labs, treatment intensity and discharge logistics
- **Output:** `id`, `readmitted_30d` (0/1)

## Folder Contents
| File | Description |
|---|---|
| `Solution.ipynb` | Reproducible notebook: preprocessing, model comparison, final fit, inference |
| `Submission.csv` | Final predictions (2,400 rows, columns `id`, `readmitted_30d`) |
| `Technical_Report.docx` | Technical summary: validation, features, interpretability, limitations, AI disclosure |
| `problem_statement.pdf` | Official challenge brief |
| `train.csv` / `test.csv` | Official competition data |
| `sample_submission.csv` | Required submission format |

## Approach
1. **Validation:** stratified 80/20 hold-out (`random_state=42`). The final model is refit on all 9,600 rows.
2. **Preprocessing:**
   - Median imputation for the 7 columns with missing values (`days_since_last_discharge`, `hba1c_pct`, `followup_scheduled_days`, `crp_inflammation_mg_l`, `serum_creatinine_mg_dl`, `oxygen_saturation_pct`, `systolic_bp_mmhg`).
   - One-hot encoding of 6 categorical columns, giving 59 features.
   - `StandardScaler` on all features.
3. **Models compared:** Logistic Regression, SVC (RBF), Random Forest, XGBoost, LightGBM, KNN.
4. **Selected model:** LightGBM (defaults).

## Results (hold-out)
| Model | Recall (class 1) | Precision (class 1) | Macro F1 |
|---|---|---|---|
| KNN | 0.06 | 0.46 | 0.50 |
| Random Forest | 0.14 | 0.90 | 0.58 |
| SVC (RBF) | 0.17 | 0.75 | 0.59 |
| Logistic Regression | 0.19 | 0.71 | 0.60 |
| XGBoost | 0.41 | 0.83 | 0.74 |
| **LightGBM** | **0.47** | **0.81** | **0.76** |

Lowering the threshold to about 0.30 raised hold-out Macro F1 to about 0.796. That figure is tuned on the same hold-out set, so it is optimistic. The submission uses the default 0.5 threshold.

**Top permutation-importance drivers:** `length_of_stay_days`, `heart_rate_bpm`, `comorbidity_count`, `body_temp_celsius`, `systolic_bp_mmhg`.

## Submission
`Submission.csv` has 2,400 rows with IDs matching `test.csv`. It contains 2,141 predicted 0s and 259 predicted 1s (about 10.8% positive).

## Reproduce
```bash
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn jupyter
jupyter notebook Solution.ipynb   # run all cells with train.csv and test.csv in the same folder
```
Python 3 with `random_state=42` for the split and Random Forest. Only the official `train.csv` was used for training. No external data and no LLM APIs were used.

## Known Limitations / Next Steps
- Single hold-out split. Switch to stratified 5-fold CV with out-of-fold predictions.
- Add missingness indicator flags before imputing, since the missing labs may be informative.
- Add clinical features: U-shaped vital deviation scores, a premature-discharge flag, pulse pressure and utilization sums.
- Tune the threshold on out-of-fold probabilities (about 0.30).
- Blend LightGBM with XGBoost.
- Fit the encoder and imputation medians on train only. The notebook currently refits them on test, and fits the scaler before the split.
- Check train/test distribution shift (adversarial validation) for the Q4 respiratory surge.

## AI Tool Disclosure
ChatGPT (web interface) was used for library syntax help, deciding which column graphs are necessary and which are not, and data cleaning help. Claude (web interface) was used for report document formatting. Outputs were reviewed and tested by team members.