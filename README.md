# Title 1 - Persons with Disabilities (PWD) Welfare Risk Profiling and Assistance Prioritization Using Clustering and Classification with an Interactive Decision Support Dashboard in Rosario, Agusan del Sur

Streamlit dashboard using clustering (K-Means) and classification (Decision Tree, Random Forest, Logistic Regression).
All data are SYNTHETIC (900 rows x 25 columns) - not real LGU records. Output is a screening aid, not an eligibility decision.

Agusan del Sur State University - BS Information Systems - Capstone Project 1.

## Files

| File | What it does |
| --- | --- |
| `README.md` | This file |
| `app.py` | The Streamlit dashboard: six modules (Figures 1 to 6) plus the What-If Planner |
| `common.py` | Shared logic: loading, features, K-Means, models, priority score, exports, what-if planner |
| `generate_data.py` | Creates the synthetic register `pwd_rosario.csv` |
| `pwd_rosario.csv` | Synthetic PWD register (900 records, 25 columns, 2019-2025) |
| `requirements.txt` | Python packages |
| `rules.py` | The study rules: schema, label definitions, score weights, tier cut-offs, suggested actions, intervention costs |
| `selftest.py` | One-command check that everything runs without error |

## Run

```
pip install -r requirements.txt
python selftest.py            # optional: checks for errors
streamlit run app.py
```

To rebuild the data: `python generate_data.py` (optional: `python generate_data.py 1200 7` for records and seed).

## Dashboard modules (Section 8 of the proposal)

| Figure | Tab | What it shows |
| --- | --- | --- |
| Figure 1 | 1 Data Exploration | Record counts by year, barangay, disability type and severity; completeness table; distributions; consistency checks; high-priority label audit and label reconciliation |
| Figure 2 | 2 Data Mining Analysis | Elbow, silhouette and Davies-Bouldin plots; cluster profile table; model comparison with 95% bootstrap intervals; hold-out recall gauge; confusion matrix; feature importance; leakage guard; target-label selector; fairness audit; staff label and review status per profile |
| Figure 3 | 3 Interactive Visualization | Cross-filtered charts (year, barangay, age group, disability type, severity, tier, profile); barangay comparison; drill-down to the pseudonymous list |
| Figure 4 | 4 Interpretation and Insights | Screening-aid banner; plain-language profile cards; notes on model limits |
| Figure 5 | 5 Decision Support | Prioritized action table; area summary; flag counts by threshold; capacity planner; risk heat grid; weekly visit calendar; days-since-last-service countdown |
| Figure 6 | 6 Reporting | PDF summary; CSV priority list; area summary CSV; printable barangay follow-up list |
| Unique feature | 7 What-If Planner | "Why this tier?" explainer, intervention simulator and budget optimizer |

## Unique feature: What-If Planner

Registers and count tables say how many PWDs there are. The What-If Planner answers the budget question the MSWDO actually has:

1. **Why this tier?** Breaks one PWD's priority score into predicted risk, profile need and overdue review, and lists the top factors behind the risk.
2. **Intervention simulator.** Choose how many PWDs receive assistive devices, caregiver support, outreach or an overdue review. It shows the expected unmet-need cases avoided, High-tier movement and cost per case avoided.
3. **Budget optimizer.** Enter a budget and it spends it on whichever action avoids the most expected cases per peso.

Estimates reuse the fitted model, so they show associations in the register, not proven causal effects. Unit costs in `rules.py` are placeholders to replace with MSWDO figures.

## Privacy and limits

- Pseudonymous IDs only; purok and ID appear only in the authorized staff view (sidebar).
- Counts under 5 are shown as `<5`; the CSV export has no purok and no exact age.
- Replace the placeholder barangay names in `rules.py` (`BARANGAYS`) with the 11 real barangays.
- To use real data, upload a de-identified CSV with the 25 columns in `pwd_template.csv` (sidebar). Keep real data out of GitHub.
- Streamlit Community Cloud is for the synthetic demo only.
