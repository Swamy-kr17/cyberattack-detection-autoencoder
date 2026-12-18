# Cyberattack Detection Using Deep Autoencoder

An end-to-end, leakage-safe network anomaly detection system trained on normal traffic from the **UNSW-NB15** dataset using a symmetric **Deep Autoencoder** (TensorFlow/Keras) and deployed through a **Streamlit SOC Dashboard**.

---

## Key Highlights

- **Unsupervised / Semi-Supervised Anomaly Modeling:** Trained exclusively on normal network traffic (`label == 0`) so attacks and previously unseen behaviors produce elevated reconstruction Mean Squared Error (MSE).
- **Strict Anti-Leakage Architecture:**
  - Excludes `id`, `attack_cat`, and `label` from model features (`42` raw inputs: `39` numeric, `3` categorical).
  - Fits `log1p`, `MinMaxScaler(clip=False)`, and `OneHotEncoder(handle_unknown="ignore")` strictly on `X_train_normal` (`44,800` records -> `64` processed features).
  - Calibrates both percentile (`p95`, `p99`) and `f1_optimal` thresholds strictly on training-derived validation splits (`X_val_normal` and `X_val_mixed`), never touching `UNSW_NB15_testing-set.csv`.
- **Honest Dual-Scope Evaluation:** Reports results on both the **Complete Official Test Set (`82,332` rows)** and a **Deduplicated & Non-Overlapping Subset (`52,829` rows)**, alongside per-`attack_cat` recall and feature-level MSE attribution.
- **Interactive SOC Dashboard:** Dark-navy Streamlit application with overview metrics, hold-out performance curves, attack category breakdowns, offline CSV upload & prediction download, and single-record feature error inspection.

---

## Project Structure

```text
cyberattack-detection-autoencoder/
├── requirements.txt
├── README.md
├── app/
│   └── streamlit_app.py                  # Interactive Streamlit SOC dashboard
├── data/
│   └── raw/
│       ├── UNSW_NB15_training-set.csv    # Read-only official training CSV (175,341 rows)
│       └── UNSW_NB15_testing-set.csv     # Read-only official testing CSV (82,332 rows)
├── docs/
│   ├── ACADEMIC_PROJECT_REPORT.md        # Full academic project report
│   ├── VIVA_QUESTIONS_AND_ANSWERS.md     # Viva preparation Q&A
│   ├── Cyberattack_Detection_Autoencoder_Presentation.pptx
│   └── diagrams/
│       ├── architecture_diagram.png
│       └── workflow_diagram.png
├── models/
│   ├── autoencoder.keras                 # Trained symmetric Deep Autoencoder (9,820 params)
│   ├── preprocessor.joblib               # Fitted leakage-safe ColumnTransformer wrapper
│   └── threshold_config.json             # Calibrated validation thresholds & stats
├── outputs/
│   ├── metrics/
│   │   ├── training_history.json
│   │   ├── test_metrics.json
│   │   └── per_attack_metrics.csv
│   └── plots/
│       ├── training_loss.png
│       ├── roc_curve.png
│       ├── precision_recall_curve.png
│       ├── confusion_matrix.png
│       └── error_distribution.png
├── src/
│   ├── __init__.py
│   ├── config.py                         # Paths, random seed, schema lists
│   ├── data_loader.py                    # Schema validation, normal/val/test splits, dedup mask
│   ├── preprocessing.py                  # Normal-only preprocessor & feature index mapping
│   ├── model.py                          # Symmetric Deep Autoencoder & MSE error utilities
│   ├── train.py                          # Training pipeline & validation threshold calibration
│   ├── evaluate.py                       # Hold-out evaluation, per-attack analysis, plots
│   └── predict.py                        # Reusable inference & per-feature error pipeline
└── tests/
    ├── test_preprocessing.py
    ├── test_model_and_training.py
    ├── test_predict_and_evaluate.py
    ├── test_streamlit_app.py
    └── test_end_to_end.py
```

---

## Environment Setup (Windows 11, Python 3.11)

Activate the existing virtual environment and install pinned dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install --timeout 60 --retries 10 -r requirements.txt
```

*(Note: On native Windows with Python 3.11, TensorFlow `2.20.0` runs on CPU. `python-pptx==1.0.2` was additionally installed in `.venv` solely to generate the Phase 6 PowerPoint presentation.)*

---

## Reproducing the Pipeline

1. **Train & Calibrate Thresholds** *(optional; frozen artifacts already exist in `models/`)*:
   ```powershell
   .\.venv\Scripts\python.exe -m src.train
   ```
2. **Run Hold-Out Test Evaluation** *(optional; outputs already exist in `outputs/`)*:
   ```powershell
   .\.venv\Scripts\python.exe -m src.evaluate
   ```
3. **Run All Automated Tests**:
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
4. **Launch the Streamlit SOC Dashboard**:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
   ```

---

## Summary of Results

| Evaluation Scope | Records (Normal / Attack) | ROC-AUC | PR-AUC | `percentile_95` (Acc / F1 / FPR) | `percentile_99` (Acc / F1 / FPR) | `f1_optimal` (Acc / F1 / FPR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Complete Official Test** | `82,332` (`37,000` / `45,332`) | `0.9074` | `0.9291` | `0.8181` / `0.8170` / `0.0831` | `0.7880` / `0.7662` / `0.0200` | `0.8033` / `0.8299` / `0.2804` |
| **Dedup & Non-Overlapping Test** | `52,829` (`33,832` / `18,997`) | `0.8121` | `0.7232` | `0.7537` / `0.5699` / `0.0778` | `0.7136` / `0.3715` / `0.0179` | `0.7225` / `0.6509` / `0.2758` |

---

## Limitations & Scope Notice

- **Offline CSV Analysis:** The system analyzes offline UNSW-NB15-formatted flow CSV files and does not perform live packet capture or inline intrusion prevention.
- **Statistical Anomaly vs. Malicious Proof:** Elevated reconstruction error flags a flow as a *Potential Anomaly*; it does not prove malicious intent and requires SOC analyst verification.
- **Stealthy Attack Overlap:** Attack classes whose flow statistics closely resemble normal traffic (notably `Shellcode` at `4.23%` recall under `percentile_95`, and subsets of `Fuzzers` and `Reconnaissance`) exhibit lower detection rates without supervised signatures or temporal flow context.
