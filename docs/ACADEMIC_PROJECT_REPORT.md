# Academic Project Report: Cyberattack Detection Using Deep Autoencoder

## 1. Abstract

Modern enterprise networks face rapidly evolving cyberattacks that frequently bypass traditional signature-based intrusion detection systems (IDS). This project implements an end-to-end **network anomaly detection system** using a **symmetric Deep Autoencoder** evaluated on the **UNSW-NB15** benchmark dataset. Unlike supervised classifiers that require labeled examples of every attack family, the autoencoder is trained exclusively on **normal network traffic (`label == 0`)** to learn a compressed latent representation of benign network behavior. During inference, records deviating from learned normal manifolds exhibit elevated reconstruction Mean Squared Error (MSE), enabling zero-day-style anomaly flagging alongside per-feature reconstruction attribution.

To ensure methodological rigor and eliminate common ML evaluation pitfalls, the pipeline enforces strict isolation between training, validation, and testing splits, fits all numerical scalers and categorical encoders solely on normal training records (`44,800` flows -> `64` processed features), and calibrates three threshold strategies (`percentile_95`, `percentile_99`, and `f1_optimal`) strictly on training-derived validation splits. On the complete official UNSW-NB15 hold-out testing set (`82,332` records), the model achieves **ROC-AUC = 0.9074** and **PR-AUC = 0.9291** (`F1 = 0.8299` under `f1_optimal`; `Accuracy = 0.8181`, `Precision = 0.9158`, `FPR = 8.31%` under `percentile_95`). Evaluating on a strictly **deduplicated and non-overlapping test subset (`52,829` unique records)** yields **ROC-AUC = 0.8121** and **PR-AUC = 0.7232**, transparently demonstrating the impact of repeated `Generic` attack flows in the official benchmark. An interactive Streamlit SOC dashboard operationalizes offline CSV scoring, threshold comparison, per-attack inspection, and feature-level explainability.

---

## 2. Introduction & Problem Statement

### 2.1 Background
Signature-based IDS tools excel at matching known attack patterns but fail against polymorphic exploits, novel payloads, and previously unseen attack variants. Anomaly-based intrusion detection addresses this gap by modeling legitimate baseline traffic and flagging statistically significant deviations.

### 2.2 Objectives
1. Construct a leakage-free preprocessing and splitting pipeline for the UNSW-NB15 dataset.
2. Design and train a symmetric Deep Autoencoder solely on normal network traffic (`label == 0`).
3. Calibrate and compare unsupervised percentile thresholds (`95th`, `99th`) and a validation-derived `f1_optimal` threshold without ever touching the hold-out test set.
4. Evaluate performance comprehensively across the complete official test set, a deduplicated non-overlapping subset, and all 10 `attack_cat` classes.
5. Deploy a responsive, analyst-friendly Streamlit Security Operations Center (SOC) dashboard supporting offline CSV batch scoring and single-record feature error attribution.

---

## 3. Dataset Analysis & Data Leakage Controls

### 3.1 UNSW-NB15 Composition
Both raw CSV files in `data/raw/` contain `45` columns (`id`, `3` categorical features, `39` numeric flow/connection features, `attack_cat`, and binary `label`):

| Split | Total Rows | Normal (`0`) | Attack (`1`) | Attack Categories |
| :--- | :---: | :---: | :---: | :--- |
| `UNSW_NB15_training-set.csv` | `175,341` | `56,000` (`31.94%`) | `119,341` (`68.06%`) | Generic (`40,000`), Exploits (`33,393`), Fuzzers (`18,184`), DoS (`12,264`), Reconnaissance (`10,491`), Analysis (`2,000`), Backdoor (`1,746`), Shellcode (`1,133`), Worms (`130`) |
| `UNSW_NB15_testing-set.csv` | `82,332` | `37,000` (`44.94%`) | `45,332` (`55.06%`) | Generic (`18,871`), Exploits (`11,132`), Fuzzers (`6,062`), DoS (`4,089`), Reconnaissance (`3,496`), Analysis (`677`), Backdoor (`583`), Shellcode (`378`), Worms (`44`) |

### 3.2 Identified Leakage Risks & Mitigations
1. **Identifier & Label Leakage:** `id` is a sequential row index (`1..N`) and `attack_cat` encodes `label`. Both `id`, `attack_cat`, and `label` are excluded from model features (`42` raw input features retained).
2. **Attack Contamination:** The training CSV contains `68.06%` attack rows. Only `label == 0` rows (`56,000`) are used to build `X_train_normal` (`80%` = `44,800`) and `X_val_normal` (`20%` = `11,200`).
3. **Categorical & Scaling Fit Leakage:** Across the full training CSV, `proto` has `133` categories and `service` has `13`, yet normal training traffic contains only `7` protocols and `10` services (`126` protocols and `3` services—`dhcp`, `irc`, `ssl`—appear exclusively in attacks). Furthermore, `state` values `ACC` and `CLO` exist only in the testing CSV. Fitting `OneHotEncoder(handle_unknown="ignore")` and `MinMaxScaler` strictly on `X_train_normal` yields `64` clean features (`39` numeric + `7` `proto` + `10` `service` + `8` `state`) without leaking attack categories or crashing on unseen test states.
4. **Threshold Selection Leakage:** Percentile thresholds (`p95`, `p99`) are computed on `X_val_normal`, and `f1_optimal` is calibrated on `X_val_mixed` (`11,200` `val_normal` + `23,869` `attack_cat`-stratified training attacks = `35,069` training-derived validation rows). `UNSW_NB15_testing-set.csv` is never used for fitting, early stopping, or threshold tuning.
5. **Cross-Split Overlap & Duplication:** Computing `dedup_non_overlap_mask` over the `42` input features + `label` removes `29,503` duplicate/overlapping test rows (`28,380` within-test duplicates plus cross-split overlap), leaving `52,829` unique non-overlapping test records (`33,832` Normal, `18,997` Attack).

---

## 4. System Architecture & Methodology

![System & Deep Autoencoder Architecture](diagrams/architecture_diagram.png)

![Leakage-Free Workflow](diagrams/workflow_diagram.png)

### 4.1 Preprocessing Pipeline (`src/preprocessing.py`)
- **Numeric Features (`39`):** `SimpleImputer(strategy="median")` $\rightarrow$ `log1p_non_negative` (`np.log1p(np.clip(x, 0, None))`) $\rightarrow$ `MinMaxScaler(clip=False)`. Using `clip=False` ensures normal training flows map into `[0.0, 1.0]` while extreme out-of-distribution attack spikes remain `> 1.0`, preserving high reconstruction error.
- **Categorical Features (`3`):** `SimpleImputer(strategy="most_frequent")` $\rightarrow$ `OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)`.
- **Feature Attribution Mapping:** `get_original_feature_mapping()` maps every transformed column index (`0..63`) back to its original UNSW-NB15 feature name (`42` features) for per-feature MSE aggregation.

### 4.2 Deep Autoencoder Architecture (`src/model.py`)
- **Topology:** `Input(64) -> Dense(48, ReLU, L2=1e-5) + BN + Dropout(0.10) -> Dense(24, ReLU, L2=1e-5) + BN + Dropout(0.10) -> Bottleneck Dense(12, ReLU, L2=1e-5) -> Dense(24, ReLU, L2=1e-5) + BN + Dropout(0.10) -> Dense(48, ReLU, L2=1e-5) + BN + Dropout(0.10) -> Output Dense(64, Linear)`.
- **Parameter Count:** `9,820` parameters (`5.33×` bottleneck compression ratio).
- **Training Configuration (`src/train.py`):** Adam (`lr=1e-3`), MSE reconstruction loss, batch size `256`, max `80` epochs, `EarlyStopping(patience=8, restore_best_weights=True)`, `ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-6)`, fixed global seed `42`.
- **Training Outcome:** Completed `80` epochs in `91.13 s` (best checkpoint restored from epoch `79`: `best_val_loss = 0.001570`, pure `val_mse = 0.001449`; final epoch `loss = 0.003858`, `val_loss = 0.001575`).

---

## 5. Experimental Results & Analysis

### 5.1 Validation Threshold Calibration (`X_val_normal` & `X_val_mixed`)
- Validation ranking metrics: **ROC-AUC = `0.8957`**, **PR-AUC = `0.9547`**.
- Validation mean MSE: Normal = `0.001449` vs Attack = `0.014724` (**~10.2× separation**).

| Threshold Strategy | MSE Threshold | Val Precision | Val Recall | Val F1 | Val Accuracy | Val Normal FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `percentile_95` | `0.004027` | `0.9685` | `0.7203` | `0.8261` | `0.7937` | `0.0500` |
| `percentile_99` | `0.009476` | `0.9925` | `0.6190` | `0.7625` | `0.7375` | `0.0100` |
| `f1_optimal` | `0.001623` | `0.8877` | `0.8427` | `0.8646` | `0.8204` | `0.2272` |

### 5.2 Hold-Out Test Performance (`UNSW_NB15_testing-set.csv`)

#### Complete Official Test Set (`82,332` rows: `37,000` Normal, `45,332` Attack; ROC-AUC = `0.9074`, PR-AUC = `0.9291`)

| Threshold | Accuracy | Precision | Recall | F1 | FPR | FNR | TN / FP / FN / TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `percentile_95` (`0.004027`) | `0.8181` | `0.9158` | `0.7374` | `0.8170` | `0.0831` | `0.2626` | `33,925 / 3,075 / 11,903 / 33,429` |
| `percentile_99` (`0.009476`) | `0.7880` | `0.9748` | `0.6312` | `0.7662` | `0.0200` | `0.3688` | `36,260 / 740 / 16,718 / 28,614` |
| `f1_optimal` (`0.001623`) | `0.8033` | `0.7921` | `0.8716` | `0.8299` | `0.2804` | `0.1284` | `26,627 / 10,373 / 5,821 / 39,511` |

#### Deduplicated & Non-Overlapping Test Subset (`52,829` rows: `33,832` Normal, `18,997` Attack; ROC-AUC = `0.8121`, PR-AUC = `0.7232`)

| Threshold | Accuracy | Precision | Recall | F1 | FPR | FNR | TN / FP / FN / TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `percentile_95` (`0.004027`) | `0.7537` | `0.7660` | `0.4537` | `0.5699` | `0.0778` | `0.5463` | `31,199 / 2,633 / 10,378 / 8,619` |
| `percentile_99` (`0.009476`) | `0.7136` | `0.8808` | `0.2354` | `0.3715` | `0.0179` | `0.7646` | `33,227 / 605 / 14,525 / 4,472` |
| `f1_optimal` (`0.001623`) | `0.7225` | `0.5943` | `0.7195` | `0.6509` | `0.2758` | `0.2805` | `24,502 / 9,330 / 5,329 / 13,668` |

### 5.3 Impact of Duplicates & Overlap
Deduplication removed `29,503` rows (`3,168` Normal vs `26,335` Attack). Notably, `Generic` dropped from `18,871` to `3,381` (`-82.1%`). Since `Generic` has high reconstruction error (mean MSE `0.02417`) and dominates the complete test attack share (`41.6%`), its heavy duplication boosts full-test metrics relative to unique flows. Normal FPR remains stable (`8.31%` vs `7.78%` at `p95`), confirming consistent normal modeling.

### 5.4 Per-Attack Detection & Feature Attribution
- **Strong Detection (Complete Test):** `Generic` (`99.47%` under `f1_optimal`, `98.32%` under `p95`), `Analysis` (`98.97%` / `92.17%`), `Backdoor` (`96.40%` / `92.45%`), `DoS` (`94.25%` / `83.49%`), `Exploits` (`91.74%` / `68.05%`), `Worms` (`88.64%` / `36.36%`).
- **Low Detection (Stealthy Attacks):** `Shellcode` (`47.62%` under `f1_optimal`, `4.23%` under `p95`, `0.53%` under `p99`; mean MSE `0.00180` vs Normal `0.00179`), `Fuzzers` (`52.82%` / `33.44%`), and `Reconnaissance` (`57.81%` / `18.99%`).
- **Top Discriminative Features (Attack vs Normal MSE gap):** `ct_dst_sport_ltm` (`0.0692` vs `0.0015`), `ct_state_ttl` (`0.0458` vs `0.0015`), `sttl` (`0.0374` vs `0.0010`), `service` (`0.0304` vs `0.0004`), and `rate` (`0.0260` vs `0.0017`).

---

## 6. Limitations & Future Enhancements

### 6.1 Current Project Limitations
1. **Offline Batch Scope:** Processes static UNSW-NB15 CSV flow records rather than live packet streams (PCAP/Zeek/NetFlow ingestion).
2. **Reconstruction Overlap on Stealthy Attacks:** Low-volume, protocol-compliant attacks (`Shellcode`, parts of `Fuzzers` and `Reconnaissance`) mimic normal single-flow statistics and yield low reconstruction errors.
3. **High FPR Under `f1_optimal`:** Because `X_val_mixed` has `68.1%` attack prevalence, `f1_optimal` (`0.001623`) produces `28.04%` FPR on normal test flows; deployment in alert-sensitive SOCs requires `percentile_95` (`8.31%` FPR) or `percentile_99` (`2.00%` FPR).
4. **No Temporal Sequence Modeling:** Individual flow records are scored independently without modeling multi-flow session chains or sliding time windows.
5. **Anomaly Flagging vs. Attribution Proof:** Statistical anomaly scores cannot distinguish novel benign applications from true cyberattacks without human analyst verification.

### 6.2 Future Enhancements
1. **Variational / Contractive / Denoising Autoencoders & Hybrid Ensembles:** Combine unsupervised autoencoder scores with supervised multi-class classifiers or Isolation Forest / Deep SVDD for stealthy `Shellcode` and `Reconnaissance` detection.
2. **Sequence & Graph Models:** Extend to LSTM/Transformer autoencoders or Graph Neural Networks over `(src_ip, dst_ip, port)` time windows.
3. **Real-Time Streaming Integration:** Integrate with Zeek/Suricata flow exporters and Kafka for near-real-time SOC alerting, paired with periodic normal-baseline recalibration to mitigate concept drift.
4. **Cost-Sensitive Thresholding:** Calibrate thresholds under realistic operational base rates (e.g., `<1–5%` attack prevalence) rather than balanced benchmark ratios.

---

## 7. Conclusion

This project delivers a reproducible, leakage-free Deep Autoencoder intrusion detection pipeline and interactive SOC dashboard for UNSW-NB15. By strictly isolating preprocessing, training, and threshold calibration from the hold-out test set—and transparently reporting both complete and deduplicated/non-overlapping test performance alongside per-attack weaknesses—the system provides a realistic academic and engineering foundation for anomaly-based network defense.
