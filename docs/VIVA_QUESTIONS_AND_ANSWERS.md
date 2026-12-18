# Viva Questions & Answers — Cyberattack Detection Using Deep Autoencoder

### 1. Why use a Deep Autoencoder instead of a supervised classifier (e.g., Random Forest or XGBoost)?
**Answer:** Supervised classifiers can only recognize attack patterns present in labeled training data and often fail on novel or zero-day attacks. An autoencoder trained solely on normal traffic (`label == 0`) models the manifold of benign network behavior and flags any flow with unusually high reconstruction error as a potential anomaly, without needing labels for every possible attack family.

### 2. Why did you train the Autoencoder exclusively on `label == 0` (Normal) traffic?
**Answer:** If attack rows (`label == 1`) were included during autoencoder training, the network would learn to compress and reconstruct attack patterns with low error, defeating reconstruction-error-based anomaly detection.

### 3. How did you prevent data leakage in this project?
**Answer:** Four strict controls were enforced:
1. Excluded `id`, `attack_cat`, and `label` from model input features (`42` features retained).
2. Split `Normal` training rows (`56,000`) into `X_train_normal` (`44,800`) and `X_val_normal` (`11,200`), and fit `SimpleImputer`, `log1p`, `MinMaxScaler`, and `OneHotEncoder` **only** on `X_train_normal`.
3. Calibrated all thresholds (`percentile_95`, `percentile_99`, `f1_optimal`) strictly on training-derived validation splits (`X_val_normal` and `X_val_mixed`), never touching `UNSW_NB15_testing-set.csv`.
4. Kept `UNSW_NB15_testing-set.csv` untouched as a pure hold-out evaluation set and additionally evaluated a deduplicated, non-overlapping subset (`52,829` rows).

### 4. Why did `OneHotEncoder` learn only 25 categorical columns instead of 155?
**Answer:** In `UNSW_NB15_training-set.csv`, `proto` has `133` unique values overall, but `126` of those protocols appear **only in attack rows**. Normal training traffic (`X_train_normal`) uses only `7` protocols, `10` services, and `8` states (`25` one-hot features + `39` numeric = `64` total features). Fitting strictly on `X_train_normal` avoids leaking attack-only protocol identities into the feature schema.

### 5. What happens when the testing set or uploaded CSV contains unseen categories like `state='ACC'` or `state='CLO'`?
**Answer:** `OneHotEncoder(handle_unknown="ignore")` encodes unseen categories into an all-zero vector instead of raising an exception. This prevents inference failures on test-only states (`ACC`, `CLO`) or attack-only protocols.

### 6. Why did you use `MinMaxScaler(clip=False)` and a `linear` output layer instead of `clip=True` and `sigmoid`?
**Answer:** Normal training features scale cleanly into `[0.0, 1.0]`, matching one-hot categorical columns. However, attacks frequently exhibit extreme byte counts or rates well above normal maximums. Using `clip=False` and a `linear` output layer ensures those out-of-range attack values are preserved (`> 1.0`) rather than clipped back into `[0, 1]`, producing strong MSE spikes.

### 7. Why is the training loss (`0.003858`) higher than the validation loss (`0.001575`)?
**Answer:** `Dropout(0.10)` and `L2` regularization are active during training forward passes, intentionally corrupting hidden representations (`10%` dropped activations) and raising training MSE. During validation inference, Dropout is disabled, yielding cleaner reconstructions and lower `val_loss`.

### 8. Why do `ROC-AUC` (`0.9074 -> 0.8121`) and `PR-AUC` (`0.9291 -> 0.7232`) drop on the deduplicated, non-overlapping test subset?
**Answer:** Removing `29,503` duplicate/overlapping rows eliminated `26,335` attack rows versus only `3,168` normal rows. Specifically, `Generic` attacks—which have very high reconstruction error (mean MSE `0.02417`) and `98%–99%` recall—dropped from `18,871` rows to `3,381` (`-82.1%`). Evaluating the unique subset removes metric inflation caused by heavily repeated `Generic` flows while Normal FPR stays almost unchanged (`8.31%` vs `7.78%` at `p95`).

### 9. Compare the three calibrated thresholds (`percentile_95`, `percentile_99`, `f1_optimal`). Which would you deploy in a real SOC?
**Answer:**
- `f1_optimal` (`0.001623`) achieves highest recall (`87.16%`) and F1 (`0.8299` full) because it was tuned on `X_val_mixed` (`68.1%` attacks), but triggers `28.04%` false positives on normal traffic.
- `percentile_95` (`0.004027`) balances precision (`91.58%`), recall (`73.74%`), and accuracy (`81.81%`) with `8.31%` FPR.
- `percentile_99` (`0.009476`) gives `97.48%` precision and only `2.00%` FPR, making it ideal when SOC alert fatigue must be minimized, though recall drops to `63.12%`.

### 10. Why does the model struggle on `Shellcode` (`4.23%` recall at `p95`)?
**Answer:** `Shellcode` flows in UNSW-NB15 have a mean reconstruction MSE (`0.00180`) nearly identical to `Normal` traffic (`0.00179`), meaning their packet/byte/TTL statistics overlap heavily with legitimate connections. Without payload inspection or supervised signatures, a purely unsupervised normal-traffic autoencoder cannot cleanly separate such stealthy flows.

### 11. How does the dashboard perform feature-level attribution for a single record?
**Answer:** `NetworkTrafficPreprocessor.get_original_feature_mapping()` maps each of the `64` encoded dimensions back to its `42` original UNSW-NB15 feature names. For any flow, the squared reconstruction error `(x - x_hat)^2` is averaged across each original feature's column(s), ranking the top features driving the high anomaly score (e.g., `ct_dst_sport_ltm`, `ct_state_ttl`, `sttl`, `service`, `rate`).

### 12. Does a "Potential Anomaly" prediction prove a cyberattack occurred?
**Answer:** No. High reconstruction error only indicates statistical deviation from the normal training distribution. Legitimate but rare protocols, misconfigured services, or bursty traffic can also trigger high MSE, so alerts require SOC analyst triage and contextual correlation.
