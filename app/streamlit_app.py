"""Streamlit SOC dashboard for Cyberattack Detection Using Deep Autoencoder."""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for _path in (str(APP_DIR), str(PROJECT_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from components import (  # noqa: E402
    build_attack_flag_rate_chart,
    build_batch_mse_chart,
    build_category_distribution_chart,
    build_confusion_matrix_chart,
    build_error_stats_comparison_chart,
    build_record_attribution_chart,
    build_threshold_comparison_chart,
    build_top_features_chart,
    build_training_loss_chart,
    classify_anomaly_severity,
    render_architecture_diagram,
    render_framed_plot,
    render_header_banner,
    render_kpi_grid,
    render_operational_disclaimer,
    render_panel_title,
    render_section_header,
    render_sidebar_brand,
    render_sidebar_threshold_card,
    render_verdict_banner,
    safe_dataframe,
    safe_plotly_chart,
)
from src.config import (  # noqa: E402
    FEATURE_COLS,
    METRICS_DIR,
    MODEL_PATH,
    PLOTS_DIR,
    PREPROCESSOR_PATH,
    TEST_CSV_PATH,
    THRESHOLD_CONFIG_PATH,
)
from src.predict import InferenceArtifacts, load_artifacts, predict_records  # noqa: E402

TRAINING_HISTORY_PATH = METRICS_DIR / "training_history.json"
TEST_METRICS_PATH = METRICS_DIR / "test_metrics.json"
PER_ATTACK_METRICS_PATH = METRICS_DIR / "per_attack_metrics.csv"
STYLES_PATH = APP_DIR / "styles.css"

SCOPE_LABELS = {
    "complete_official_test": "Complete Official Test Set (82,332 records)",
    "dedup_non_overlapping_test": "Deduplicated & Non-Overlapping Subset (52,829 records)",
}

SCOPE_SHORT_LABELS = {
    "complete_official_test": "Complete Test (82,332)",
    "dedup_non_overlapping_test": "Dedup Non-Overlap (52,829)",
}

THRESHOLD_LABELS = {
    "f1_optimal": "F1-Optimal (Validation Mixed)",
    "percentile_95": "95th Percentile (Validation Normal)",
    "percentile_99": "99th Percentile (Validation Normal)",
}


def inject_soc_styles() -> None:
    """Load and apply external dark-navy cybersecurity SOC CSS theme."""
    if STYLES_PATH.is_file():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    else:
        st.warning(
            f"SOC stylesheet not found at `{STYLES_PATH.name}`. "
            "Place styles.css in the same directory as streamlit_app.py."
        )


@st.cache_resource(show_spinner=False)
def get_cached_artifacts() -> InferenceArtifacts:
    """Load frozen model, preprocessor, and calibrated threshold config once."""
    return load_artifacts(
        model_path=MODEL_PATH,
        preprocessor_path=PREPROCESSOR_PATH,
        threshold_config_path=THRESHOLD_CONFIG_PATH,
    )


@st.cache_data(show_spinner=False)
def load_saved_reports() -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    """Load saved training history, hold-out test metrics, and per-attack CSV."""
    history = json.loads(TRAINING_HISTORY_PATH.read_text(encoding="utf-8"))
    test_metrics = json.loads(TEST_METRICS_PATH.read_text(encoding="utf-8"))
    per_attack = pd.read_csv(PER_ATTACK_METRICS_PATH)
    return history, test_metrics, per_attack


def load_sample_test_rows(n_rows: int = 25) -> pd.DataFrame:
    """Load a small read-only sample slice of the raw test CSV for demo inspection."""
    df_full_head = pd.read_csv(TEST_CSV_PATH, nrows=500)
    normal_rows = df_full_head[df_full_head["label"] == 0].head(n_rows // 2)
    attack_rows = df_full_head[df_full_head["label"] == 1].head(n_rows - len(normal_rows))
    sample = pd.concat([normal_rows, attack_rows], axis=0).reset_index(drop=True)
    return sample


def validate_and_score_dataframe(
    df: pd.DataFrame,
    artifacts: InferenceArtifacts,
    threshold_name: str,
) -> dict[str, Any]:
    """Run safe inference on an uploaded or sampled DataFrame without exposing tracebacks."""
    if df.empty:
        raise ValueError("The uploaded CSV contains 0 rows.")

    missing_cols = [col for col in FEATURE_COLS if col not in df.columns]
    if missing_cols:
        preview = ", ".join(missing_cols[:8])
        suffix = f" (+{len(missing_cols) - 8} more)" if len(missing_cols) > 8 else ""
        raise ValueError(
            f"Missing {len(missing_cols)} required UNSW-NB15 feature column(s): {preview}{suffix}."
        )

    result = predict_records(
        df=df,
        artifacts=artifacts,
        threshold_name=threshold_name,
        include_feature_errors=True,
    )
    output_df = df.copy()
    output_df["anomaly_score_mse"] = result["reconstruction_errors"]
    output_df["prediction"] = np.where(
        result["predictions"] == 1, "Potential Anomaly", "Normal"
    )
    output_df["threshold_used"] = result["threshold_value"]
    output_df["threshold_strategy"] = result["threshold_name"]

    result["scored_df"] = output_df
    return result


def render_overview_section(
    history: dict[str, Any],
    test_metrics: dict[str, Any],
    artifacts: InferenceArtifacts,
) -> None:
    """Section 1: Project overview, dataset statistics, and model architecture."""
    del artifacts  # Preserved in signature for backward compatibility
    render_section_header(
        kicker="01 // SYSTEM TELEMETRY",
        title="System Overview & Architecture",
        subtitle=(
            "Semi-supervised Deep Autoencoder trained exclusively on normal UNSW-NB15 network flows "
            "(label == 0). Elevated reconstruction MSE signals statistical deviation from baseline traffic."
        ),
    )

    render_operational_disclaimer()

    dup_summary = test_metrics["duplicate_and_overlap_summary"]
    render_kpi_grid(
        [
            {
                "label": "Train / Val Normal",
                "value": "44,800 / 11,200",
                "subtitle": "80% / 20% normal-only split",
                "tone": "success",
                "badge": "BASELINE",
            },
            {
                "label": "Hold-Out Test Set",
                "value": f"{dup_summary['complete_test_rows']:,}",
                "subtitle": f"{dup_summary['dedup_non_overlap_test_rows']:,} dedup & non-overlapping",
                "tone": "info",
                "badge": "FROZEN",
            },
            {
                "label": "Processed Input Dim",
                "value": f"{history['input_dim']} features",
                "subtitle": "From 42 raw UNSW-NB15 attributes",
                "tone": "indigo",
            },
            {
                "label": "Autoencoder Params",
                "value": f"{history['architecture']['total_params']:,}",
                "subtitle": f"Best epoch {history['best_epoch']} / {history['epochs_completed']}",
                "tone": "info",
            },
        ],
        columns=4,
    )

    left, right = st.columns([1.08, 1.12], gap="large")
    with left:
        render_panel_title("Dataset & Leakage-Safe Pipeline Summary")
        summary_df = pd.DataFrame(
            [
                {
                    "Partition": "Official Train CSV (Total)",
                    "Records": "175,341",
                    "Role": "56,000 Normal + 119,341 Attack",
                },
                {
                    "Partition": "Train Normal (80%)",
                    "Records": "44,800",
                    "Role": "Fit preprocessor & train autoencoder",
                },
                {
                    "Partition": "Val Normal (20%)",
                    "Records": "11,200",
                    "Role": "EarlyStopping & p95/p99 calibration",
                },
                {
                    "Partition": "Val Mixed (Train-Derived)",
                    "Records": "35,069",
                    "Role": "F1-optimal threshold calibration",
                },
                {
                    "Partition": "Official Test CSV (Complete)",
                    "Records": f"{dup_summary['complete_test_rows']:,}",
                    "Role": "Frozen hold-out evaluation",
                },
                {
                    "Partition": "Dedup & Non-Overlap Test",
                    "Records": f"{dup_summary['dedup_non_overlap_test_rows']:,}",
                    "Role": "Leakage- & duplicate-free test",
                },
            ]
        )
        safe_dataframe(summary_df, hide_index=True)

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        render_panel_title("Symmetric Deep Autoencoder Topology")
        render_architecture_diagram(history)

    with right:
        render_panel_title("Training & Validation Reconstruction Loss")
        loss_fig = build_training_loss_chart(history)
        if loss_fig is not None:
            safe_plotly_chart(loss_fig, key="overview_loss_plotly")
            with st.expander("View Saved Training Loss Plot Artifact", expanded=False):
                render_framed_plot(
                    PLOTS_DIR / "training_loss.png",
                    "Training loss plot artifact is unavailable.",
                )
        else:
            render_framed_plot(
                PLOTS_DIR / "training_loss.png",
                "Training loss plot artifact is unavailable.",
            )


def render_performance_section(
    test_metrics: dict[str, Any],
    selected_scope: str,
    selected_threshold: str,
) -> None:
    """Section 2: Hold-out test metrics, confusion matrix, ROC, and PR curves."""
    scope_data = test_metrics[selected_scope]
    t_metrics = scope_data["thresholds"][selected_threshold]
    cm = t_metrics["confusion_matrix"]

    render_section_header(
        kicker="02 // EVALUATION BENCHMARK",
        title="Hold-Out Test Performance",
        subtitle=(
            f"Evaluating {SCOPE_LABELS[selected_scope]} with frozen threshold "
            f"{selected_threshold} = {t_metrics['threshold']:.6f} (calibrated strictly on validation splits)."
        ),
    )

    render_kpi_grid(
        [
            {"label": "Accuracy", "value": f"{t_metrics['accuracy']:.4f}", "tone": "info"},
            {"label": "Precision", "value": f"{t_metrics['precision']:.4f}", "tone": "indigo"},
            {"label": "Recall", "value": f"{t_metrics['recall']:.4f}", "tone": "success"},
            {"label": "F1-Score", "value": f"{t_metrics['f1']:.4f}", "tone": "info", "badge": "PRIMARY"},
            {
                "label": "ROC-AUC / PR-AUC",
                "value": f"{scope_data['roc_auc']:.4f} / {scope_data['pr_auc']:.4f}",
                "subtitle": "Threshold-independent",
                "tone": "indigo",
            },
        ],
        columns=5,
    )

    fpr_tone = "warning" if t_metrics["false_positive_rate"] >= 0.05 else "success"
    fnr_tone = "danger" if t_metrics["false_negative_rate"] >= 0.15 else "warning"
    render_kpi_grid(
        [
            {
                "label": "False Positive Rate",
                "value": f"{t_metrics['false_positive_rate']:.4f}",
                "subtitle": "Normal flows flagged",
                "tone": fpr_tone,
            },
            {
                "label": "False Negative Rate",
                "value": f"{t_metrics['false_negative_rate']:.4f}",
                "subtitle": "Missed attack flows",
                "tone": fnr_tone,
            },
            {
                "label": "True Positives / False Negatives",
                "value": f"{cm['tp']:,} / {cm['fn']:,}",
                "subtitle": "Attack class outcomes",
                "tone": "info",
            },
            {
                "label": "True Negatives / False Positives",
                "value": f"{cm['tn']:,} / {cm['fp']:,}",
                "subtitle": "Normal class outcomes",
                "tone": "neutral",
            },
        ],
        columns=4,
    )

    comp_rows = []
    for name in ("percentile_95", "percentile_99", "f1_optimal"):
        m = scope_data["thresholds"][name]
        comp_rows.append(
            {
                "Strategy": name,
                "Threshold (MSE)": round(m["threshold"], 6),
                "Accuracy": round(m["accuracy"], 4),
                "Precision": round(m["precision"], 4),
                "Recall": round(m["recall"], 4),
                "F1-Score": round(m["f1"], 4),
                "FPR": round(m["false_positive_rate"], 4),
                "FNR": round(m["false_negative_rate"], 4),
            }
        )
    comp_df = pd.DataFrame(comp_rows)

    viz_left, viz_right = st.columns([1.0, 1.2], gap="large")
    with viz_left:
        render_panel_title(f"Confusion Matrix — {selected_threshold}")
        cm_fig = build_confusion_matrix_chart(cm, selected_threshold)
        safe_plotly_chart(cm_fig, key="perf_cm_plotly")
    with viz_right:
        render_panel_title("Calibrated Threshold Strategy Comparison")
        comp_fig = build_threshold_comparison_chart(comp_df)
        safe_plotly_chart(comp_fig, key="perf_threshold_comp_plotly")

    render_panel_title("Calibrated Threshold Summary Table")
    safe_dataframe(comp_df, hide_index=True)

    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
    render_panel_title("ROC Curve & Precision-Recall Curve")
    p_col1, p_col2 = st.columns(2, gap="large")
    with p_col1:
        render_framed_plot(
            PLOTS_DIR / "roc_curve.png",
            "ROC curve plot artifact is unavailable.",
            caption=f"Hold-Out ROC Curve (AUC = {scope_data['roc_auc']:.4f})",
        )
    with p_col2:
        render_framed_plot(
            PLOTS_DIR / "precision_recall_curve.png",
            "Precision-Recall curve plot artifact is unavailable.",
            caption=f"Hold-Out Precision-Recall Curve (PR-AUC = {scope_data['pr_auc']:.4f})",
        )

    with st.expander("View Saved Multi-Threshold Confusion Matrix Artifact", expanded=False):
        render_framed_plot(
            PLOTS_DIR / "confusion_matrix.png",
            "Confusion matrix plot artifact is unavailable.",
        )


def render_attack_analysis_section(
    test_metrics: dict[str, Any],
    per_attack_df: pd.DataFrame,
    selected_scope: str,
    selected_threshold: str,
) -> None:
    """Section 3: Per-attack category detection rates, error distributions, and top features."""
    render_section_header(
        kicker="03 // THREAT INTELLIGENCE",
        title="Attack Category & Feature-Level Analysis",
        subtitle=(
            f"Breakdown of detection rates, reconstruction MSE distributions, and discriminative "
            f"features across UNSW-NB15 categories ({SCOPE_SHORT_LABELS[selected_scope]})."
        ),
    )

    filtered = per_attack_df[
        (per_attack_df["dataset_scope"] == selected_scope)
        & (per_attack_df["threshold_name"] == selected_threshold)
    ].copy()
    filtered["detection_pct"] = filtered["attack_flag_rate"] * 100.0
    filtered["role"] = np.where(filtered["true_label"] == 1, "Attack", "Normal (FPR)")

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        render_panel_title("Category Record Distribution")
        dist_fig = build_category_distribution_chart(filtered)
        safe_plotly_chart(dist_fig, key="attack_dist_plotly")

    with col_right:
        render_panel_title(f"Attack Flag Rate (%) — {selected_threshold}")
        rate_fig = build_attack_flag_rate_chart(filtered, selected_threshold)
        safe_plotly_chart(rate_fig, key="attack_rate_plotly")

    render_panel_title("Per-Category Detection & Reconstruction MSE Table")
    display_table = filtered[
        [
            "attack_cat",
            "role",
            "count",
            "detected_as_attack",
            "detection_pct",
            "mean_mse",
            "median_mse",
            "p95_mse",
        ]
    ].rename(columns={"detection_pct": "flag_rate_pct"})
    safe_dataframe(display_table, hide_index=True)

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    err_col, feat_col = st.columns(2, gap="large")
    with err_col:
        render_panel_title("Normal vs Attack Reconstruction Errors")
        scope_data = test_metrics[selected_scope]
        n_stats = scope_data["normal_error_stats"]
        a_stats = scope_data["attack_error_stats"]

        render_kpi_grid(
            [
                {
                    "label": "Normal Mean / P95 MSE",
                    "value": f"{n_stats['mean']:.6f}",
                    "subtitle": f"Median {n_stats['median']:.6f} • P95 {n_stats['p95']:.6f}",
                    "tone": "success",
                },
                {
                    "label": "Attack Mean / P95 MSE",
                    "value": f"{a_stats['mean']:.6f}",
                    "subtitle": f"Median {a_stats['median']:.6f} • P95 {a_stats['p95']:.6f}",
                    "tone": "danger",
                },
            ],
            columns=2,
        )

        stats_fig = build_error_stats_comparison_chart(n_stats, a_stats)
        safe_plotly_chart(stats_fig, key="attack_err_stats_plotly")

        render_framed_plot(
            PLOTS_DIR / "error_distribution.png",
            "Reconstruction error distribution plot artifact is unavailable.",
        )

    with feat_col:
        render_panel_title("Most Influential Reconstructed Features (Test Set)")
        top_feats = pd.DataFrame(test_metrics["top_discriminative_features"])
        feat_fig = build_top_features_chart(top_feats)
        safe_plotly_chart(feat_fig, key="attack_top_feats_plotly")
        safe_dataframe(top_feats, hide_index=True, height=255)


def render_csv_upload_section(
    artifacts: InferenceArtifacts,
    selected_threshold: str,
) -> pd.DataFrame | None:
    """Section 4: CSV upload, schema validation, inference, and downloadable predictions."""
    render_section_header(
        kicker="04 // BATCH FLOW INFERENCE",
        title="CSV Upload & Batch Anomaly Detection",
        subtitle=(
            "Upload a CSV containing UNSW-NB15 network flow records (all 42 input features required; "
            "id, attack_cat, and label are ignored if present)."
        ),
    )

    col_up, col_demo = st.columns([2.2, 1.0], gap="large")
    with col_up:
        uploaded_file = st.file_uploader(
            "Upload Network Traffic CSV",
            type=["csv"],
            key="csv_uploader",
        )
    with col_demo:
        st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
        use_sample = st.checkbox(
            "Load 25 sample test flows for demo",
            value=False,
            key="use_sample_flows",
        )
        st.caption("Loads a balanced read-only slice from the hold-out test CSV.")

    input_df: pd.DataFrame | None = None
    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
        except Exception:
            st.error(
                "Unable to parse the uploaded file as a valid UTF-8 CSV. "
                "Please check the file encoding and delimiter formatting."
            )
            return None
    elif use_sample:
        try:
            input_df = load_sample_test_rows(25)
        except Exception:
            st.error("Sample flow dataset is currently unavailable.")
            return None

    if input_df is None:
        st.info("Upload a CSV file or enable the 25-row sample demo above to run inference.")
        return None

    try:
        pred_result = validate_and_score_dataframe(
            input_df, artifacts=artifacts, threshold_name=selected_threshold
        )
    except (ValueError, TypeError, KeyError) as exc:
        st.error(f"Input validation failed: {exc}")
        return None
    except Exception:
        st.error(
            "An unexpected error occurred while scoring the uploaded records. "
            "Please verify numeric column values and CSV formatting."
        )
        return None

    scored_df: pd.DataFrame = pred_result["scored_df"]
    st.session_state["latest_scored_df"] = scored_df
    st.session_state["latest_feature_errors_df"] = pred_result["feature_errors_df"]
    st.session_state["latest_threshold_value"] = pred_result["threshold_value"]
    st.session_state["latest_threshold_name"] = pred_result["threshold_name"]

    total_n = len(scored_df)
    anomaly_n = int((pred_result["predictions"] == 1).sum())
    normal_n = total_n - anomaly_n
    anomaly_pct = (anomaly_n / total_n) * 100.0
    mean_err = float(np.mean(pred_result["reconstruction_errors"]))
    thr_val = float(pred_result["threshold_value"])

    anom_tone = "danger" if anomaly_pct >= 25.0 else ("warning" if anomaly_n > 0 else "success")
    render_kpi_grid(
        [
            {
                "label": "Records Scored",
                "value": f"{total_n:,}",
                "subtitle": "Validated flow records",
                "tone": "info",
            },
            {
                "label": "Normal Flows",
                "value": f"{normal_n:,}",
                "subtitle": f"{(normal_n / total_n) * 100:.1f}% of batch",
                "tone": "success",
            },
            {
                "label": "Potential Anomalies",
                "value": f"{anomaly_n:,} ({anomaly_pct:.1f}%)",
                "subtitle": f"Exceeding MSE {thr_val:.6f}",
                "tone": anom_tone,
                "badge": "ALERT" if anomaly_n > 0 else "CLEAR",
            },
            {
                "label": "Mean Anomaly MSE",
                "value": f"{mean_err:.6f}",
                "subtitle": f"Max MSE {float(np.max(pred_result['reconstruction_errors'])):.6f}",
                "tone": "indigo",
            },
        ],
        columns=4,
    )

    render_panel_title("Batch Reconstruction MSE vs. Active Threshold")
    batch_fig = build_batch_mse_chart(
        scored_df,
        threshold_value=thr_val,
        threshold_name=str(pred_result["threshold_name"]),
    )
    safe_plotly_chart(batch_fig, key="batch_mse_plotly")

    # Build display-only view with severity tier without altering exported scored_df schema
    view_df = scored_df.copy()
    view_df["severity"] = [
        classify_anomaly_severity(float(s), thr_val, str(p))["level"]
        for s, p in zip(view_df["anomaly_score_mse"], view_df["prediction"])
    ]

    filter_col, sort_col = st.columns([1.2, 1.0])
    with filter_col:
        status_filter = st.radio(
            "Filter Flow Table",
            options=["All Flows", "Potential Anomalies Only", "Normal Flows Only"],
            horizontal=True,
            key="batch_table_filter",
        )
    with sort_col:
        sort_by_mse = st.checkbox(
            "Sort by highest Reconstruction MSE",
            value=False,
            key="batch_sort_mse",
        )

    if status_filter == "Potential Anomalies Only":
        view_df = view_df[view_df["prediction"] == "Potential Anomaly"]
    elif status_filter == "Normal Flows Only":
        view_df = view_df[view_df["prediction"] == "Normal"]

    if sort_by_mse:
        view_df = view_df.sort_values("anomaly_score_mse", ascending=False)

    display_cols = [
        c
        for c in (
            "id",
            "proto",
            "service",
            "state",
            "dur",
            "sbytes",
            "dbytes",
            "anomaly_score_mse",
            "prediction",
            "severity",
        )
        if c in view_df.columns
    ]
    render_panel_title(f"Scored Flow Telemetry ({len(view_df):,} shown)")
    safe_dataframe(view_df[display_cols], height=340)

    csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Prediction Results (CSV)",
        data=csv_bytes,
        file_name="unsw_nb15_anomaly_predictions.csv",
        mime="text/csv",
    )
    return scored_df


def render_single_record_section() -> None:
    """Section 5: Inspect one network flow and its highest reconstruction-error features."""
    render_section_header(
        kicker="05 // FORENSIC DRILL-DOWN",
        title="Single Record Inspection & Feature Attribution",
        subtitle=(
            "Inspect an individual scored flow record, compare its reconstruction MSE against "
            "the calibrated threshold, and identify the top contributing features."
        ),
    )

    scored_df: pd.DataFrame | None = st.session_state.get("latest_scored_df")
    feat_err_df: pd.DataFrame | None = st.session_state.get("latest_feature_errors_df")

    if scored_df is None or feat_err_df is None or scored_df.empty:
        st.info(
            "Score a CSV or enable the sample flows in Section 4 first to inspect individual records."
        )
        return

    anomalies_only = st.checkbox(
        "Show Potential Anomalies only in record selector",
        value=False,
        key="inspect_anomalies_only",
    )
    if anomalies_only:
        row_options = [
            i
            for i in range(len(scored_df))
            if str(scored_df.iloc[i]["prediction"]) == "Potential Anomaly"
        ]
        if not row_options:
            st.info("No Potential Anomalies were detected in the current batch.")
            return
    else:
        row_options = list(range(len(scored_df)))

    if (
        "single_record_idx" in st.session_state
        and st.session_state["single_record_idx"] not in row_options
    ):
        st.session_state["single_record_idx"] = row_options[0]

    selected_idx = st.selectbox(
        "Select Record Index to Inspect",
        options=row_options,
        format_func=lambda i: (
            f"Row {i} — {scored_df.iloc[i]['prediction']} "
            f"(MSE={scored_df.iloc[i]['anomaly_score_mse']:.6f})"
        ),
        key="single_record_idx",
    )

    row = scored_df.iloc[selected_idx]
    score = float(row["anomaly_score_mse"])
    thr = float(st.session_state["latest_threshold_value"])
    thr_name = str(st.session_state["latest_threshold_name"])
    verdict = str(row["prediction"])

    severity = render_verdict_banner(
        record_idx=selected_idx,
        verdict=verdict,
        score=score,
        threshold=thr,
        threshold_name=thr_name,
    )

    ratio = score / max(thr, 1e-12)
    proto_str = str(row["proto"]) if "proto" in row else "N/A"
    service_str = str(row["service"]) if "service" in row else "N/A"
    state_str = str(row["state"]) if "state" in row else "N/A"
    render_kpi_grid(
        [
            {"label": "Reconstruction MSE", "value": f"{score:.6f}", "tone": severity["tone"]},
            {"label": "Active Threshold", "value": f"{thr:.6f}", "subtitle": thr_name, "tone": "info"},
            {
                "label": "Threshold Ratio",
                "value": f"{ratio:.2f}x",
                "subtitle": f"Severity: {severity['level']}",
                "tone": severity["tone"],
            },
            {
                "label": "Flow Signature",
                "value": f"{proto_str.upper()} / {state_str}",
                "subtitle": f"Service: {service_str}",
                "tone": "neutral",
            },
        ],
        columns=4,
    )

    row_feat_errs = feat_err_df.iloc[selected_idx].sort_values(ascending=False)
    top_k = row_feat_errs.head(12).reset_index()
    top_k.columns = ["feature", "reconstruction_mse"]
    top_k["raw_value"] = [str(row[f]) for f in top_k["feature"]]

    col_chart, col_table = st.columns([1.25, 1.0], gap="large")
    with col_chart:
        render_panel_title("Top 12 Highest Reconstruction-Error Features")
        bar_fig = build_record_attribution_chart(top_k)
        safe_plotly_chart(bar_fig, key="single_record_attr_plotly")

    with col_table:
        render_panel_title("Raw Feature Values vs. Reconstruction Error")
        safe_dataframe(top_k, hide_index=True, height=380)


def main() -> None:
    """Entrypoint for the Streamlit SOC dashboard."""
    st.set_page_config(
        page_title="Cyberattack Detection Using Deep Autoencoder",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_soc_styles()

    try:
        artifacts = get_cached_artifacts()
        history, test_metrics, per_attack_df = load_saved_reports()
    except Exception:
        st.error(
            "Required model or evaluation artifacts could not be loaded. "
            "Ensure Phases 3 and 4 have generated models/ and outputs/ files."
        )
        return

    with st.sidebar:
        render_sidebar_brand()
        st.markdown('<div class="soc-sidebar-section-label">Evaluation Scope</div>', unsafe_allow_html=True)
        selected_scope = st.selectbox(
            "Evaluation Dataset Scope",
            options=list(SCOPE_LABELS.keys()),
            format_func=lambda k: SCOPE_SHORT_LABELS[k],
            key="eval_scope",
            label_visibility="collapsed",
        )
        st.markdown('<div class="soc-sidebar-section-label">Anomaly Threshold</div>', unsafe_allow_html=True)
        selected_threshold = st.selectbox(
            "Calibrated Anomaly Threshold",
            options=list(THRESHOLD_LABELS.keys()),
            format_func=lambda k: THRESHOLD_LABELS[k],
            key="threshold_strategy",
            label_visibility="collapsed",
        )
        active_thr = float(
            artifacts.threshold_config["thresholds"][selected_threshold]["threshold"]
        )
        render_sidebar_threshold_card(
            threshold_name=selected_threshold,
            threshold_label=THRESHOLD_LABELS[selected_threshold],
            threshold_value=active_thr,
            scope_label=SCOPE_LABELS[selected_scope],
        )
        st.markdown(
            '<div class="soc-sidebar-note">'
            "<strong>Calibration Integrity:</strong> All thresholds were calibrated strictly on "
            "training-derived validation splits. Inference does not modify model weights or "
            "threshold settings."
            "</div>",
            unsafe_allow_html=True,
        )

    render_header_banner(
        active_scope_short=SCOPE_SHORT_LABELS[selected_scope],
        active_threshold_name=selected_threshold,
        active_threshold_value=active_thr,
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Overview",
            "Model Performance",
            "Attack Analysis",
            "CSV Upload & Detection",
            "Single Record Inspection",
        ]
    )

    with tab1:
        render_overview_section(history, test_metrics, artifacts)
    with tab2:
        render_performance_section(test_metrics, selected_scope, selected_threshold)
    with tab3:
        render_attack_analysis_section(
            test_metrics, per_attack_df, selected_scope, selected_threshold
        )
    with tab4:
        render_csv_upload_section(artifacts, selected_threshold)
    with tab5:
        render_single_record_section()


if __name__ == "__main__":
    main()