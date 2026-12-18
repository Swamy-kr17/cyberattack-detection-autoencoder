"""Reusable UI components and Plotly chart builders for the SOC dashboard."""

from __future__ import annotations

import html
import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go  # pyright: ignore[reportMissingImports]
import streamlit as st

# Consistent SOC chart color palette
PLOT_BG = "#0f172a"
PAPER_BG = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(148, 163, 184, 0.14)"
TEXT_PRIMARY = "#f1f5f9"
TEXT_MUTED = "#94a3b8"
COLOR_CYAN = "#38bdf8"
COLOR_INDIGO = "#818cf8"
COLOR_SUCCESS = "#10b981"
COLOR_WARNING = "#f59e0b"
COLOR_HIGH = "#f97316"
COLOR_DANGER = "#ef4444"


def _render_html(markup: str) -> None:
    """Render HTML cleanly in Streamlit without CommonMark blank-line/indent breaks."""
    compact = "".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def _supports_param(fn: Any, param_name: str) -> bool:
    """Return True if a Streamlit callable accepts the given keyword parameter."""
    try:
        return param_name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def safe_plotly_chart(fig: go.Figure, key: str | None = None) -> None:
    """Render a Plotly figure across both older and newer Streamlit versions."""
    kwargs: dict[str, Any] = {"config": {"displaylogo": False, "responsive": True}}
    if key is not None:
        kwargs["key"] = key
    if _supports_param(st.plotly_chart, "width"):
        kwargs["width"] = "stretch"
    else:
        kwargs["use_container_width"] = True
    st.plotly_chart(fig, **kwargs)


def safe_dataframe(
    data: Any,
    hide_index: bool = False,
    height: int | None = None,
    column_config: dict[str, Any] | None = None,
) -> None:
    """Render a DataFrame cleanly across Streamlit versions."""
    kwargs: dict[str, Any] = {"hide_index": hide_index}
    if height is not None:
        kwargs["height"] = height
    if column_config is not None and _supports_param(st.dataframe, "column_config"):
        kwargs["column_config"] = column_config
    if _supports_param(st.dataframe, "width"):
        kwargs["width"] = "stretch"
    else:
        kwargs["use_container_width"] = True
    st.dataframe(data, **kwargs)


def safe_image(path: Path | str, caption: str | None = None) -> None:
    """Render an image cleanly across Streamlit versions."""
    kwargs: dict[str, Any] = {}
    if caption is not None:
        kwargs["caption"] = caption
    if _supports_param(st.image, "width"):
        kwargs["width"] = "stretch"
    else:
        kwargs["use_container_width"] = True
    st.image(str(path), **kwargs)


def classify_anomaly_severity(
    score: float,
    threshold: float,
    prediction: str,
) -> dict[str, str]:
    """Map an anomaly score and threshold ratio to a display-only SOC severity tier.

    Does not alter backend classification or threshold configuration.
    """
    ratio = score / max(threshold, 1e-12)
    if prediction != "Potential Anomaly":
        return {
            "level": "Normal",
            "css_class": "verdict-normal",
            "tone": "success",
            "color": COLOR_SUCCESS,
            "summary": "Within calibrated normal reconstruction envelope",
        }
    if ratio >= 5.0:
        return {
            "level": "Critical",
            "css_class": "verdict-critical",
            "tone": "danger",
            "color": COLOR_DANGER,
            "summary": "Extreme reconstruction deviation (>= 5.0x threshold)",
        }
    if ratio >= 2.0:
        return {
            "level": "High",
            "css_class": "verdict-high",
            "tone": "warning",
            "color": COLOR_HIGH,
            "summary": "Strong reconstruction deviation (2.0x - 5.0x threshold)",
        }
    return {
        "level": "Elevated",
        "css_class": "verdict-elevated",
        "tone": "warning",
        "color": COLOR_WARNING,
        "summary": "Borderline reconstruction deviation (1.0x - 2.0x threshold)",
    }


def _apply_soc_plotly_layout(
    fig: go.Figure,
    height: int = 360,
    x_title: str | None = None,
    y_title: str | None = None,
    show_legend: bool = True,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    """Apply consistent dark-navy SOC typography, gridlines, and hover styling."""
    fig.update_layout(
        autosize=True,
        height=height,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(
            family="Inter, Segoe UI, -apple-system, sans-serif",
            color=TEXT_PRIMARY,
            size=12,
        ),
        margin=margin or dict(l=16, r=18, t=34, b=36),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT_MUTED, size=11),
        ),
        hoverlabel=dict(
            bgcolor="#0b1220",
            bordercolor="#38bdf8",
            font=dict(color=TEXT_PRIMARY, size=12, family="JetBrains Mono, Consolas, monospace"),
        ),
    )
    fig.update_xaxes(
        title_text=x_title,
        title_font=dict(color=TEXT_MUTED, size=11),
        tickfont=dict(color=TEXT_MUTED, size=11),
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        linecolor="#1e2d4a",
        automargin=True,
    )
    fig.update_yaxes(
        title_text=y_title,
        title_font=dict(color=TEXT_MUTED, size=11),
        tickfont=dict(color=TEXT_MUTED, size=11),
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        linecolor="#1e2d4a",
        automargin=True,
    )
    return fig


def render_sidebar_brand() -> None:
    """Render branded SOC Control Plane header in the sidebar."""
    _render_html(
        """
        <div class="soc-sidebar-brand">
            <div class="soc-sidebar-brand-kicker">SOC Control Plane</div>
            <div class="soc-sidebar-brand-title">Deep Autoencoder IDS</div>
            <div class="soc-sidebar-brand-sub">UNSW-NB15 Offline Anomaly Telemetry</div>
        </div>
        """
    )


def render_sidebar_threshold_card(
    threshold_name: str,
    threshold_label: str,
    threshold_value: float,
    scope_label: str,
) -> None:
    """Render the active threshold readout card in the sidebar."""
    _render_html(
        f"""
        <div class="soc-threshold-panel">
            <div class="soc-threshold-label">Active Threshold (MSE)</div>
            <div class="soc-threshold-value">{threshold_value:.6f}</div>
            <div class="soc-threshold-meta">
                <strong>Strategy:</strong> {html.escape(threshold_label)}<br/>
                <strong>Key:</strong> <code>{html.escape(threshold_name)}</code><br/>
                <strong>Scope:</strong> {html.escape(scope_label)}
            </div>
        </div>
        """
    )


def render_header_banner(
    active_scope_short: str,
    active_threshold_name: str,
    active_threshold_value: float,
) -> None:
    """Render the executive SOC dashboard header banner."""
    _render_html(
        f"""
        <div class="soc-banner">
            <div class="soc-banner-top">
                <div class="soc-banner-copy">
                    <div class="soc-banner-kicker">
                        <span class="soc-status-dot"></span>
                        SECURITY OPERATIONS CENTER &bull; OFFLINE FLOW ANALYZER
                    </div>
                    <div class="soc-banner-title">Cyberattack Detection Using Deep Autoencoder</div>
                    <p class="soc-banner-sub">
                        UNSW-NB15 Network Anomaly Detection &bull; Reconstruction MSE Scoring &amp; Feature Error Attribution
                    </p>
                </div>
                <div class="soc-banner-pills">
                    <span class="soc-pill soc-pill-green">MODEL FROZEN</span>
                    <span class="soc-pill soc-pill-cyan">THR: {html.escape(active_threshold_name)} ({active_threshold_value:.6f})</span>
                    <span class="soc-pill">{html.escape(active_scope_short)}</span>
                </div>
            </div>
        </div>
        """
    )


def render_section_header(kicker: str, title: str, subtitle: str | None = None) -> None:
    """Render a consistent SOC section header with optional subtitle."""
    sub_html = f'<p class="soc-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    _render_html(
        f"""
        <div class="soc-section-header">
            <div class="soc-section-header-inner">
                <div class="soc-section-kicker">{html.escape(kicker)}</div>
                <h2 class="soc-section-title">{html.escape(title)}</h2>
                {sub_html}
            </div>
        </div>
        """
    )


def render_panel_title(title: str) -> None:
    """Render a compact chart/table panel heading."""
    _render_html(
        f'<div class="soc-panel-title"><span class="soc-panel-dot"></span>{html.escape(title)}</div>'
    )


def build_metric_card_html(
    label: str,
    value: str,
    subtitle: str | None = None,
    tone: str = "info",
    badge: str | None = None,
) -> str:
    """Build single-line, CommonMark-safe HTML for a styled SOC KPI card."""
    valid_tones = {"info", "indigo", "success", "warning", "danger", "neutral"}
    tone_cls = f"soc-card-{tone if tone in valid_tones else 'info'}"
    badge_html = (
        f'<span class="soc-card-badge">{html.escape(badge)}</span>'
        if badge
        else ""
    )
    sub_html = (
        f'<div class="soc-card-sub">{html.escape(subtitle)}</div>'
        if subtitle
        else '<div class="soc-card-sub soc-card-sub-empty">&nbsp;</div>'
    )
    return (
        f'<div class="soc-card {tone_cls}">'
        f'<div class="soc-card-top">'
        f'<div class="soc-card-label">{html.escape(label)}</div>'
        f"{badge_html}"
        f"</div>"
        f'<div class="soc-card-value">{html.escape(value)}</div>'
        f"{sub_html}"
        f"</div>"
    )


def render_metric_card(
    label: str,
    value: str,
    subtitle: str | None = None,
    tone: str = "info",
    badge: str | None = None,
) -> None:
    """Render a styled SOC metric card.

    Backward-compatible with the original two-argument signature
    `render_metric_card(label, value)`.
    """
    st.markdown(
        build_metric_card_html(
            label=label,
            value=value,
            subtitle=subtitle,
            tone=tone,
            badge=badge,
        ),
        unsafe_allow_html=True,
    )


def render_kpi_grid(cards: list[dict[str, Any]], columns: int = 4) -> None:
    """Render a responsive CSS Grid row of equal-width, equal-height KPI cards."""
    col_count = max(1, min(int(columns), 5))
    cards_html = "".join(
        build_metric_card_html(
            label=str(card["label"]),
            value=str(card["value"]),
            subtitle=card.get("subtitle"),
            tone=str(card.get("tone", "info")),
            badge=card.get("badge"),
        )
        for card in cards
    )
    st.markdown(
        f'<div class="soc-kpi-grid soc-kpi-grid-{col_count}">{cards_html}</div>',
        unsafe_allow_html=True,
    )


def render_operational_disclaimer() -> None:
    """Render the operational scope and anomaly-score interpretation callout."""
    _render_html(
        """
        <div class="soc-disclaimer">
            <strong>Scope &amp; Operational Interpretation:</strong><br/>
            &bull; <strong>Offline CSV Analysis vs. Real-Time Monitoring:</strong> This tool evaluates
            offline flow records in UNSW-NB15 CSV format; it does not sniff live network packets or act as an inline IPS.<br/>
            &bull; <strong>Anomaly Score Disclaimer:</strong> A <em>Potential Anomaly</em> flag indicates statistical
            deviation from learned normal traffic, not confirmed malicious intent. Rare legitimate protocols or bursty flows can trigger alerts and require analyst triage.
        </div>
        """
    )


def render_architecture_diagram(history: dict[str, Any]) -> None:
    """Render a visual symmetric autoencoder topology card from saved training history."""
    arch = history["architecture"]
    input_dim = history["input_dim"]
    hidden_dims = list(arch["hidden_dims"])
    bottleneck = arch["bottleneck_dim"]

    layers: list[tuple[str, bool]] = [(f"In ({input_dim})", False)]
    for dim in hidden_dims:
        layers.append((str(dim), False))
    layers.append((f"Bottleneck ({bottleneck})", True))
    for dim in reversed(hidden_dims):
        layers.append((str(dim), False))
    layers.append((f"Out ({input_dim})", False))

    nodes_html_parts: list[str] = []
    for idx, (label, is_bottleneck) in enumerate(layers):
        cls = "soc-arch-node soc-arch-node-bottleneck" if is_bottleneck else "soc-arch-node"
        nodes_html_parts.append(f'<span class="{cls}">{html.escape(label)}</span>')
        if idx < len(layers) - 1:
            nodes_html_parts.append('<span class="soc-arch-arrow">&rarr;</span>')

    _render_html(
        f"""
        <div class="soc-arch-card">
            <div class="soc-arch-flow">{"".join(nodes_html_parts)}</div>
            <div class="soc-arch-specs">
                <div class="soc-arch-spec-item">
                    <span class="soc-arch-spec-label">Activations &amp; Loss</span>
                    ReLU hidden &bull; Linear output &bull; MSE
                </div>
                <div class="soc-arch-spec-item">
                    <span class="soc-arch-spec-label">Regularization</span>
                    BatchNorm &bull; Dropout {arch['dropout_rate']} &bull; L2 {arch['l2_reg']}
                </div>
                <div class="soc-arch-spec-item">
                    <span class="soc-arch-spec-label">Optimizer</span>
                    Adam (lr={arch['learning_rate']})
                </div>
                <div class="soc-arch-spec-item">
                    <span class="soc-arch-spec-label">Training Convergence</span>
                    Epoch {history['best_epoch']} / {history['epochs_completed']} &bull; Val Loss {history['best_val_loss']:.6f}
                </div>
            </div>
        </div>
        """
    )


def render_verdict_banner(
    record_idx: int,
    verdict: str,
    score: float,
    threshold: float,
    threshold_name: str,
) -> dict[str, str]:
    """Render a severity-coded verdict banner for single-record inspection."""
    severity = classify_anomaly_severity(score, threshold, verdict)
    ratio = score / max(threshold, 1e-12)
    _render_html(
        f"""
        <div class="soc-verdict {severity['css_class']}">
            <div class="soc-verdict-copy">
                <div class="soc-verdict-title">
                    Record #{record_idx}: {html.escape(verdict)} &mdash; {html.escape(severity['summary'])}
                </div>
                <div class="soc-verdict-metrics">
                    Reconstruction MSE = {score:.6f} &nbsp;|&nbsp;
                    Threshold [{html.escape(threshold_name)}] = {threshold:.6f} &nbsp;|&nbsp;
                    Ratio = {ratio:.2f}x
                </div>
            </div>
            <span class="soc-severity-badge">{html.escape(severity['level'])}</span>
        </div>
        """
    )
    return severity


def render_framed_plot(path: Path, missing_msg: str, caption: str | None = None) -> None:
    """Render a saved PNG artifact inside a native bordered Streamlit container."""
    if path.is_file():
        if _supports_param(st.container, "border"):
            with st.container(border=True):
                safe_image(path, caption=caption)
        else:
            safe_image(path, caption=caption)
    else:
        st.warning(missing_msg)


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------

def build_training_loss_chart(history: dict[str, Any]) -> go.Figure | None:
    """Build an interactive Plotly loss curve if per-epoch history arrays exist."""
    raw_hist = history.get("history", history)
    train_loss = raw_hist.get("loss")
    val_loss = raw_hist.get("val_loss")
    if not isinstance(train_loss, list) or not train_loss:
        return None

    epochs = list(range(1, len(train_loss) + 1))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=train_loss,
            mode="lines",
            name="Train Loss (MSE)",
            line=dict(color=COLOR_CYAN, width=2.4),
            hovertemplate="Epoch %{x}<br>Train MSE: %{y:.6f}<extra></extra>",
        )
    )
    if isinstance(val_loss, list) and len(val_loss) == len(train_loss):
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=val_loss,
                mode="lines",
                name="Validation Loss (MSE)",
                line=dict(color=COLOR_WARNING, width=2.4),
                hovertemplate="Epoch %{x}<br>Val MSE: %{y:.6f}<extra></extra>",
            )
        )
    best_epoch = history.get("best_epoch")
    if isinstance(best_epoch, int) and 1 <= best_epoch <= len(train_loss):
        fig.add_vline(
            x=best_epoch,
            line_dash="dot",
            line_color=COLOR_SUCCESS,
            annotation_text=f"Best Epoch ({best_epoch})",
            annotation_font=dict(color=COLOR_SUCCESS, size=11),
        )
    return _apply_soc_plotly_layout(
        fig, height=340, x_title="Epoch", y_title="Reconstruction Loss (MSE)"
    )


def build_confusion_matrix_chart(
    cm: dict[str, Any],
    threshold_name: str,
) -> go.Figure:
    """Build an interactive Plotly confusion matrix heatmap for the active threshold."""
    tn, fp, fn, tp = int(cm["tn"]), int(cm["fp"]), int(cm["fn"]), int(cm["tp"])
    total = max(tn + fp + fn + tp, 1)
    z = [[tn, fp], [fn, tp]]
    labels = [
        [
            f"TN: {tn:,}<br>({tn / total * 100:.1f}%)",
            f"FP: {fp:,}<br>({fp / total * 100:.1f}%)",
        ],
        [
            f"FN: {fn:,}<br>({fn / total * 100:.1f}%)",
            f"TP: {tp:,}<br>({tp / total * 100:.1f}%)",
        ],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Normal", "Predicted Anomaly"],
            y=["Actual Normal", "Actual Attack"],
            text=labels,
            texttemplate="%{text}",
            textfont=dict(size=13, color="#ffffff", family="JetBrains Mono, Consolas, monospace"),
            colorscale=[
                [0.0, "#10203a"],
                [0.45, "#1d4e89"],
                [1.0, "#0284c7"],
            ],
            showscale=False,
            hovertemplate="<b>%{y}</b> &rarr; <b>%{x}</b><br>Count: %{z:,}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_soc_plotly_layout(
        fig,
        height=320,
        x_title=f"Predicted Class ({threshold_name})",
        y_title="Ground Truth Class",
        show_legend=False,
        margin=dict(l=20, r=20, t=20, b=40),
    )


def build_threshold_comparison_chart(comp_df: pd.DataFrame) -> go.Figure:
    """Build a grouped bar chart comparing calibrated threshold strategies."""
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    palette = {
        "percentile_95": COLOR_INDIGO,
        "percentile_99": COLOR_WARNING,
        "f1_optimal": COLOR_CYAN,
    }
    fig = go.Figure()
    for _, row in comp_df.iterrows():
        strat = str(row["Strategy"])
        fig.add_trace(
            go.Bar(
                name=strat,
                x=metrics,
                y=[float(row[m]) for m in metrics],
                marker_color=palette.get(strat, COLOR_CYAN),
                text=[f"{float(row[m]):.3f}" for m in metrics],
                textposition="outside",
                textfont=dict(size=10, color=TEXT_MUTED),
                hovertemplate=f"<b>{strat}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.12])
    return _apply_soc_plotly_layout(
        fig, height=320, x_title="Evaluation Metric", y_title="Score"
    )


def build_category_distribution_chart(filtered: pd.DataFrame) -> go.Figure:
    """Build a horizontal bar chart of record counts by attack category."""
    ordered = filtered.sort_values("count", ascending=True)
    colors = [
        COLOR_SUCCESS if role == "Normal (FPR)" else COLOR_CYAN
        for role in ordered["role"]
    ]
    fig = go.Figure(
        go.Bar(
            x=ordered["count"],
            y=ordered["attack_cat"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            customdata=np.stack(
                [ordered["role"], ordered["mean_mse"], ordered["median_mse"]], axis=-1
            ),
            hovertemplate=(
                "<b>%{y}</b> (%{customdata[0]})<br>"
                "Records: %{x:,}<br>"
                "Mean MSE: %{customdata[1]:.6f}<br>"
                "Median MSE: %{customdata[2]:.6f}<extra></extra>"
            ),
        )
    )
    return _apply_soc_plotly_layout(
        fig,
        height=360,
        x_title="Record Count",
        y_title="Category",
        show_legend=False,
        margin=dict(l=16, r=20, t=18, b=38),
    )


def build_attack_flag_rate_chart(
    filtered: pd.DataFrame,
    selected_threshold: str,
) -> go.Figure:
    """Build a horizontal bar chart of attack flag rates (%) by category."""
    ordered = filtered.sort_values("detection_pct", ascending=True)
    colors = [
        COLOR_WARNING if role == "Normal (FPR)" else COLOR_HIGH
        for role in ordered["role"]
    ]
    fig = go.Figure(
        go.Bar(
            x=ordered["detection_pct"],
            y=ordered["attack_cat"],
            orientation="h",
            marker=dict(color=colors),
            text=[f"{v:.1f}%" for v in ordered["detection_pct"]],
            textposition="outside",
            textfont=dict(size=10, color=TEXT_MUTED),
            customdata=np.stack(
                [ordered["detected_as_attack"], ordered["count"], ordered["mean_mse"]],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Flagged: %{x:.2f}% (%{customdata[0]:,} / %{customdata[1]:,})<br>"
                "Mean MSE: %{customdata[2]:.6f}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(range=[0, 112])
    return _apply_soc_plotly_layout(
        fig,
        height=360,
        x_title=f"Flagged as Potential Anomaly (%) — {selected_threshold}",
        y_title="Category",
        show_legend=False,
        margin=dict(l=16, r=36, t=18, b=38),
    )


def build_error_stats_comparison_chart(
    normal_stats: dict[str, Any],
    attack_stats: dict[str, Any],
) -> go.Figure:
    """Build a compact grouped bar chart comparing Normal vs Attack MSE statistics."""
    stat_keys = ["mean", "median", "p95"]
    stat_labels = ["Mean MSE", "Median MSE", "95th Percentile"]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Normal Flows",
            x=stat_labels,
            y=[float(normal_stats[k]) for k in stat_keys],
            marker_color=COLOR_SUCCESS,
            hovertemplate="Normal %{x}: %{y:.6f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Attack Flows",
            x=stat_labels,
            y=[float(attack_stats[k]) for k in stat_keys],
            marker_color=COLOR_DANGER,
            hovertemplate="Attack %{x}: %{y:.6f}<extra></extra>",
        )
    )
    fig.update_layout(barmode="group")
    return _apply_soc_plotly_layout(
        fig, height=260, x_title="Statistic", y_title="Reconstruction MSE"
    )


def build_top_features_chart(top_feats: pd.DataFrame) -> go.Figure:
    """Build a horizontal bar chart of the most discriminative reconstructed features."""
    ordered = top_feats.sort_values("attack_minus_normal", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=ordered["attack_minus_normal"],
            y=ordered["feature"],
            orientation="h",
            marker=dict(color=COLOR_CYAN),
            customdata=np.stack(
                [ordered["normal_mean_mse"], ordered["attack_mean_mse"]], axis=-1
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Attack - Normal MSE: %{x:.6f}<br>"
                "Normal Mean MSE: %{customdata[0]:.6f}<br>"
                "Attack Mean MSE: %{customdata[1]:.6f}<extra></extra>"
            ),
        )
    )
    return _apply_soc_plotly_layout(
        fig,
        height=380,
        x_title="Attack - Normal Mean MSE",
        y_title="Original UNSW-NB15 Feature",
        show_legend=False,
        margin=dict(l=16, r=20, t=18, b=38),
    )


def build_batch_mse_chart(
    scored_df: pd.DataFrame,
    threshold_value: float,
    threshold_name: str,
) -> go.Figure:
    """Visualize per-record reconstruction MSE for an uploaded or sampled CSV batch."""
    row_indices = list(range(len(scored_df)))
    scores = scored_df["anomaly_score_mse"].astype(float).to_numpy()
    preds = scored_df["prediction"].astype(str).to_numpy()

    normal_mask = preds != "Potential Anomaly"
    anomaly_mask = ~normal_mask

    fig = go.Figure()
    if normal_mask.any():
        fig.add_trace(
            go.Scatter(
                x=np.array(row_indices)[normal_mask],
                y=scores[normal_mask],
                mode="markers",
                name="Normal",
                marker=dict(color=COLOR_SUCCESS, size=7, opacity=0.85),
                hovertemplate="Row %{x}<br>MSE: %{y:.6f}<br>Status: Normal<extra></extra>",
            )
        )
    if anomaly_mask.any():
        fig.add_trace(
            go.Scatter(
                x=np.array(row_indices)[anomaly_mask],
                y=scores[anomaly_mask],
                mode="markers",
                name="Potential Anomaly",
                marker=dict(color=COLOR_DANGER, size=8, symbol="diamond", opacity=0.92),
                hovertemplate="Row %{x}<br>MSE: %{y:.6f}<br>Status: Potential Anomaly<extra></extra>",
            )
        )

    fig.add_hline(
        y=threshold_value,
        line_dash="dash",
        line_color=COLOR_WARNING,
        line_width=2,
        annotation_text=f"Threshold ({threshold_name}): {threshold_value:.6f}",
        annotation_position="top right",
        annotation_font=dict(color=COLOR_WARNING, size=11),
    )
    return _apply_soc_plotly_layout(
        fig,
        height=300,
        x_title="Flow Record Index",
        y_title="Reconstruction MSE",
    )


def build_record_attribution_chart(top_k: pd.DataFrame) -> go.Figure:
    """Build a horizontal bar chart of top-K feature reconstruction errors for one flow."""
    ordered = top_k.sort_values("reconstruction_mse", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=ordered["reconstruction_mse"],
            y=ordered["feature"],
            orientation="h",
            marker=dict(
                color=ordered["reconstruction_mse"],
                colorscale=[[0.0, "#f59e0b"], [0.5, "#f97316"], [1.0, "#ef4444"]],
                showscale=False,
            ),
            customdata=ordered["raw_value"],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Feature MSE: %{x:.6f}<br>"
                "Raw Value: %{customdata}<extra></extra>"
            ),
        )
    )
    return _apply_soc_plotly_layout(
        fig,
        height=380,
        x_title="Feature Reconstruction MSE",
        y_title="UNSW-NB15 Feature",
        show_legend=False,
        margin=dict(l=16, r=20, t=18, b=38),
    )