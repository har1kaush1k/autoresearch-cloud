"""Streamlit dashboard for autoresearch experiment monitoring.

Launch with: autoresearch dashboard
"""

from __future__ import annotations

import csv
import time
import tomllib
from pathlib import Path

import streamlit as st

POLL_INTERVAL = 10  # seconds


def _read_tsv(path: Path) -> list[dict[str, str]]:
    """Read a TSV file and return list of row dicts."""
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _load_config(path: Path) -> dict:
    """Load experiment.toml as a raw dict."""
    return tomllib.loads(path.read_text())


def main() -> None:
    st.set_page_config(page_title="autoresearch", layout="wide")

    toml_path = Path("experiment.toml")
    if not toml_path.exists():
        st.error("experiment.toml not found. Run this from an experiment directory.")
        return

    config = _load_config(toml_path)
    exp = config.get("experiment", {})
    modal = config.get("modal", {})
    metric_name = exp.get("metric", "metric")
    direction = exp.get("direction", "maximize")

    # Header
    st.title(f"autoresearch: {exp.get('name', '(unnamed)')}")
    gpu = modal.get("gpu", "A10")
    budget = exp.get("time_budget", 600)
    st.caption(f"Metric: **{metric_name}** ({direction}) · GPU: {gpu} · Time budget: {budget}s")

    # Load data
    results = _read_tsv(Path("results.tsv"))
    costs = _read_tsv(Path("costs.tsv"))

    if not results:
        st.info("Waiting for experiments... Start the loop with `autoresearch loop`.")
        time.sleep(POLL_INTERVAL)
        st.rerun()
        return

    # Parse results
    experiments = []
    for i, row in enumerate(results):
        try:
            metric_val = float(row.get(metric_name, 0))
        except (ValueError, TypeError):
            metric_val = 0.0
        experiments.append({
            "#": i + 1,
            "commit": row.get("commit", ""),
            metric_name: metric_val,
            "status": row.get("status", ""),
            "description": row.get("description", ""),
        })

    # Compute KPIs
    kept = [e for e in experiments if e["status"] in ("keep", "baseline")]
    best_val = None
    if kept:
        best_val = max(e[metric_name] for e in kept) if direction == "maximize" else min(e[metric_name] for e in kept)

    total_cost = sum(float(r.get("cost_usd", 0)) for r in costs)

    # KPI row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Best " + metric_name, f"{best_val:.4f}" if best_val is not None else "—")
    col2.metric("Experiments", len(experiments))
    col3.metric("Keeps", len(kept))
    col4.metric("Est. Cost", f"${total_cost:.2f}")

    # Charts
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader(f"{metric_name} over time")
        import altair as alt
        import pandas as pd

        df = pd.DataFrame(experiments)
        color_map = {"baseline": "#2196F3", "keep": "#4CAF50", "revert": "#9E9E9E", "crash": "#F44336"}
        df["color"] = df["status"].map(color_map).fillna("#9E9E9E")

        chart = alt.Chart(df).mark_circle(size=60).encode(
            x=alt.X("#:Q", title="Experiment"),
            y=alt.Y(f"{metric_name}:Q", title=metric_name),
            color=alt.Color("status:N", scale=alt.Scale(domain=list(color_map.keys()), range=list(color_map.values()))),
            tooltip=["#", metric_name, "status", "description"],
        )

        if best_val is not None:
            best_df = pd.DataFrame({"y": [best_val]})
            best_line = alt.Chart(best_df).mark_rule(strokeDash=[4, 4], color="#4CAF50").encode(y="y:Q")
            chart = chart + best_line

        st.altair_chart(chart, use_container_width=True)

    with chart_col2:
        st.subheader("Cumulative cost")
        if costs:
            cumulative = []
            running = 0.0
            for r in costs:
                running += float(r.get("cost_usd", 0))
                cumulative.append({"experiment": len(cumulative) + 1, "cost_usd": running})
            cost_df = pd.DataFrame(cumulative)
            cost_chart = alt.Chart(cost_df).mark_area(opacity=0.3, color="#FF9800").encode(
                x=alt.X("experiment:Q", title="Experiment"),
                y=alt.Y("cost_usd:Q", title="Cumulative Cost ($)"),
            ) + alt.Chart(cost_df).mark_line(color="#FF9800").encode(
                x="experiment:Q", y="cost_usd:Q",
            )
            st.altair_chart(cost_chart, use_container_width=True)
        else:
            st.info("No cost data yet.")

    # Experiment table
    st.subheader("All experiments")
    st.dataframe(
        pd.DataFrame(experiments),
        use_container_width=True,
        hide_index=True,
    )

    # Auto-refresh
    time.sleep(POLL_INTERVAL)
    st.rerun()


if __name__ == "__main__":
    main()
