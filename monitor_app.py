"""
Live viewer for Fluent report files.

Run:   streamlit run monitor_app.py -- --root [path]
Then open the address Streamlit prints (usually http://localhost:8501).

Finds every report file under --root, shows one tab per monitored column,
and refreshes on a timer. X range: all iterations or the last N; the y axis
always scales to the min/max of the iterations shown.
"""
import argparse
import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

MAX_POINTS = 5000  # thin out longer histories so the browser stays fast


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".", help="folder searched for report files")
    p.add_argument("--pattern", default="**/*.out", help="glob pattern under root")
    return p.parse_args()


def read_report(path: Path) -> pd.DataFrame:
    """Read a Fluent report file. The first column is renamed to 'iteration'."""
    with open(path, errors="replace") as f:
        lines = f.readlines()
    header = max(i for i, l in enumerate(lines[:10]) if l.lstrip().startswith("("))
    cols = re.findall(r'"([^"]*)"', lines[header])
    rows = [l.split() for l in lines[header + 1:]]
    rows = [r for r in rows if len(r) == len(cols)]  # drops a half-written last line
    df = pd.DataFrame(rows, columns=cols).apply(pd.to_numeric, errors="coerce").dropna()
    return df.rename(columns={cols[0]: "iteration"}).reset_index(drop=True)


def chart(df: pd.DataFrame, col: str, y_skip: int = 0) -> alt.Chart:
    scale_df = df[df["iteration"] > y_skip]
    if scale_df.empty:
        scale_df = df
    lo, hi = scale_df[col].min(), scale_df[col].max()
    pad = (hi - lo) * 0.05 or abs(hi) * 0.01 or 1.0
    return (
        alt.Chart(df)
        .mark_line(strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("iteration:Q", scale=alt.Scale(domain=[df["iteration"].min(),
                                                           df["iteration"].max()],
                                                   nice=False)),
            y=alt.Y(f"{col}:Q", scale=alt.Scale(domain=[lo - pad, hi + pad],
                                                zero=False, nice=False),
                    title=col),
            tooltip=["iteration", alt.Tooltip(col, format=".6g")],
        )
        .properties(height=420)
        .interactive(bind_y=False)  # mouse wheel zooms x only
    )


args = parse_args()
st.set_page_config(page_title="Report monitor", layout="wide")

root = Path(st.sidebar.text_input("Folder", args.root))
files = sorted(root.glob(args.pattern), key=lambda p: p.stat().st_mtime, reverse=True)
if not files:
    st.warning(f"No report files matching {args.pattern} under {root}")
    st.stop()

choice = st.sidebar.selectbox("Report file", files,
                              format_func=lambda p: str(p.relative_to(root)))
mode = st.sidebar.radio("Iterations shown", ["All", "Last N"], horizontal=True)
n_last = st.sidebar.number_input("N", min_value=10, value=500, step=100,
                                 disabled=(mode == "All"))
y_skip = st.sidebar.number_input("Ignore first N iterations for y-scaling", min_value=0, value=300, step=50)
refresh = st.sidebar.number_input("Refresh every (s)", min_value=2, value=10)


@st.fragment(run_every=refresh)
def show(path: Path) -> None:
    try:
        df = read_report(path)
    except Exception as e:
        st.error(f"Could not read {path.name}: {e!r}")
        return
    if df.empty:
        st.info("No data rows yet.")
        return
    if mode == "Last N":
        df = df.tail(int(n_last))
    if len(df) > MAX_POINTS:
        df = df.iloc[:: len(df) // MAX_POINTS + 1]

    last = df.iloc[-1]
    st.caption(f"{path.name}: iteration {int(last['iteration'])}, "
               f"{len(df)} points shown")
    monitored = [c for c in df.columns if c != "iteration"]
    for tab, col in zip(st.tabs(monitored), monitored):
        with tab:
            st.metric(col, f"{last[col]:.6g}")
            st.altair_chart(chart(df[["iteration", col]], col, y_skip), use_container_width=True)


show(choice)
