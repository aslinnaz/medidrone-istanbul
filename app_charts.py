"""
app_charts.py - Plotly figure builders for the Streamlit app (app.py).
All coordinates are the SYNTHETIC 1000 x 1000 grid of the assignment, not real geography.
"""

import math

import plotly.graph_objects as go

import utils

BG = "#08090B"
SURFACE = "#111318"
GRID = "#1E2128"
TEXT = "#F5F5F7"
MUTED = "#8B8F98"
BLUE = "#3B82F6"
GREEN = "#10B981"
AMBER = "#F59E0B"
PURPLE = "#A855F7"
RED = "#EF4444"
ALG_COLORS = {"CW": "#9CA3AF", "GA": BLUE, "MGA": PURPLE, "TS": GREEN}
ROUTE_COLORS = ["#3B82F6", "#10B981", "#F59E0B", "#A855F7", "#EC4899", "#06B6D4", "#84CC16",
                "#F97316", "#8B5CF6", "#14B8A6", "#EAB308", "#F43F5E", "#22D3EE", "#A3E635",
                "#FB923C", "#C084FC", "#2DD4BF", "#FACC15", "#60A5FA", "#34D399"]


def base_layout(fig, title=None, height=520, equal_axes=False):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=height,
        font=dict(color=TEXT, size=12), margin=dict(l=40, r=20, t=50 if title else 20, b=40),
        title=dict(text=title, font=dict(size=14, color=TEXT)) if title else None,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED, size=11)),
        hoverlabel=dict(bgcolor=SURFACE, font=dict(color=TEXT)),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, color=MUTED)
    if equal_axes:
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def _bosphorus(fig, instance):
    if instance["rounded"]:
        return
    border = instance.get("border_x", 500)
    fig.add_vline(x=border, line=dict(color=BLUE, width=1.5, dash="dash"))
    fig.add_annotation(x=border / 2, y=1035, text="European side", showarrow=False, font=dict(color=MUTED))
    fig.add_annotation(x=(border + 1000) / 2, y=1035, text="Asian side", showarrow=False, font=dict(color=MUTED))


def instance_map(instance, height=560, title=None):
    coords, demands = instance["coords"], instance["demands"]
    fig = go.Figure()
    if instance["rounded"]:
        groups = [("Customers", list(range(1, len(coords))), BLUE)]
    else:
        eu = [c for c in range(1, len(coords)) if utils.side(coords[c][0]) == "EU"]
        asia = [c for c in range(1, len(coords)) if utils.side(coords[c][0]) == "AS"]
        groups = [(f"European clinics ({len(eu)})", eu, BLUE), (f"Asian clinics ({len(asia)})", asia, GREEN)]
    for label, ids, color in groups:
        fig.add_trace(go.Scatter(
            x=[coords[c][0] for c in ids], y=[coords[c][1] for c in ids], mode="markers", name=label,
            marker=dict(size=[6 + demands[c] / 2.2 for c in ids], color=color, opacity=0.85,
                        line=dict(width=0)),
            customdata=[[c, demands[c]] for c in ids],
            hovertemplate="clinic %{customdata[0]}<br>demand %{customdata[1]}<br>(%{x:.1f}, %{y:.1f})<extra></extra>"))
    fig.add_trace(go.Scatter(x=[coords[0][0]], y=[coords[0][1]], mode="markers", name="Central lab (depot)",
                             marker=dict(size=16, symbol="square", color=RED),
                             hovertemplate="depot (%{x}, %{y})<extra></extra>"))
    _bosphorus(fig, instance)
    return base_layout(fig, title, height, equal_axes=True)


def routes_map(instance, routes, selected=None, show_arrows=True, show_crossings=True,
               height=600, title=None, show_labels=False):
    """Routes coloured per drone. `selected` = 0-based route index to highlight (None = all)."""
    coords, demands = instance["coords"], instance["demands"]
    fig = go.Figure()
    for k, r in enumerate(routes or []):
        path = [0] + r + [0]
        color = ROUTE_COLORS[k % len(ROUTE_COLORS)]
        dim = selected is not None and selected != k
        load = utils.route_load(r, demands)
        fig.add_trace(go.Scatter(
            x=[coords[c][0] for c in path], y=[coords[c][1] for c in path],
            mode="lines+markers" + ("+text" if show_labels and not dim else ""),
            name=f"Drone {k + 1} ({load}/{instance['capacity']})",
            line=dict(color="#2A2D35" if dim else color, width=1.2 if dim else (3 if selected == k else 2)),
            marker=dict(size=5 if dim else 7, color="#2A2D35" if dim else color),
            text=[str(c) if c else "" for c in path], textposition="top center",
            textfont=dict(size=10, color=TEXT),
            customdata=[[c, demands[c]] for c in path],
            hovertemplate=f"drone {k + 1}<br>stop %{{customdata[0]}} (demand %{{customdata[1]}})<extra></extra>",
            opacity=0.45 if dim else 1.0))
        if show_arrows and not dim and (selected is not None or len(routes) <= 20):
            for a, b in zip(path, path[1:]):
                (x1, y1), (x2, y2) = coords[a], coords[b]
                if math.hypot(x2 - x1, y2 - y1) < 1e-9:
                    continue
                mx, my = x1 + 0.55 * (x2 - x1), y1 + 0.55 * (y2 - y1)
                fig.add_annotation(x=mx, y=my, ax=x1 + 0.45 * (x2 - x1), ay=y1 + 0.45 * (y2 - y1),
                                   xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                                   arrowhead=2, arrowsize=1.1, arrowwidth=1.4, arrowcolor=color, text="")
    if show_crossings and not instance["rounded"] and routes:
        xs, ys = [], []
        for k, r in enumerate(routes):
            if selected is not None and selected != k:
                continue
            path = [0] + r + [0]
            for a, b in zip(path, path[1:]):
                if utils.crosses(instance, a, b):
                    xs += [coords[a][0], coords[b][0], None]
                    ys += [coords[a][1], coords[b][1], None]
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Bosphorus crossing",
                                     line=dict(color=AMBER, width=4, dash="dot"), opacity=0.6,
                                     hoverinfo="skip"))
    visited = set(c for r in routes or [] for c in r)
    unvisited = [c for c in range(1, len(coords)) if c not in visited]
    if unvisited:
        fig.add_trace(go.Scatter(x=[coords[c][0] for c in unvisited], y=[coords[c][1] for c in unvisited],
                                 mode="markers", name="clinics", marker=dict(size=6, color=MUTED),
                                 hovertemplate="clinic %{text}<extra></extra>", text=unvisited))
    fig.add_trace(go.Scatter(x=[coords[0][0]], y=[coords[0][1]], mode="markers", name="Central lab",
                             marker=dict(size=16, symbol="square", color=RED), hoverinfo="skip"))
    _bosphorus(fig, instance)
    return base_layout(fig, title, height, equal_axes=True)


def convergence_chart(curves, reference=None, reference_label="reference", height=360, title=None):
    """curves: {label: [(t, cost), ...]} step curves of the best feasible cost."""
    fig = go.Figure()
    for label, points in curves.items():
        if not points:
            continue
        color = ALG_COLORS.get(label.split(" ")[0], BLUE)
        fig.add_trace(go.Scatter(x=[p[0] for p in points], y=[p[1] for p in points], mode="lines",
                                 line=dict(shape="hv", color=color, width=2.2), name=label))
    if reference:
        fig.add_hline(y=reference, line=dict(color=MUTED, dash="dash"),
                      annotation_text=reference_label, annotation_font_color=MUTED)
    fig.update_xaxes(title="time (s)")
    fig.update_yaxes(title="best feasible cost")
    return base_layout(fig, title, height)


def utilization_chart(details, height=300, title="Capacity utilization per drone"):
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[f"D{d['route']}" for d in details], y=[100 * d["utilization"] for d in details],
        marker_color=[ROUTE_COLORS[(d["route"] - 1) % len(ROUTE_COLORS)] for d in details],
        customdata=[[d["load"], d["capacity"]] for d in details],
        hovertemplate="%{x}: %{customdata[0]}/%{customdata[1]} (%{y:.0f}%)<extra></extra>"))
    fig.add_hline(y=100, line=dict(color=RED, dash="dash"))
    fig.update_yaxes(title="utilization (%)", range=[0, 110])
    return base_layout(fig, title, height)


def box_chart(values_by_label, y_title, height=380, title=None):
    fig = go.Figure()
    for label, values in values_by_label.items():
        fig.add_trace(go.Box(y=values, name=label, boxpoints="all", jitter=0.35, pointpos=0,
                             marker=dict(color=ALG_COLORS.get(label, BLUE), size=6),
                             line=dict(color=ALG_COLORS.get(label, BLUE))))
    fig.update_yaxes(title=y_title)
    fig.update_layout(showlegend=False)
    return base_layout(fig, title, height)


def bar_chart(labels, values, y_title, height=320, title=None, colors=None, text_format="{:.2f}"):
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=colors or [ALG_COLORS.get(l, BLUE) for l in labels],
                           text=[text_format.format(v) for v in values], textposition="outside"))
    fig.update_yaxes(title=y_title)
    return base_layout(fig, title, height)


def loglog_chart(series, height=420, title=None, y_title="seconds"):
    """series: {label: (ns, values, color)}"""
    fig = go.Figure()
    for label, (ns, values, color) in series.items():
        fig.add_trace(go.Scatter(x=ns, y=values, mode="lines+markers", name=label,
                                 line=dict(color=color, width=2), marker=dict(size=8)))
    fig.update_xaxes(type="log", title="number of customers n")
    fig.update_yaxes(type="log", title=y_title)
    return base_layout(fig, title, height)


def split_dag_chart(n, arcs, best_path, labels, height=380):
    """Nodes 0..n on a line; every feasible arc drawn as an arc above the line;
    arcs of the optimal path in green with their cost."""
    fig = go.Figure()
    best = set(zip(best_path, best_path[1:]))
    for i, j, cost, load in arcs:
        on_path = (i, j) in best
        xs, ys = [], []
        height_arc = 0.35 * (j - i)
        for step in range(21):
            t = step / 20
            xs.append(i + (j - i) * t)
            ys.append(height_arc * 4 * t * (1 - t))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", showlegend=False,
                                 line=dict(color=GREEN if on_path else "#3A3F4B", width=3.5 if on_path else 1.2),
                                 hovertemplate=f"arc ({i},{j}): route of tour positions {i + 1}..{j}<br>"
                                               f"load {load}, cost {cost:.1f}<extra></extra>"))
        if on_path:
            fig.add_annotation(x=(i + j) / 2, y=height_arc + 0.08, text=f"{cost:.0f}", showarrow=False,
                               font=dict(color=GREEN, size=12))
    fig.add_trace(go.Scatter(x=list(range(n + 1)), y=[0] * (n + 1), mode="markers+text",
                             marker=dict(size=22, color=SURFACE, line=dict(color=BLUE, width=2)),
                             text=[str(k) for k in range(n + 1)], textfont=dict(color=TEXT),
                             showlegend=False, hoverinfo="skip"))
    for k, label in enumerate(labels):
        fig.add_annotation(x=k + 0.5, y=-0.25, text=label, showarrow=False, font=dict(color=MUTED, size=11))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, range=[-0.45, 0.4 * n + 0.3])
    return base_layout(fig, None, height)
