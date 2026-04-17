"""
components/charts.py — All chart builders for the dashboard.
"""

import plotly.graph_objects as go
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

# ── Lens-inspired palette ──────────────────────────────────────────────────
BG = "#0B0E11"
CARD_BG = "#141920"
GRID = "rgba(255,255,255,0.05)"
TEXT = "#C8D0DA"
MUTED = "#5A6575"
GOLD = "#FFD700"
GOLD_DIM = "#B8960F"
ACCENT_GREEN = "#00E396"
ACCENT_BLUE = "#008FFB"
ACCENT_RED = "#FF4560"
ACCENT_PURPLE = "#775DD0"

TMPL = dict(
    paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
    font=dict(family="Inter, Segoe UI, sans-serif", color=TEXT, size=12),
    xaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
    yaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
    margin=dict(l=50, r=20, t=40, b=40),
)

def _tmpl(fig, height=380, title=""):
    fig.update_layout(**TMPL, height=height,
                      title=dict(text=title, font=dict(size=14, color="#fff")) if title else {})
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  MATCH STATS BARS (mirrored horizontal)
# ══════════════════════════════════════════════════════════════════════════
def match_stats_bars(stats: dict, home_color=GOLD, away_color=ACCENT_BLUE):
    metrics = [
        ("Shots", "shots"), ("On Target", "shots_on_target"),
        ("Big Chances", "big_chances"),
        ("Passes", "passes"), ("Pass Acc %", "pass_accuracy"),
        ("Long Balls", "long_balls"), ("Crosses", "crosses"),
        ("Tackles", "tackles"), ("Interceptions", "interceptions"),
        ("Recoveries", "recoveries"), ("Clearances", "clearances"),
        ("Corners", "corners"), ("Fouls", "fouls"),
        ("Aerials Won", "aerials_won"),
    ]
    labels = [m[0] for m in metrics]
    hv = [stats["home"].get(m[1], 0) for m in metrics]
    av = [stats["away"].get(m[1], 0) for m in metrics]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=labels, x=[-v for v in hv], orientation="h",
        name=stats["home"]["team"][:15], marker_color=home_color,
        text=[str(v) for v in hv], textposition="inside",
        textfont=dict(color="#000" if home_color == GOLD else "#fff", size=11, family="Inter"),
        hovertemplate="%{y}: %{text}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=labels, x=av, orientation="h",
        name=stats["away"]["team"][:15], marker_color=away_color,
        text=[str(v) for v in av], textposition="inside",
        textfont=dict(color="#fff", size=11, family="Inter"),
        hovertemplate="%{y}: %{text}<extra></extra>",
    ))
    mx = max(max(hv, default=1), max(av, default=1)) * 1.3
    fig = _tmpl(fig, height=520)
    fig.update_layout(
        barmode="overlay",
        xaxis=dict(range=[-mx, mx], showticklabels=False, showgrid=False),
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", y=1.02, xanchor="center", x=0.5),
        bargap=0.22,
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  SHOT MAP
# ══════════════════════════════════════════════════════════════════════════
def shot_map(match_data, team_name=None):
    from components.pitch import draw_half_pitch
    fig = draw_half_pitch(side="right")

    shot_types = ["Goal", "Miss", "Post", "Saved Shot"]
    shots = match_data[match_data["event"].isin(shot_types)].copy()
    if team_name:
        shots = shots[shots["team_name"] == team_name]

    cmap = {"Goal": ACCENT_GREEN, "Saved Shot": GOLD, "Miss": ACCENT_RED, "Post": ACCENT_PURPLE}
    smap = {"Goal": "star", "Saved Shot": "circle", "Miss": "x", "Post": "diamond"}
    sizes = {"Goal": 14, "Saved Shot": 10, "Miss": 9, "Post": 10}

    for evt in shot_types:
        edf = shots[shots["event"] == evt]
        if edf.empty:
            continue
        fig.add_trace(go.Scatter(
            x=edf["x"], y=edf["y"], mode="markers",
            marker=dict(size=sizes[evt], color=cmap[evt], symbol=smap[evt],
                        line=dict(width=1, color="#fff")),
            name=evt, text=edf["player_name"],
            hovertemplate="<b>%{text}</b><br>%{fullData.name}<br>Min: %{customdata}'<extra></extra>",
            customdata=edf["time_min"],
        ))
    fig.update_layout(height=420,
                      legend=dict(orientation="h", y=1.02, xanchor="center", x=0.5, font=dict(color=TEXT)))
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  PASS MAP
# ══════════════════════════════════════════════════════════════════════════
def pass_map(match_data, team_name):
    from components.pitch import draw_pitch
    fig = draw_pitch()

    passes = match_data[(match_data["event"] == "Pass") & (match_data["team_name"] == team_name)].copy()
    passes = passes.dropna(subset=["x", "y", "Pass End X", "Pass End Y"])

    for outcome, color, name in [(1, "rgba(255,215,0,0.2)", "Successful"),
                                  (0, "rgba(255,69,96,0.3)", "Failed")]:
        sub = passes[passes["outcome"] == outcome]
        for _, p in sub.iterrows():
            fig.add_trace(go.Scatter(
                x=[p["x"], p["Pass End X"]], y=[p["y"], p["Pass End Y"]],
                mode="lines", line=dict(color=color, width=0.8),
                showlegend=False, hoverinfo="skip",
            ))
    fig.update_layout(height=460)
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  HEATMAP (KDE) — FIXED: higher intensity, better colorscale
# ══════════════════════════════════════════════════════════════════════════
def action_heatmap(match_data, team_name=None, event_types=None):
    from components.pitch import draw_pitch
    fig = draw_pitch(line_col="rgba(255,255,255,0.35)")

    df = match_data.dropna(subset=["x", "y"]).copy()
    if team_name:
        df = df[df["team_name"] == team_name]
    if event_types:
        df = df[df["event"].isin(event_types)]
    if df.empty:
        fig.update_layout(height=460)
        return fig

    # Fewer bins + higher sigma = smoother, more visible heatmap
    n_bins = 32
    xb = np.linspace(0, 100, n_bins + 1)
    yb = np.linspace(0, 100, n_bins + 1)
    H, _, _ = np.histogram2d(df["x"].values, df["y"].values, bins=[xb, yb])
    H = gaussian_filter(H.astype(float), sigma=4.0)

    # Normalize to 0-1 for consistent colorscale
    hmax = H.max()
    if hmax > 0:
        H = H / hmax

    # High-contrast colorscale: transparent at 0, then visible colors
    fig.add_trace(go.Heatmap(
        z=H.T,
        x0=0, dx=100 / n_bins, y0=0, dy=100 / n_bins,
        colorscale=[
            [0.0, "rgba(0,0,0,0)"],
            [0.05, "rgba(0,40,120,0.15)"],
            [0.15, "rgba(0,80,200,0.40)"],
            [0.30, "rgba(0,200,160,0.55)"],
            [0.50, "rgba(255,230,0,0.70)"],
            [0.70, "rgba(255,160,0,0.82)"],
            [0.85, "rgba(255,80,20,0.90)"],
            [1.0, "rgba(255,20,20,0.95)"],
        ],
        showscale=True, zmin=0, zmax=1,
        colorbar=dict(
            title="Intensity", tickfont=dict(color=TEXT, size=9),
            titlefont=dict(color=TEXT, size=10), len=0.5,
            tickvals=[0, 0.25, 0.5, 0.75, 1.0],
            ticktext=["Low", "", "Med", "", "High"],
        ),
        hovertemplate="x=%{x:.0f}, y=%{y:.0f}<br>Intensity: %{z:.2f}<extra></extra>",
    ))
    fig.update_layout(height=460)
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  DEFENSIVE ACTIONS MAP
# ══════════════════════════════════════════════════════════════════════════
def defensive_map(match_data, team_name):
    from components.pitch import draw_pitch
    fig = draw_pitch()

    actions = {
        "Tackle": {"color": ACCENT_GREEN, "symbol": "circle", "size": 9},
        "Interception": {"color": ACCENT_BLUE, "symbol": "diamond", "size": 9},
        "Clearance": {"color": GOLD, "symbol": "triangle-up", "size": 8},
        "Ball recovery": {"color": ACCENT_PURPLE, "symbol": "pentagon", "size": 8},
    }
    for evt, st in actions.items():
        edf = match_data[(match_data["event"] == evt) & (match_data["team_name"] == team_name)]
        edf = edf.dropna(subset=["x", "y"])
        if edf.empty:
            continue
        fig.add_trace(go.Scatter(
            x=edf["x"], y=edf["y"], mode="markers",
            marker=dict(size=st["size"], color=st["color"], symbol=st["symbol"],
                        line=dict(width=0.5, color="#fff"), opacity=0.85),
            name=evt, text=edf["player_name"],
            hovertemplate="<b>%{text}</b><br>%{fullData.name}<br>%{customdata}'<extra></extra>",
            customdata=edf["time_min"],
        ))
    fig.update_layout(height=460,
                      legend=dict(orientation="h", y=1.02, xanchor="center", x=0.5, font=dict(color=TEXT)))
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  PASS NETWORK — with connection lines (thickness = pass count)
# ══════════════════════════════════════════════════════════════════════════
def pass_network(match_data, team_name, min_passes=2):
    """
    Draw pass network: nodes = player avg positions, lines = pass connections.
    Line thickness proportional to pass count between players.
    min_passes: minimum passes between two players to show a connection.
    """
    from components.pitch import draw_pitch
    fig = draw_pitch()

    # Get all events for this team, sorted by time
    team_events = match_data[match_data["team_name"] == team_name].copy()
    team_events = team_events.sort_values(["time_min", "time_sec"]).reset_index(drop=True)

    if team_events.empty:
        fig.update_layout(height=460)
        return fig

    # Build player average positions from all touches
    avg_pos = {}
    for _, e in team_events.iterrows():
        pn = e.get("player_name")
        if pd.notna(pn) and pd.notna(e.get("x")) and pd.notna(e.get("y")):
            if pn not in avg_pos:
                avg_pos[pn] = {"xs": [], "ys": [], "cnt": 0}
            avg_pos[pn]["xs"].append(e["x"])
            avg_pos[pn]["ys"].append(e["y"])
            avg_pos[pn]["cnt"] += 1

    # Build pass connections: passer → next team event player = receiver
    connections = {}
    for i in range(len(team_events) - 1):
        e = team_events.iloc[i]
        nxt = team_events.iloc[i + 1]
        if (e["event"] == "Pass" and e.get("outcome") == 1 and
                pd.notna(e.get("player_name")) and pd.notna(nxt.get("player_name"))):
            passer = e["player_name"]
            receiver = nxt["player_name"]
            if passer != receiver:
                pair = (passer, receiver)
                connections[pair] = connections.get(pair, 0) + 1

    # Filter by minimum passes
    connections = {k: v for k, v in connections.items() if v >= min_passes}

    if not connections:
        fig.update_layout(height=460)
        return fig

    # Compute avg positions
    positions = {}
    for pn, data in avg_pos.items():
        if data["cnt"] >= 3:
            positions[pn] = (np.mean(data["xs"]), np.mean(data["ys"]), data["cnt"])

    # Draw connection lines (FIRST — so they appear behind nodes)
    max_passes = max(connections.values()) if connections else 1
    for (passer, receiver), cnt in sorted(connections.items(), key=lambda x: x[1]):
        if passer in positions and receiver in positions:
            px, py, _ = positions[passer]
            rx, ry, _ = positions[receiver]
            # Width: 1 to 6 based on pass count
            width = max(1, cnt / max_passes * 6)
            opacity = min(0.25 + cnt / max_passes * 0.55, 0.8)
            fig.add_trace(go.Scatter(
                x=[px, rx], y=[py, ry], mode="lines",
                line=dict(color=f"rgba(255,215,0,{opacity})", width=width),
                showlegend=False, hoverinfo="skip",
            ))

    # Draw player nodes (on top)
    if positions:
        names = list(positions.keys())
        xs = [positions[n][0] for n in names]
        ys = [positions[n][1] for n in names]
        cnts = [positions[n][2] for n in names]
        max_cnt = max(cnts) if cnts else 1

        # Node sizes proportional to involvement
        sizes = [max(12, c / max_cnt * 30 + 8) for c in cnts]

        # Short names for labels
        labels = [n.split()[-1][:10] for n in names]

        # Total passes for each player (sent + received)
        pass_totals = {}
        for (p, r), cnt in connections.items():
            pass_totals[p] = pass_totals.get(p, 0) + cnt
            pass_totals[r] = pass_totals.get(r, 0) + cnt

        hover_texts = []
        for n in names:
            pt = pass_totals.get(n, 0)
            hover_texts.append(f"<b>{n}</b><br>Touches: {positions[n][2]}<br>Network passes: {pt}")

        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers+text",
            marker=dict(size=sizes, color=GOLD,
                        line=dict(width=2, color="#fff"), opacity=0.95),
            text=labels, textposition="top center",
            textfont=dict(size=9, color="#fff", family="Inter"),
            name="Players",
            hovertext=hover_texts, hoverinfo="text",
        ))

    fig.update_layout(height=460)
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  MATCH TIMELINE
# ══════════════════════════════════════════════════════════════════════════
def match_timeline(match_data):
    key = match_data[match_data["event"].isin(["Goal", "Card", "Player Off", "Player on"])].copy()
    key = key.sort_values("time_min")

    cmap = {"Goal": ACCENT_GREEN, "Card": GOLD, "Player Off": ACCENT_RED, "Player on": ACCENT_BLUE}
    icons = {"Goal": "⚽", "Card": "🟨", "Player Off": "🔴", "Player on": "🟢"}

    fig = go.Figure()
    for _, r in key.iterrows():
        evt = r["event"]
        side = 1 if r.get("team_position") == "home" else -1
        icon = icons.get(evt, "•")
        c = cmap.get(evt, "#fff")
        if evt == "Card" and r.get("Red Card") == "Si":
            icon = "🟥"; c = ACCENT_RED
        elif evt == "Card" and r.get("Second yellow") == "Si":
            icon = "🟥"; c = ACCENT_RED

        label = f"{icon} {r.get('player_name', '')}"
        fig.add_trace(go.Scatter(
            x=[r["time_min"]], y=[side * 0.5],
            mode="markers+text",
            marker=dict(size=10, color=c),
            text=[label],
            textposition="top center" if side > 0 else "bottom center",
            textfont=dict(size=10, color=TEXT),
            showlegend=False,
            hovertemplate=f"<b>{r.get('player_name','')}</b><br>{evt} {r['time_min']}'<extra></extra>",
        ))

    fig.add_vline(x=45, line_dash="dash", line_color="rgba(255,255,255,0.2)")
    fig.add_annotation(x=45, y=0, text="HT", font=dict(color=MUTED, size=10), showarrow=False)

    fig = _tmpl(fig, height=180)
    fig.update_layout(
        xaxis=dict(title="Minute", range=[0, 100], gridcolor=GRID, dtick=15),
        yaxis=dict(range=[-1.5, 1.5], showticklabels=False, showgrid=False),
        margin=dict(l=20, r=20, t=15, b=35),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  PLAYER RADAR
# ══════════════════════════════════════════════════════════════════════════
def player_radar(pstats: dict, name: str, color=GOLD):
    cats = ["Goals", "Assists", "Shots", "Key Passes", "Pass Acc",
            "Tackles", "Interceptions", "Recoveries", "Aerials", "Dribbles"]
    keys = ["goals", "assists", "shots", "key_passes", "pass_accuracy",
            "tackles", "interceptions", "recoveries", "aerials_won", "take_ons"]
    vals = [pstats.get(k, 0) for k in keys]

    fig = go.Figure()
    r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    fig.add_trace(go.Scatterpolar(
        r=vals + [vals[0]], theta=cats + [cats[0]], fill="toself",
        fillcolor=f"rgba({r},{g},{b},0.2)",
        line=dict(color=color, width=2), name=name,
    ))
    fig.update_layout(
        polar=dict(bgcolor=CARD_BG,
                   radialaxis=dict(visible=True, gridcolor=GRID, tickfont=dict(color=MUTED, size=9)),
                   angularaxis=dict(tickfont=dict(color=TEXT, size=11), gridcolor=GRID)),
        paper_bgcolor=CARD_BG, font=dict(color=TEXT),
        showlegend=True, height=400, margin=dict(l=60, r=60, t=40, b=40),
    )
    return fig


def player_comparison_radar(pstats_a: dict, name_a: str, color_a: str,
                            pstats_b: dict, name_b: str, color_b: str):
    cats = ["Goals", "Assists", "Shots", "Key Passes", "Pass Acc",
            "Tackles", "Interceptions", "Recoveries", "Aerials", "Dribbles"]
    keys = ["goals", "assists", "shots", "key_passes", "pass_accuracy",
            "tackles", "interceptions", "recoveries", "aerials_won", "take_ons"]

    va = [pstats_a.get(k, 0) for k in keys]
    vb = [pstats_b.get(k, 0) for k in keys]

    # Normalise to max
    maxv = [max(a, b, 1) for a, b in zip(va, vb)]
    va_n = [v / m * 100 for v, m in zip(va, maxv)]
    vb_n = [v / m * 100 for v, m in zip(vb, maxv)]

    fig = go.Figure()
    for vals, name, color in [(va_n, name_a, color_a), (vb_n, name_b, color_b)]:
        r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]], theta=cats + [cats[0]], fill="toself",
            fillcolor=f"rgba({r},{g},{b},0.15)",
            line=dict(color=color, width=2), name=name,
        ))
    fig.update_layout(
        polar=dict(bgcolor=CARD_BG,
                   radialaxis=dict(visible=True, gridcolor=GRID,
                                   tickfont=dict(color=MUTED, size=9), range=[0, 110]),
                   angularaxis=dict(tickfont=dict(color=TEXT, size=11), gridcolor=GRID)),
        paper_bgcolor=CARD_BG, font=dict(color=TEXT),
        height=420, margin=dict(l=60, r=60, t=40, b=40),
        legend=dict(orientation="h", y=1.05, xanchor="center", x=0.5),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  POSSESSION ZONES
# ══════════════════════════════════════════════════════════════════════════
def possession_zones(match_data, home_team, away_team):
    zones = {"Def 3rd": (0, 33.3), "Mid 3rd": (33.3, 66.6), "Att 3rd": (66.6, 100)}
    hp = match_data[(match_data["team_name"] == home_team) & (match_data["event"] == "Pass")]
    ap = match_data[(match_data["team_name"] == away_team) & (match_data["event"] == "Pass")]

    labels, hv, av = [], [], []
    for zn, (lo, hi) in zones.items():
        labels.append(zn)
        hv.append(len(hp[(hp["x"] >= lo) & (hp["x"] < hi)]))
        av.append(len(ap[(ap["x"] >= lo) & (ap["x"] < hi)]))

    th = sum(hv) or 1; ta = sum(av) or 1
    hp_pct = [round(v / th * 100, 1) for v in hv]
    ap_pct = [round(v / ta * 100, 1) for v in av]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=hp_pct, name=home_team[:12], marker_color=GOLD,
                         text=[f"{v}%" for v in hp_pct], textposition="auto",
                         textfont=dict(color="#000")))
    fig.add_trace(go.Bar(x=labels, y=ap_pct, name=away_team[:12], marker_color=ACCENT_BLUE,
                         text=[f"{v}%" for v in ap_pct], textposition="auto"))
    return _tmpl(fig, height=320, title="Possession by Zone")


# ══════════════════════════════════════════════════════════════════════════
#  TEAM FORM CHART
# ══════════════════════════════════════════════════════════════════════════
def team_form_chart(match_list_df, team_name, color=GOLD):
    tm = match_list_df[(match_list_df["home_team"] == team_name) |
                       (match_list_df["away_team"] == team_name)].sort_values("week")
    pts, cum = [], 0
    for _, r in tm.iterrows():
        if r["home_team"] == team_name:
            if r["home_goals"] > r["away_goals"]: cum += 3
            elif r["home_goals"] == r["away_goals"]: cum += 1
        else:
            if r["away_goals"] > r["home_goals"]: cum += 3
            elif r["away_goals"] == r["home_goals"]: cum += 1
        pts.append(cum)

    r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=tm["week"].tolist(), y=pts, mode="lines+markers",
        line=dict(color=color, width=2.5), marker=dict(size=7, color=color),
        fill="tozeroy", fillcolor=f"rgba({r},{g},{b},0.1)",
        hovertemplate="Week %{x}<br>Points: %{y}<extra></extra>",
    ))
    return _tmpl(fig, height=300, title="Points Progression")


# ══════════════════════════════════════════════════════════════════════════
#  xG SHOT QUALITY
# ══════════════════════════════════════════════════════════════════════════
def shot_quality_scatter(match_data, team_name=None):
    shots = match_data[match_data["event"].isin(["Goal", "Miss", "Post", "Saved Shot"])].copy()
    if team_name:
        shots = shots[shots["team_name"] == team_name]
    if shots.empty:
        return _tmpl(go.Figure(), title="Shot Quality")

    # Calibrated xG model (distance + angle)
    shots["dist"] = np.sqrt((100 - shots["x"])**2 + (50 - shots["y"])**2)
    shots["angle"] = np.arctan2(7.32, np.maximum(shots["dist"], 1))
    shots["xG"] = np.exp(-shots["dist"] / 16) * 0.55 * np.minimum(shots["angle"] / 0.30, 1.0)
    shots["xG"] = shots["xG"].clip(0.02, 0.85)
    shots.loc[shots["Head"] == "Si", "xG"] *= 0.7
    bc_mask = shots["Big Chance"] == "Si"
    shots.loc[bc_mask, "xG"] = np.maximum(shots.loc[bc_mask, "xG"] * 1.5, 0.35).clip(upper=0.90)

    cmap = {"Goal": ACCENT_GREEN, "Saved Shot": GOLD, "Miss": ACCENT_RED, "Post": ACCENT_PURPLE}
    fig = go.Figure()
    for evt, color in cmap.items():
        edf = shots[shots["event"] == evt]
        if edf.empty:
            continue
        fig.add_trace(go.Scatter(
            x=edf["time_min"], y=edf["xG"], mode="markers",
            marker=dict(size=edf["xG"] * 25 + 5, color=color, opacity=0.8,
                        line=dict(width=1, color="#fff")),
            name=evt, text=edf["player_name"],
            hovertemplate="<b>%{text}</b><br>Min: %{x}'<br>xG: %{y:.2f}<extra></extra>",
        ))

    fig = _tmpl(fig, height=350, title="Shot Quality Timeline (xG)")
    fig.update_layout(
        xaxis_title="Minute", yaxis_title="xG",
        yaxis=dict(range=[0, 1.05]),
        legend=dict(orientation="h", y=1.05, xanchor="center", x=0.5),
    )
    return fig
