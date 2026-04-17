"""
components/heatmaps.py — Professional Football Pitch Map System v2
Maps:
  1. Touch Map — dot-based with zone grid overlay
  2. Zone Occupancy — zone-segmented with intensity fill + counts
  3. Pass Origins — density with directional context
  4. Reception Map — where team receives, with zone breakdown
  5. Shot Map — xG-sized markers with clear legend
  6. Defensive Map — action-typed scatter with zone structure
  7. Player Season Heatmap — KDE with proper intensity
  8. action_heatmap — backward-compatible KDE
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter

from components.pitch import draw_pitch, draw_half_pitch
from components.charts import CARD_BG, TEXT, MUTED, GOLD, ACCENT_GREEN, ACCENT_BLUE, ACCENT_RED, ACCENT_PURPLE

# ── Zone definitions (6 columns × 3 rows = 18 zones) ─────────────────
ZONE_COLS = [(0, 16.5), (16.5, 33.3), (33.3, 50), (50, 66.6), (66.6, 83.5), (83.5, 100)]
ZONE_ROWS = [(0, 33.3), (33.3, 66.6), (66.6, 100)]
ZONE_NAMES = [
    ["Def L", "Def-Mid L", "Mid L", "Mid-Att L", "Att L", "Box L"],
    ["Def C", "Def-Mid C", "Mid C", "Mid-Att C", "Att C", "Box C"],
    ["Def R", "Def-Mid R", "Mid R", "Mid-Att R", "Att R", "Box R"],
]

# ── Colorscales ───────────────────────────────────────────────────────
CS_HEAT = [
    [0.00, "rgba(10,14,20,0)"], [0.08, "rgba(0,50,140,0.25)"],
    [0.20, "rgba(0,100,210,0.45)"], [0.35, "rgba(0,190,150,0.58)"],
    [0.50, "rgba(200,220,0,0.68)"], [0.65, "rgba(255,180,0,0.78)"],
    [0.80, "rgba(255,100,20,0.88)"], [0.92, "rgba(255,40,20,0.94)"],
    [1.00, "rgba(200,0,0,0.98)"],
]


def _add_zone_grid(fig, line_color="rgba(255,255,255,0.12)", lw=0.8):
    """Add 18-zone grid lines to a pitch figure."""
    for x0, x1 in ZONE_COLS:
        if x0 > 0:
            fig.add_shape(type="line", x0=x0, y0=0, x1=x0, y1=100,
                          line=dict(color=line_color, width=lw, dash="dot"), layer="above")
    for y0, y1 in ZONE_ROWS:
        if y0 > 0:
            fig.add_shape(type="line", x0=0, y0=y0, x1=100, y1=y0,
                          line=dict(color=line_color, width=lw, dash="dot"), layer="above")


def _kde(x, y, n_bins=28, sigma=3.5):
    """Compute normalized KDE."""
    if len(x) == 0:
        return np.zeros((n_bins, n_bins))
    xc = np.clip(x, 0, 100); yc = np.clip(y, 0, 100)
    H, _, _ = np.histogram2d(xc, yc, bins=[np.linspace(0, 100, n_bins+1), np.linspace(0, 100, n_bins+1)])
    H = gaussian_filter(H.astype(float), sigma=sigma)
    if H.max() > 0:
        H = H / H.max()
    return H


def _add_kde_trace(fig, H, colorscale=CS_HEAT, bar_title="Intensity", show_bar=True):
    n = H.shape[0]
    fig.add_trace(go.Heatmap(
        z=H.T, x0=0, dx=100/n, y0=0, dy=100/n,
        colorscale=colorscale, showscale=show_bar, zmin=0, zmax=1,
        colorbar=dict(title=bar_title, tickfont=dict(color=TEXT, size=8),
                      titlefont=dict(color=TEXT, size=9), len=0.4,
                      tickvals=[0, 0.5, 1], ticktext=["Low", "Med", "High"]) if show_bar else None,
        hovertemplate="x=%{x:.0f}, y=%{y:.0f}<br>%{z:.2f}<extra></extra>",
    ))


# ══════════════════════════════════════════════════════════════════════════
#  1. TOUCH MAP — Dot-based with zone grid
# ══════════════════════════════════════════════════════════════════════════
def touch_heatmap(match_data, team_name=None, height=460):
    """Each touch as a dot on pitch with zone grid overlay."""
    fig = draw_pitch(line_col="rgba(255,255,255,0.40)")
    _add_zone_grid(fig, "rgba(255,255,255,0.10)")

    df = match_data.dropna(subset=["x", "y"]).copy()
    if team_name:
        df = df[df["team_name"] == team_name]
    if df.empty:
        fig.update_layout(height=height)
        return fig

    # Color by zone (x-based thirds)
    def _zone_color(x):
        if x < 33.3: return "rgba(0,143,251,0.55)"      # Defensive — blue
        elif x < 66.6: return "rgba(255,215,0,0.50)"     # Middle — gold
        else: return "rgba(0,227,150,0.55)"               # Attacking — green

    colors = [_zone_color(x) for x in df["x"].values]

    fig.add_trace(go.Scatter(
        x=df["x"], y=df["y"], mode="markers",
        marker=dict(size=4, color=colors, opacity=0.6,
                    line=dict(width=0)),
        showlegend=False,
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} %{customdata[2]}'<extra></extra>",
        customdata=list(zip(
            df["player_name"].fillna("").values,
            df["event"].values,
            df["time_min"].fillna(0).astype(int).values,
        )),
    ))

    # Zone count annotations
    for ci, (x0, x1) in enumerate(ZONE_COLS):
        for ri, (y0, y1) in enumerate(ZONE_ROWS):
            cnt = len(df[(df["x"] >= x0) & (df["x"] < x1) & (df["y"] >= y0) & (df["y"] < y1)])
            if cnt > 0:
                fig.add_annotation(
                    x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=str(cnt),
                    font=dict(color="rgba(255,255,255,0.25)", size=9, family="Inter"),
                    showarrow=False,
                )

    # Legend
    for label, color in [("Def Third", "rgba(0,143,251,0.7)"), ("Mid Third", "rgba(255,215,0,0.7)"), ("Att Third", "rgba(0,227,150,0.7)")]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
                                  marker=dict(size=7, color=color), name=label))

    fig.update_layout(height=height, legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center", font=dict(size=9, color=TEXT)))
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  2. ZONE OCCUPANCY — Zone-segmented with tactical context
# ══════════════════════════════════════════════════════════════════════════
def zone_occupancy_heatmap(match_data, team_name=None, height=480):
    """Zone occupancy with intensity fill, counts, labels, and third-split summary."""
    fig = draw_pitch(line_col="rgba(255,255,255,0.40)")

    df = match_data.dropna(subset=["x", "y"]).copy()
    if team_name:
        df = df[df["team_name"] == team_name]
    if df.empty:
        fig.update_layout(height=height)
        return fig

    weights = df["event"].map({
        "Pass": 2.0, "Ball touch": 2.0, "Ball recovery": 1.0,
        "Take On": 1.5, "Tackle": 0.5, "Interception": 0.5,
    }).fillna(0.3)

    total_weight = weights.sum()
    zone_vals = []
    max_val = 1
    for ci, (x0, x1) in enumerate(ZONE_COLS):
        for ri, (y0, y1) in enumerate(ZONE_ROWS):
            mask = (df["x"] >= x0) & (df["x"] < x1) & (df["y"] >= y0) & (df["y"] < y1)
            val = weights[mask].sum()
            raw = mask.sum()
            zone_vals.append((x0, y0, x1, y1, val, raw, ci, ri))
            max_val = max(max_val, val)

    # Draw zones
    for x0, y0, x1, y1, val, raw, ci, ri in zone_vals:
        intensity = val / max_val
        if intensity < 0.2:
            c = f"rgba(0,60,140,{max(intensity * 2, 0.02)})"
        elif intensity < 0.4:
            c = f"rgba(0,150,200,{0.15 + intensity * 0.5})"
        elif intensity < 0.6:
            c = f"rgba(200,200,0,{0.25 + intensity * 0.4})"
        elif intensity < 0.8:
            c = f"rgba(255,150,0,{0.35 + intensity * 0.3})"
        else:
            c = f"rgba(255,50,20,{0.45 + intensity * 0.3})"

        fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1,
                      fillcolor=c, line=dict(color="rgba(255,255,255,0.10)", width=0.6), layer="below")

        pct = round(val / total_weight * 100) if total_weight > 0 else 0
        label = ZONE_NAMES[ri][ci]
        if pct >= 1:
            fig.add_annotation(x=(x0+x1)/2, y=(y0+y1)/2,
                               text=f"<b>{pct}%</b><br><span style='font-size:7px'>{label}</span>",
                               font=dict(color="rgba(255,255,255,0.55)" if intensity > 0.12 else "rgba(255,255,255,0.2)",
                                         size=9, family="Inter"),
                               showarrow=False, align="center")

    _add_zone_grid(fig, "rgba(255,255,255,0.15)", 1.0)

    # Third splits summary
    def_w = sum(v[4] for v in zone_vals if v[6] < 2)
    mid_w = sum(v[4] for v in zone_vals if 2 <= v[6] < 4)
    att_w = sum(v[4] for v in zone_vals if v[6] >= 4)
    tw = max(def_w + mid_w + att_w, 1)
    # Left / Center / Right
    left_w = sum(v[4] for v in zone_vals if v[7] == 2)
    cent_w = sum(v[4] for v in zone_vals if v[7] == 1)
    right_w = sum(v[4] for v in zone_vals if v[7] == 0)
    lw = max(left_w + cent_w + right_w, 1)

    fig.add_annotation(x=50, y=-6,
                       text=(f"Thirds → Def: {round(def_w/tw*100)}%  Mid: {round(mid_w/tw*100)}%  Att: {round(att_w/tw*100)}%"
                             f"   |   Lanes → L: {round(left_w/lw*100)}%  C: {round(cent_w/lw*100)}%  R: {round(right_w/lw*100)}%"),
                       font=dict(color=MUTED, size=8), showarrow=False)

    # Top 3 zones
    sorted_zones = sorted(zone_vals, key=lambda z: -z[4])[:3]
    top_names = [ZONE_NAMES[z[7]][z[6]] for z in sorted_zones]
    fig.add_annotation(x=50, y=-10,
                       text=f"Top zones: {', '.join(top_names)}",
                       font=dict(color="rgba(255,215,0,0.5)", size=8), showarrow=False)

    fig.update_layout(height=height, yaxis=dict(range=[-14, 105]))
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  3. PASS ORIGINS — Where passes start, with success overlay
# ══════════════════════════════════════════════════════════════════════════
def pass_origin_heatmap(match_data, team_name=None, height=460):
    """Pass origin map with success/fail distinction and zone grid."""
    fig = draw_pitch(line_col="rgba(255,255,255,0.40)")
    _add_zone_grid(fig, "rgba(255,255,255,0.08)")

    df = match_data[match_data["event"] == "Pass"].dropna(subset=["x", "y"]).copy()
    if team_name:
        df = df[df["team_name"] == team_name]
    if df.empty:
        fig.update_layout(height=height)
        return fig

    # Successful passes
    succ = df[df["outcome"] == 1]
    fail = df[df["outcome"] == 0]

    fig.add_trace(go.Scatter(
        x=succ["x"], y=succ["y"], mode="markers", name=f"Successful ({len(succ)})",
        marker=dict(size=4, color="rgba(255,215,0,0.45)", symbol="circle", line=dict(width=0)),
        hovertemplate="%{customdata[0]}<br>%{customdata[1]}'<extra>✓</extra>",
        customdata=list(zip(succ["player_name"].fillna("").values, succ["time_min"].fillna(0).astype(int).values)),
    ))
    fig.add_trace(go.Scatter(
        x=fail["x"], y=fail["y"], mode="markers", name=f"Failed ({len(fail)})",
        marker=dict(size=3.5, color="rgba(255,69,96,0.45)", symbol="x", line=dict(width=0)),
        hovertemplate="%{customdata[0]}<br>%{customdata[1]}'<extra>✗</extra>",
        customdata=list(zip(fail["player_name"].fillna("").values, fail["time_min"].fillna(0).astype(int).values)),
    ))

    # Pass accuracy by zone annotation
    for ci, (x0, x1) in enumerate(ZONE_COLS):
        for ri, (y0, y1) in enumerate(ZONE_ROWS):
            zone_p = df[(df["x"]>=x0)&(df["x"]<x1)&(df["y"]>=y0)&(df["y"]<y1)]
            if len(zone_p) >= 5:
                acc = round(zone_p["outcome"].mean() * 100)
                fig.add_annotation(x=(x0+x1)/2, y=(y0+y1)/2, text=f"{acc}%",
                                   font=dict(color="rgba(255,255,255,0.3)", size=8), showarrow=False)

    fig.update_layout(height=height, legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center", font=dict(size=9, color=TEXT)))
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  4. RECEPTION MAP — Zone-structured with lane/third analysis
# ══════════════════════════════════════════════════════════════════════════
def reception_heatmap(match_data, team_name=None, height=480):
    """Where the team receives passes — zone-segmented with tactical labels."""
    fig = draw_pitch(line_col="rgba(255,255,255,0.40)")

    df = match_data[(match_data["event"] == "Pass") & (match_data["outcome"] == 1)].copy()
    df = df.dropna(subset=["Pass End X", "Pass End Y"])
    if team_name:
        df = df[df["team_name"] == team_name]
    if df.empty:
        fig.update_layout(height=height)
        return fig

    total = len(df)

    # Define 5 attacking lanes (y-based) × 3 thirds (x-based)
    lanes = [("Wide L", 66.6, 100), ("Half-Space L", 50, 66.6), ("Central", 33.3, 50),
             ("Half-Space R", 16.6, 33.3), ("Wide R", 0, 16.6)]
    thirds = [("Def 3rd", 0, 33.3), ("Mid 3rd", 33.3, 66.6), ("Att 3rd", 66.6, 100)]

    # Compute zone intensities and draw filled rectangles
    zone_data = []
    max_cnt = 1
    for tname, tx0, tx1 in thirds:
        for lname, ly0, ly1 in lanes:
            mask = ((df["Pass End X"] >= tx0) & (df["Pass End X"] < tx1) &
                    (df["Pass End Y"] >= ly0) & (df["Pass End Y"] < ly1))
            cnt = mask.sum()
            zone_data.append((tx0, ly0, tx1, ly1, cnt, tname, lname))
            max_cnt = max(max_cnt, cnt)

    for tx0, ly0, tx1, ly1, cnt, tname, lname in zone_data:
        intensity = cnt / max_cnt
        if intensity < 0.15:
            c = f"rgba(0,60,140,{max(intensity * 1.5, 0.02)})"
        elif intensity < 0.35:
            c = f"rgba(0,150,220,{0.12 + intensity * 0.6})"
        elif intensity < 0.55:
            c = f"rgba(180,210,0,{0.20 + intensity * 0.4})"
        elif intensity < 0.75:
            c = f"rgba(255,160,0,{0.30 + intensity * 0.35})"
        else:
            c = f"rgba(255,50,20,{0.40 + intensity * 0.3})"

        fig.add_shape(type="rect", x0=tx0, y0=ly0, x1=tx1, y1=ly1,
                      fillcolor=c, line=dict(color="rgba(255,255,255,0.10)", width=0.6), layer="below")

        # Zone count + percentage
        pct = round(cnt / total * 100) if total > 0 else 0
        if cnt > 0:
            fig.add_annotation(x=(tx0+tx1)/2, y=(ly0+ly1)/2,
                               text=f"{cnt}<br><span style='font-size:7px'>{pct}%</span>",
                               font=dict(color="rgba(255,255,255,0.55)" if intensity > 0.1 else "rgba(255,255,255,0.2)",
                                         size=10, family="Inter"),
                               showarrow=False, align="center")

    # Lane labels on right edge
    for lname, ly0, ly1 in lanes:
        fig.add_annotation(x=102, y=(ly0+ly1)/2, text=lname, font=dict(color=MUTED, size=7), showarrow=False, xanchor="left")

    # Third labels on top
    for tname, tx0, tx1 in thirds:
        fig.add_annotation(x=(tx0+tx1)/2, y=103, text=tname, font=dict(color=MUTED, size=8), showarrow=False)

    # Summary stats
    ft = len(df[df["Pass End X"] >= 66.6])
    central = len(df[(df["Pass End Y"] >= 33.3) & (df["Pass End Y"] < 66.6)])
    wide = total - central
    fig.add_annotation(x=50, y=-6,
                       text=f"Total: {total}  |  Att 3rd: {ft} ({round(ft/total*100)}%)  |  Central: {round(central/total*100)}%  |  Wide: {round(wide/total*100)}%",
                       font=dict(color=MUTED, size=8), showarrow=False)

    # Zone grid
    _add_zone_grid(fig, "rgba(255,255,255,0.08)")

    fig.update_layout(height=height, xaxis=dict(range=[-5, 108]), yaxis=dict(range=[-10, 108]))
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  5. SHOT ZONE PROFILE — aggregate spatial shooting pattern (NOT event-level)
# ══════════════════════════════════════════════════════════════════════════
def shot_heatmap(match_data, team_name=None, height=460):
    """
    Zone-based shot profile — shows WHERE shots come from with zone counts,
    conversion rates, and xG totals. Distinct from the event-level shot map.
    """
    from components.report_engine import _xg_from_distance

    fig = draw_half_pitch(side="right")

    shots = match_data[match_data["event"].isin(["Goal", "Miss", "Post", "Saved Shot"])].copy()
    shots = shots.dropna(subset=["x", "y"])
    if team_name:
        shots = shots[shots["team_name"] == team_name]
    if shots.empty:
        fig.update_layout(height=height)
        return fig

    # Compute xG
    xg_list = []
    for _, s in shots.iterrows():
        xg_list.append(_xg_from_distance(s["x"], s["y"],
                        s.get("Head") == "Si" if "Head" in s.index else False,
                        s.get("Big Chance") == "Si" if "Big Chance" in s.index else False))
    shots = shots.copy()
    shots["xg"] = xg_list

    # Define shot zones (relative to goal at x=100)
    shot_zones = [
        ("6-yard box", 94.5, 100, 36.8, 63.2),
        ("Penalty area C", 83.5, 94.5, 30, 70),
        ("Penalty area L", 83.5, 94.5, 70, 80),
        ("Penalty area R", 83.5, 94.5, 20, 30),
        ("Edge of box", 75, 83.5, 21, 79),
        ("Outside box", 60, 75, 15, 85),
        ("Long range", 50, 60, 10, 90),
    ]

    total_shots = len(shots)
    total_goals = len(shots[shots["event"] == "Goal"])
    total_xg = shots["xg"].sum()

    for zname, x0, x1, y0, y1 in shot_zones:
        zdf = shots[(shots["x"] >= x0) & (shots["x"] < x1) & (shots["y"] >= y0) & (shots["y"] < y1)]
        cnt = len(zdf)
        goals = len(zdf[zdf["event"] == "Goal"])
        xg_sum = zdf["xg"].sum()

        if cnt == 0:
            continue

        # Intensity by shot count
        intensity = min(cnt / max(total_shots * 0.4, 1), 1.0)
        if goals > 0:
            c = f"rgba(0,227,150,{0.20 + intensity * 0.5})"
        elif cnt >= 3:
            c = f"rgba(255,180,0,{0.15 + intensity * 0.4})"
        else:
            c = f"rgba(0,143,251,{0.10 + intensity * 0.3})"

        fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1,
                      fillcolor=c, line=dict(color="rgba(255,255,255,0.15)", width=0.8), layer="below")

        conv = round(goals / cnt * 100) if cnt > 0 else 0
        fig.add_annotation(
            x=(x0+x1)/2, y=(y0+y1)/2,
            text=f"<b>{cnt}</b> shots<br>{goals}G · {xg_sum:.1f}xG<br>{conv}% conv",
            font=dict(color="rgba(255,255,255,0.75)" if cnt >= 2 else "rgba(255,255,255,0.4)",
                      size=8, family="Inter"),
            showarrow=False, align="center",
        )

    # Summary
    conv_rate = round(total_goals / max(total_shots, 1) * 100)
    fig.add_annotation(x=75, y=-6,
                       text=f"Total: {total_shots} shots · {total_goals} goals · {total_xg:.1f} xG · {conv_rate}% conversion",
                       font=dict(color=TEXT, size=9), showarrow=False)

    fig.update_layout(height=height, yaxis=dict(range=[-10, 105]))
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  6. DEFENSIVE MAP — Action-typed scatter with zone structure
# ══════════════════════════════════════════════════════════════════════════
def defensive_heatmap(match_data, team_name=None, height=460):
    """Defensive actions by type with zone grid overlay."""
    fig = draw_pitch(line_col="rgba(255,255,255,0.40)")
    _add_zone_grid(fig, "rgba(255,255,255,0.08)")

    actions = {
        "Tackle":        {"color": ACCENT_GREEN, "symbol": "circle",       "size": 8},
        "Interception":  {"color": ACCENT_BLUE,  "symbol": "diamond",      "size": 8},
        "Ball recovery": {"color": GOLD,         "symbol": "triangle-up",  "size": 7},
        "Clearance":     {"color": ACCENT_PURPLE, "symbol": "square",      "size": 6},
    }

    df = match_data.dropna(subset=["x", "y"]).copy()
    if team_name:
        df = df[df["team_name"] == team_name]

    total = 0
    for evt, style in actions.items():
        edf = df[df["event"] == evt]
        if edf.empty:
            continue
        total += len(edf)

        # Won vs lost
        won = edf[edf["outcome"] == 1]
        lost = edf[edf["outcome"] == 0]

        if not won.empty:
            fig.add_trace(go.Scatter(
                x=won["x"], y=won["y"], mode="markers",
                marker=dict(size=style["size"], color=style["color"], symbol=style["symbol"],
                            line=dict(width=0.8, color="#fff"), opacity=0.8),
                name=f"{evt} Won ({len(won)})",
                customdata=list(zip(won["player_name"].fillna("").values, won["time_min"].fillna(0).astype(int).values)),
                hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}'<extra>%{fullData.name}</extra>",
            ))
        if not lost.empty:
            fig.add_trace(go.Scatter(
                x=lost["x"], y=lost["y"], mode="markers",
                marker=dict(size=style["size"] - 1, color=style["color"], symbol=style["symbol"],
                            line=dict(width=0.8, color=style["color"]), opacity=0.3),
                name=f"{evt} Lost ({len(lost)})",
                customdata=list(zip(lost["player_name"].fillna("").values, lost["time_min"].fillna(0).astype(int).values)),
                hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}'<extra>%{fullData.name}</extra>",
            ))

    # Defensive line annotation
    def_events = df[df["event"].isin(["Tackle", "Interception", "Ball recovery"])]
    if not def_events.empty:
        avg_x = def_events["x"].mean()
        fig.add_vline(x=avg_x, line_dash="dash", line_color="rgba(255,69,96,0.4)", line_width=1.5)
        fig.add_annotation(x=avg_x, y=102, text=f"Avg Def Line: {avg_x:.0f}",
                           font=dict(color=ACCENT_RED, size=9), showarrow=False)

    fig.update_layout(height=height,
                      legend=dict(orientation="h", y=1.06, x=0.5, xanchor="center", font=dict(size=8, color=TEXT),
                                  itemsizing="constant"))
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  7. PLAYER SEASON HEATMAP — KDE with proper intensity
# ══════════════════════════════════════════════════════════════════════════
def player_season_heatmap(df, player_id, height=460):
    fig = draw_pitch(line_col="rgba(255,255,255,0.35)")
    pdf = df[df["player_id"] == player_id].dropna(subset=["x", "y"])
    if pdf.empty:
        fig.update_layout(height=height)
        return fig
    H = _kde(pdf["x"].values, pdf["y"].values, sigma=4.0)
    _add_kde_trace(fig, H, CS_HEAT, bar_title="Activity")
    fig.update_layout(height=height)
    return fig


# ══════════════════════════════════════════════════════════════════════════
#  8. BACKWARD-COMPATIBLE action_heatmap
# ══════════════════════════════════════════════════════════════════════════
def action_heatmap(match_data, team_name=None, event_types=None, height=460):
    fig = draw_pitch(line_col="rgba(255,255,255,0.35)")
    df = match_data.dropna(subset=["x", "y"]).copy()
    if team_name:
        df = df[df["team_name"] == team_name]
    if event_types:
        df = df[df["event"].isin(event_types)]
    if df.empty:
        fig.update_layout(height=height)
        return fig
    H = _kde(df["x"].values, df["y"].values)
    _add_kde_trace(fig, H, CS_HEAT)
    fig.update_layout(height=height)
    return fig
