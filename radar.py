"""
components/radar.py — Position-Specific Player Radar System
Features:
  - 8 position-group KPI templates (GK, CB, FB/WB, DM, CM, AM, Winger, ST)
  - Offensive vs Defensive split view
  - Per-90-minutes normalization
  - Comparison vs positional average
  - Comparison vs another player
  - Custom metric selection
"""

import plotly.graph_objects as go
import numpy as np
import pandas as pd

from components.charts import CARD_BG, GRID, TEXT, MUTED, GOLD, ACCENT_GREEN, ACCENT_BLUE, ACCENT_RED

# ══════════════════════════════════════════════════════════════════════════
#  POSITION GROUP DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════
POSITION_GROUPS = {
    "GK":     ["GK"],
    "CB":     ["CB"],
    "FB/WB":  ["LB", "RB", "LWB", "RWB"],
    "DM":     ["CDM"],
    "CM":     ["CM", "MC"],
    "AM":     ["CAM", "SS"],
    "Winger": ["LW", "RW", "LM", "RM"],
    "ST":     ["CF"],
}

def get_position_group(position: str) -> str:
    for group, positions in POSITION_GROUPS.items():
        if position in positions:
            return group
    return "CM"  # Default fallback


# ══════════════════════════════════════════════════════════════════════════
#  POSITION-SPECIFIC KPI TEMPLATES
#  Each metric: (display_name, compute_key, category, higher_is_better)
# ══════════════════════════════════════════════════════════════════════════
RADAR_TEMPLATES = {
    "GK": {
        "metrics": [
            ("Saves", "saves_p90", "defensive", True),
            ("Save %", "save_pct", "defensive", True),
            ("Clean Sheets", "clean_sheets", "defensive", True),
            ("Distribution", "passes_p90", "buildup", True),
            ("Pass Acc %", "pass_accuracy", "buildup", True),
            ("Long Pass", "long_balls_p90", "buildup", True),
            ("Sweeping", "sweeps_p90", "defensive", True),
            ("Claims", "claims_p90", "defensive", True),
        ],
    },
    "CB": {
        "metrics": [
            ("Tackles", "tackles_p90", "defensive", True),
            ("Interceptions", "interceptions_p90", "defensive", True),
            ("Clearances", "clearances_p90", "defensive", True),
            ("Aerials Won", "aerials_won_p90", "defensive", True),
            ("Blocks", "blocks_p90", "defensive", True),
            ("Pass Acc %", "pass_accuracy", "buildup", True),
            ("Prog Passes", "prog_passes_p90", "buildup", True),
            ("Recoveries", "recoveries_p90", "defensive", True),
        ],
    },
    "FB/WB": {
        "metrics": [
            ("Crosses", "crosses_p90", "offensive", True),
            ("Prog Passes", "prog_passes_p90", "offensive", True),
            ("Prog Carries", "prog_carries_p90", "offensive", True),
            ("Key Passes", "key_passes_p90", "offensive", True),
            ("Tackles", "tackles_p90", "defensive", True),
            ("Interceptions", "interceptions_p90", "defensive", True),
            ("Recoveries", "recoveries_p90", "defensive", True),
            ("Aerials Won", "aerials_won_p90", "defensive", True),
        ],
    },
    "DM": {
        "metrics": [
            ("Tackles", "tackles_p90", "defensive", True),
            ("Interceptions", "interceptions_p90", "defensive", True),
            ("Recoveries", "recoveries_p90", "defensive", True),
            ("Pass Acc %", "pass_accuracy", "buildup", True),
            ("Prog Passes", "prog_passes_p90", "buildup", True),
            ("Aerials Won", "aerials_won_p90", "defensive", True),
            ("Ball Losses", "ball_losses_p90", "defensive", False),
            ("Fouls", "fouls_p90", "defensive", False),
        ],
    },
    "CM": {
        "metrics": [
            ("Goals", "goals_p90", "offensive", True),
            ("Assists", "assists_p90", "offensive", True),
            ("Key Passes", "key_passes_p90", "offensive", True),
            ("Prog Passes", "prog_passes_p90", "buildup", True),
            ("Prog Carries", "prog_carries_p90", "offensive", True),
            ("Pass Acc %", "pass_accuracy", "buildup", True),
            ("Tackles", "tackles_p90", "defensive", True),
            ("Interceptions", "interceptions_p90", "defensive", True),
        ],
    },
    "AM": {
        "metrics": [
            ("Goals", "goals_p90", "offensive", True),
            ("Assists", "assists_p90", "offensive", True),
            ("Shots", "shots_p90", "offensive", True),
            ("Key Passes", "key_passes_p90", "offensive", True),
            ("Dribbles Won", "dribbles_won_p90", "offensive", True),
            ("Prog Carries", "prog_carries_p90", "offensive", True),
            ("Through Balls", "through_balls_p90", "offensive", True),
            ("Recoveries", "recoveries_p90", "defensive", True),
        ],
    },
    "Winger": {
        "metrics": [
            ("Goals", "goals_p90", "offensive", True),
            ("Assists", "assists_p90", "offensive", True),
            ("Crosses", "crosses_p90", "offensive", True),
            ("Dribbles Won", "dribbles_won_p90", "offensive", True),
            ("Shots", "shots_p90", "offensive", True),
            ("Key Passes", "key_passes_p90", "offensive", True),
            ("Prog Carries", "prog_carries_p90", "offensive", True),
            ("Recoveries", "recoveries_p90", "defensive", True),
        ],
    },
    "ST": {
        "metrics": [
            ("Goals", "goals_p90", "offensive", True),
            ("xG", "xg_p90", "offensive", True),
            ("Shots", "shots_p90", "offensive", True),
            ("Shot Acc %", "shot_accuracy", "offensive", True),
            ("Aerials Won", "aerials_won_p90", "offensive", True),
            ("Hold-up", "hold_up_p90", "offensive", True),
            ("Assists", "assists_p90", "offensive", True),
            ("Pressing", "pressing_p90", "defensive", True),
        ],
    },
}

# All available metrics for custom selection
ALL_METRICS = [
    ("Goals", "goals_p90"), ("Assists", "assists_p90"),
    ("Shots", "shots_p90"), ("Shot Accuracy %", "shot_accuracy"),
    ("xG", "xg_p90"), ("Key Passes", "key_passes_p90"),
    ("Passes", "passes_p90"), ("Pass Accuracy %", "pass_accuracy"),
    ("Prog Passes", "prog_passes_p90"), ("Prog Carries", "prog_carries_p90"),
    ("Crosses", "crosses_p90"), ("Through Balls", "through_balls_p90"),
    ("Dribbles Won", "dribbles_won_p90"), ("Dribble %", "dribble_pct"),
    ("Tackles", "tackles_p90"), ("Interceptions", "interceptions_p90"),
    ("Recoveries", "recoveries_p90"), ("Clearances", "clearances_p90"),
    ("Aerials Won", "aerials_won_p90"), ("Aerial %", "aerial_pct"),
    ("Ball Losses", "ball_losses_p90"), ("Fouls", "fouls_p90"),
]


# ══════════════════════════════════════════════════════════════════════════
#  COMPUTE RADAR METRICS FROM EVENT DATA
# ══════════════════════════════════════════════════════════════════════════
def compute_player_radar_stats(df: pd.DataFrame, player_id, team_name: str = None) -> dict:
    """
    Compute all radar-relevant metrics for a player from event data.
    Returns per-90 normalized values where applicable.
    """
    from components.report_engine import _xg_from_distance

    pdf = df[df["player_id"] == player_id]
    if team_name:
        pdf = pdf[pdf["team_name"] == team_name]
    if pdf.empty:
        return {}

    # Estimate minutes played (approximate: count matches × avg minutes)
    matches = pdf["match_id"].nunique()
    if matches == 0:
        return {}

    # Rough minutes estimate: events span from min_time to max per match
    mins_total = 0
    for mid in pdf["match_id"].unique():
        mdf = pdf[pdf["match_id"] == mid]
        mins_total += max(mdf["time_min"].max(), 1) if not mdf["time_min"].isna().all() else 45
    p90 = max(mins_total / 90, 0.1)

    passes = pdf[pdf["event"] == "Pass"]
    passes_end = passes.dropna(subset=["Pass End X", "x"])
    shots = pdf[pdf["event"].isin(["Goal", "Miss", "Post", "Saved Shot"])]
    goals = pdf[pdf["event"] == "Goal"]
    tackles = pdf[pdf["event"] == "Tackle"]
    intercepts = pdf[pdf["event"] == "Interception"]
    recoveries = pdf[pdf["event"] == "Ball recovery"]
    clearances = pdf[pdf["event"] == "Clearance"]
    aerials = pdf[pdf["event"] == "Aerial"]
    take_ons = pdf[pdf["event"] == "Take On"]
    dispossessed = pdf[pdf["event"] == "Dispossessed"]
    saves = pdf[pdf["event"] == "Save"]
    fouls = pdf[(pdf["event"] == "Foul") & (pdf["outcome"] == 0)]

    # Progressive passes/carries
    prog_passes = passes_end[(passes_end["Pass End X"] - passes_end["x"]) > 10] if len(passes_end) > 0 else pd.DataFrame()
    prog_carries = take_ons[take_ons["outcome"] == 1]

    # xG
    xg = sum(_xg_from_distance(s["x"], s["y"],
             s.get("Head") == "Si" if "Head" in s.index else False,
             s.get("Big Chance") == "Si" if "Big Chance" in s.index else False)
             for _, s in shots.iterrows())

    # Key passes
    kp = 0
    if "Leading to attempt" in passes.columns:
        kp = passes["Leading to attempt"].notna().sum()

    # Crosses / through balls
    crosses = len(passes[passes["Cross"] == "Si"]) if "Cross" in passes.columns else 0
    through_balls = len(passes[passes["Through ball"] == "Si"]) if "Through ball" in passes.columns else 0

    # Assists
    assists = len(pdf[pdf["Assist"] == 16]) if "Assist" in pdf.columns else 0

    # Blocks (challenges/blocked passes)
    blocks = len(pdf[pdf["event"].isin(["Challenge", "Blocked Pass"])])

    # Hold-up play (passes + take-ons in attacking third)
    att_touches = pdf[(pdf["x"].notna()) & (pdf["x"] >= 66.6)]
    hold_up = len(att_touches[att_touches["event"].isin(["Pass", "Take On"])])

    # Pressing actions (tackles + interceptions + recoveries in opponent half)
    pressing = len(pdf[(pdf["event"].isin(["Tackle", "Interception", "Ball recovery"])) &
                       (pdf["x"].notna()) & (pdf["x"] > 50)])

    # Ball losses
    bad_passes = len(passes[passes["outcome"] == 0])
    ball_losses = len(dispossessed) + bad_passes

    # GK specific
    clean_sheets = 0
    if saves is not None and len(saves) > 0:
        # Approximate: matches where team didn't concede
        for mid in pdf["match_id"].unique():
            mdf_all = df[df["match_id"] == mid]
            opp_goals = mdf_all[(mdf_all["event"] == "Goal") & (mdf_all["team_name"] != team_name)]
            if len(opp_goals) == 0:
                clean_sheets += 1

    # Sweeps (keeper actions outside box)
    sweeps = len(pdf[pdf["event"] == "Keeper Sweeper"])
    claims = len(pdf[pdf["event"] == "Claim"])

    return {
        # Raw totals
        "matches": matches, "minutes_est": mins_total, "p90_factor": p90,
        # Per-90 metrics
        "goals_p90": round(len(goals) / p90, 2),
        "assists_p90": round(assists / p90, 2),
        "shots_p90": round(len(shots) / p90, 2),
        "xg_p90": round(xg / p90, 2),
        "passes_p90": round(len(passes) / p90, 1),
        "key_passes_p90": round(kp / p90, 2),
        "prog_passes_p90": round(len(prog_passes) / p90, 2),
        "prog_carries_p90": round(len(prog_carries) / p90, 2),
        "crosses_p90": round(crosses / p90, 2),
        "through_balls_p90": round(through_balls / p90, 2),
        "dribbles_won_p90": round(len(prog_carries) / p90, 2),
        "tackles_p90": round(len(tackles) / p90, 2),
        "interceptions_p90": round(len(intercepts) / p90, 2),
        "recoveries_p90": round(len(recoveries) / p90, 2),
        "clearances_p90": round(len(clearances) / p90, 2),
        "aerials_won_p90": round(len(aerials[aerials["outcome"] == 1]) / p90, 2),
        "blocks_p90": round(blocks / p90, 2),
        "ball_losses_p90": round(ball_losses / p90, 2),
        "fouls_p90": round(len(fouls) / p90, 2),
        "hold_up_p90": round(hold_up / p90, 2),
        "pressing_p90": round(pressing / p90, 2),
        "saves_p90": round(len(saves) / p90, 2),
        "sweeps_p90": round(sweeps / p90, 2),
        "claims_p90": round(claims / p90, 2),
        # Percentage metrics (not per-90)
        "pass_accuracy": round(passes["outcome"].mean() * 100, 1) if len(passes) > 0 else 0,
        "shot_accuracy": round(len(pdf[pdf["event"].isin(["Goal", "Saved Shot"])]) / max(len(shots), 1) * 100, 1),
        "dribble_pct": round(take_ons["outcome"].mean() * 100, 1) if len(take_ons) > 0 else 0,
        "aerial_pct": round(aerials["outcome"].mean() * 100, 1) if len(aerials) > 0 else 0,
        "save_pct": round(saves["outcome"].mean() * 100, 1) if len(saves) > 0 else 0,
        "clean_sheets": clean_sheets,
    }


def compute_positional_averages(df: pd.DataFrame, position_group: str, team_name: str = None) -> dict:
    """Compute average radar stats for all players in a position group."""
    positions = POSITION_GROUPS.get(position_group, [])
    players_df = df[df["position"].isin(positions) & df["player_name"].notna()]
    if team_name:
        players_df = players_df[players_df["team_name"] == team_name]

    player_ids = players_df["player_id"].unique()
    if len(player_ids) == 0:
        return {}

    all_stats = []
    for pid in player_ids[:30]:  # Limit to avoid slow computation
        s = compute_player_radar_stats(df, pid)
        if s and s.get("matches", 0) >= 3:
            all_stats.append(s)

    if not all_stats:
        return {}

    # Average across players
    avg = {}
    for key in all_stats[0]:
        if isinstance(all_stats[0][key], (int, float)):
            vals = [s[key] for s in all_stats if key in s]
            avg[key] = round(sum(vals) / len(vals), 2) if vals else 0
    return avg


# ══════════════════════════════════════════════════════════════════════════
#  RADAR CHART BUILDER
# ══════════════════════════════════════════════════════════════════════════
def build_radar_chart(player_stats: dict, player_name: str, position_group: str,
                      color: str = GOLD, comparison_stats: dict = None,
                      comparison_name: str = None, comparison_color: str = ACCENT_BLUE,
                      mode: str = "full", custom_metrics: list = None) -> go.Figure:
    """
    Build a professional radar chart.
    mode: 'full' (all position metrics), 'offensive', 'defensive', 'custom'
    """
    template = RADAR_TEMPLATES.get(position_group, RADAR_TEMPLATES["CM"])

    if custom_metrics:
        # Use custom metric selection
        metrics = [(name, key, "custom", True) for name, key in custom_metrics]
    elif mode == "offensive":
        metrics = [m for m in template["metrics"] if m[2] in ("offensive", "buildup")]
    elif mode == "defensive":
        metrics = [m for m in template["metrics"] if m[2] == "defensive"]
    else:
        metrics = template["metrics"]

    if not metrics:
        metrics = template["metrics"]

    labels = [m[0] for m in metrics]
    keys = [m[1] for m in metrics]
    inverted = [not m[3] for m in metrics]  # Lower is better

    # Get values
    values = [player_stats.get(k, 0) for k in keys]

    # For inverted metrics (ball losses, fouls), flip for radar display
    # Higher on radar should always = better
    display_values = []
    for v, inv in zip(values, inverted):
        if inv and v > 0:
            display_values.append(max(0, 10 - v))  # Invert: less = more radar area
        else:
            display_values.append(v)

    # Normalize to 0-100 scale using comparison or sensible defaults
    if comparison_stats:
        # Normalize relative to comparison
        max_vals = [max(abs(display_values[i]), abs(comparison_stats.get(keys[i], 0.01)), 0.01)
                    for i in range(len(keys))]
    else:
        max_vals = [max(abs(v), 0.01) for v in display_values]

    norm_values = [min(v / m * 80 + 10, 100) for v, m in zip(display_values, max_vals)]

    fig = go.Figure()

    # Player trace
    r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    fig.add_trace(go.Scatterpolar(
        r=norm_values + [norm_values[0]],
        theta=labels + [labels[0]],
        fill="toself",
        fillcolor=f"rgba({r},{g},{b},0.25)",
        line=dict(color=color, width=2.5),
        name=player_name,
        customdata=values + [values[0]],
        hovertemplate="<b>%{theta}</b><br>%{customdata:.2f}<extra>" + player_name + "</extra>",
    ))

    # Comparison trace
    if comparison_stats and comparison_name:
        comp_values = [comparison_stats.get(k, 0) for k in keys]
        comp_display = []
        for v, inv in zip(comp_values, inverted):
            if inv and v > 0:
                comp_display.append(max(0, 10 - v))
            else:
                comp_display.append(v)
        comp_norm = [min(v / m * 80 + 10, 100) for v, m in zip(comp_display, max_vals)]

        rc, gc, bc = int(comparison_color[1:3], 16), int(comparison_color[3:5], 16), int(comparison_color[5:7], 16)
        fig.add_trace(go.Scatterpolar(
            r=comp_norm + [comp_norm[0]],
            theta=labels + [labels[0]],
            fill="toself",
            fillcolor=f"rgba({rc},{gc},{bc},0.12)",
            line=dict(color=comparison_color, width=2, dash="dot"),
            name=comparison_name,
            customdata=comp_values + [comp_values[0]],
            hovertemplate="<b>%{theta}</b><br>%{customdata:.2f}<extra>" + comparison_name + "</extra>",
        ))

    fig.update_layout(
        polar=dict(
            bgcolor=CARD_BG,
            radialaxis=dict(
                visible=True, gridcolor=GRID, tickfont=dict(color=MUTED, size=8),
                range=[0, 105], showticklabels=False,
            ),
            angularaxis=dict(tickfont=dict(color=TEXT, size=10), gridcolor=GRID),
        ),
        paper_bgcolor=CARD_BG, font=dict(color=TEXT),
        height=420, margin=dict(l=60, r=60, t=35, b=35),
        legend=dict(orientation="h", y=1.08, xanchor="center", x=0.5, font=dict(size=10)),
        showlegend=True,
    )
    return fig
