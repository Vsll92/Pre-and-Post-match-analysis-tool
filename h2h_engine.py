"""
components/h2h_engine.py — Head-to-Head Analysis Engine & Page Builder
Implements the full H2H specification:
  1. Matchup Snapshot (record, xG, possession, PPDA, etc.)
  2. Style Clash (side-by-side tactical profiles)
  3. Attacking Comparison (shots, box entries, xG by zone)
  4. Defensive Comparison (xG conceded, regain zones)
  5. Transition Battle (fast-break xG, turnovers)
  6. Territory & Zone Maps (heatmaps, entry zones)
  7. Set-Piece H2H
  8. Key Player Influence (top 3 per team)
  9. Coaching Summary (edges, dangers, patterns)
"""

import pandas as pd
import numpy as np
from dash import dcc, html
import plotly.graph_objects as go

from data_loader import (
    load_league_data, get_match_list, get_match_data, get_teams,
    get_head_to_head, get_team_results, compute_league_table,
    short, team_color, get_logo_base64, DEFAULT_CLUB,
)
from components.report_engine import (
    compute_team_profile, _xg_from_distance, _safe_pct, _safe_div,
    SHOT_EVENTS, FINAL_THIRD_X, MID_THIRD_X, BOX_X, BOX_Y_LO, BOX_Y_HI,
)
from components.heatmaps import action_heatmap
from components.charts import (
    shot_map, defensive_map, pass_network,
    BG, CARD_BG, GRID, TEXT, MUTED, GOLD, GOLD_DIM,
    ACCENT_GREEN, ACCENT_BLUE, ACCENT_RED, ACCENT_PURPLE, _tmpl,
)

# ══════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════
def _logo(team, size=36):
    src = get_logo_base64(team)
    if src:
        return html.Img(src=src, style={"width": f"{size}px", "height": f"{size}px", "objectFit": "contain"})
    return html.Span(short(team)[:3], style={"fontWeight": "700"})

def _card(title, children, s=None):
    return html.Div(className="card", style=s or {}, children=[
        html.Div(title, className="card-t") if title else None,
        *(children if isinstance(children, list) else [children]),
    ])

def _kpi(val, label, color=GOLD, small=True):
    sz = "18px" if small else "24px"
    return html.Div(className="kpi", children=[
        html.Div(str(val), className="kpi-v", style={"color": color, "fontSize": sz}),
        html.Div(label, className="kpi-l"),
    ])

def _section(num, title, sub=""):
    return html.Div(style={"marginBottom": "14px", "paddingBottom": "8px", "borderBottom": f"1px solid {GOLD}33"}, children=[
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "10px"}, children=[
            html.Span(str(num), style={"fontFamily": "Orbitron", "fontWeight": "900", "fontSize": "18px", "color": GOLD,
                                        "background": f"{GOLD}15", "borderRadius": "8px", "width": "32px", "height": "32px",
                                        "display": "inline-flex", "alignItems": "center", "justifyContent": "center"}),
            html.Div([html.Div(title, style={"fontWeight": "700", "fontSize": "15px", "color": "#fff"}),
                       html.Div(sub, style={"fontSize": "11px", "color": MUTED}) if sub else None]),
        ]),
    ])

def _vs_bar(label, va, vb, ca, cb, fmt="{:.0f}", higher_better=True):
    """Mirrored comparison bar — value A vs value B."""
    va_f = fmt.format(va) if isinstance(va, (int, float)) else str(va)
    vb_f = fmt.format(vb) if isinstance(vb, (int, float)) else str(vb)
    mx = max(abs(va), abs(vb), 0.01)
    pa = abs(va) / mx * 100
    pb = abs(vb) / mx * 100
    # Highlight winner
    a_better = (va > vb) if higher_better else (va < vb)
    b_better = not a_better and va != vb
    return html.Div(style={"marginBottom": "6px"}, children=[
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "6px", "fontSize": "11px"}, children=[
            html.Span(va_f, style={"width": "45px", "textAlign": "right", "fontWeight": "700" if a_better else "400",
                                    "color": ca if a_better else MUTED, "fontFamily": "Orbitron, monospace", "fontSize": "12px"}),
            html.Div(style={"flex": "1", "display": "flex", "height": "12px", "borderRadius": "3px", "overflow": "hidden", "gap": "2px"}, children=[
                html.Div(style={"flex": "1", "display": "flex", "justifyContent": "flex-end"}, children=[
                    html.Div(style={"width": f"{pa}%", "background": f"linear-gradient(90deg, transparent, {ca}{'cc' if a_better else '55'})", "borderRadius": "3px 0 0 3px", "minWidth": "2px"}),
                ]),
                html.Div(style={"flex": "1"}, children=[
                    html.Div(style={"width": f"{pb}%", "background": f"linear-gradient(90deg, {cb}{'cc' if b_better else '55'}, transparent)", "borderRadius": "0 3px 3px 0", "minWidth": "2px", "height": "100%"}),
                ]),
            ]),
            html.Span(vb_f, style={"width": "45px", "fontWeight": "700" if b_better else "400",
                                    "color": cb if b_better else MUTED, "fontFamily": "Orbitron, monospace", "fontSize": "12px"}),
        ]),
        html.Div(label, style={"textAlign": "center", "fontSize": "9px", "color": MUTED, "textTransform": "uppercase", "letterSpacing": "0.5px"}),
    ])

def _edge_badge(label, winner, color):
    return html.Div(style={"display": "flex", "alignItems": "center", "gap": "8px", "padding": "6px 10px",
                            "background": f"{color}10", "borderLeft": f"3px solid {color}", "borderRadius": "6px", "marginBottom": "4px"}, children=[
        html.Span(f"→ {winner}", style={"fontSize": "11px", "fontWeight": "700", "color": color}),
        html.Span(label, style={"fontSize": "10px", "color": MUTED}),
    ])


# ══════════════════════════════════════════════════════════════════════════
#  H2H MATCH STATS COMPUTATION
# ══════════════════════════════════════════════════════════════════════════
def _compute_h2h_team_stats(df, team_name, match_ids):
    """Compute aggregated per-match stats for a team across specific matches."""
    tdf = df[(df["match_id"].isin(match_ids)) & (df["team_name"] == team_name)]
    odf = df[(df["match_id"].isin(match_ids)) & (df["team_name"] != team_name)]
    n = max(len(match_ids), 1)

    passes = tdf[tdf["event"] == "Pass"]
    passes_end = passes.dropna(subset=["Pass End X", "Pass End Y"])
    shots = tdf[tdf["event"].isin(SHOT_EVENTS)]
    goals = tdf[tdf["event"] == "Goal"]
    opp_passes = odf[odf["event"] == "Pass"]
    opp_shots = odf[odf["event"].isin(SHOT_EVENTS)]

    # xG
    xg = sum(_xg_from_distance(s["x"], s["y"], s.get("Head") == "Si", s.get("Big Chance") == "Si") for _, s in shots.iterrows())
    xg_against = sum(_xg_from_distance(s["x"], s["y"], s.get("Head") == "Si", s.get("Big Chance") == "Si") for _, s in opp_shots.iterrows())

    # Open play / set piece / fast break xG
    xg_op = sum(_xg_from_distance(s["x"], s["y"], s.get("Head") == "Si", s.get("Big Chance") == "Si")
                for _, s in shots.iterrows() if s.get("Set piece") != "Si" and s.get("From corner") != "Si" and s.get("Fast break") != "Si")
    xg_sp = sum(_xg_from_distance(s["x"], s["y"], s.get("Head") == "Si", s.get("Big Chance") == "Si")
                for _, s in shots.iterrows() if s.get("Set piece") == "Si" or s.get("From corner") == "Si")
    xg_fb = sum(_xg_from_distance(s["x"], s["y"], s.get("Head") == "Si", s.get("Big Chance") == "Si")
                for _, s in shots.iterrows() if s.get("Fast break") == "Si")

    # Progression
    prog = passes_end[(passes_end["Pass End X"] - passes_end["x"]) > 10] if len(passes_end) > 0 else pd.DataFrame()
    ft_entries = passes_end[passes_end["Pass End X"] >= FINAL_THIRD_X] if len(passes_end) > 0 else pd.DataFrame()
    box_entries = passes_end[(passes_end["Pass End X"] >= BOX_X) & (passes_end["Pass End Y"] >= BOX_Y_LO) & (passes_end["Pass End Y"] <= BOX_Y_HI)] if len(passes_end) > 0 else pd.DataFrame()

    # Possession
    possession = _safe_pct(len(passes), len(passes) + len(opp_passes))

    # PPDA
    opp_own_half = len(opp_passes[opp_passes["x"] < 50])
    our_def_opp = len(tdf[(tdf["event"].isin(["Tackle", "Interception", "Foul"])) & (tdf["x"] > 50)])
    ppda = _safe_div(opp_own_half, our_def_opp)

    # Defensive
    def_actions = tdf[tdf["event"].isin(["Tackle", "Interception", "Ball recovery"])]
    def_height = def_actions["x"].mean() if len(def_actions) > 0 else 50
    high_regains = len(tdf[(tdf["event"] == "Ball recovery") & (tdf["x"] > 50)])

    # Lanes
    left = len(passes_end[passes_end["Pass End Y"] >= 66.6]) if len(passes_end) > 0 else 0
    center = len(passes_end[(passes_end["Pass End Y"] >= 33.3) & (passes_end["Pass End Y"] < 66.6)]) if len(passes_end) > 0 else 0
    right = len(passes_end[passes_end["Pass End Y"] < 33.3]) if len(passes_end) > 0 else 0
    total_lane = max(left + center + right, 1)

    # Set pieces
    sp_shots = len(shots[(shots["Set piece"] == "Si") | (shots["From corner"] == "Si")])
    opp_sp_shots = len(opp_shots[(opp_shots["Set piece"] == "Si") | (opp_shots["From corner"] == "Si")])
    corners = len(tdf[tdf["Corner taken"] == "Si"])

    return {
        "team": team_name, "matches": n,
        "goals": len(goals), "goals_against": len(odf[odf["event"] == "Goal"]),
        "xg": round(xg, 2), "xg_against": round(xg_against, 2),
        "xg_pm": round(xg / n, 2), "xg_against_pm": round(xg_against / n, 2),
        "xg_open": round(xg_op, 2), "xg_sp": round(xg_sp, 2), "xg_fb": round(xg_fb, 2),
        "shots": len(shots), "shots_pm": round(len(shots) / n, 1),
        "sot": len(tdf[tdf["event"].isin(["Goal", "Saved Shot"])]),
        "big_chances": len(shots[shots["Big Chance"] == "Si"]),
        "passes": len(passes), "pass_acc": _safe_pct((passes["outcome"] == 1).sum(), len(passes)),
        "possession": possession,
        "prog_passes": len(prog), "prog_pm": round(len(prog) / n, 1),
        "ft_entries": len(ft_entries), "ft_pm": round(len(ft_entries) / n, 1),
        "box_entries": len(box_entries), "box_pm": round(len(box_entries) / n, 1),
        "crosses": len(passes[passes["Cross"] == "Si"]) if "Cross" in passes.columns else 0,
        "through_balls": len(passes[passes["Through ball"] == "Si"]) if "Through ball" in passes.columns else 0,
        "long_balls": len(passes[passes["Long ball"] == "Si"]) if "Long ball" in passes.columns else 0,
        "lane_left": _safe_pct(left, total_lane), "lane_center": _safe_pct(center, total_lane), "lane_right": _safe_pct(right, total_lane),
        "ppda": ppda, "def_height": round(def_height, 1), "high_regains": high_regains,
        "tackles": len(tdf[tdf["event"] == "Tackle"]),
        "interceptions": len(tdf[tdf["event"] == "Interception"]),
        "recoveries": len(tdf[tdf["event"] == "Ball recovery"]),
        "clearances": len(tdf[tdf["event"] == "Clearance"]),
        "fb_shots": len(shots[shots["Fast break"] == "Si"]),
        "fb_xg": round(xg_fb, 2),
        "high_turnovers": len(tdf[(tdf["event"] == "Dispossessed") & (tdf["x"] > 50)]),
        "sp_shots": sp_shots, "sp_xg": round(xg_sp, 2),
        "opp_sp_shots": opp_sp_shots, "corners": corners,
        "aerials_won": len(tdf[(tdf["event"] == "Aerial") & (tdf["outcome"] == 1)]),
        "take_ons_won": len(tdf[(tdf["event"] == "Take On") & (tdf["outcome"] == 1)]),
        "fouls": len(tdf[(tdf["event"] == "Foul") & (tdf["outcome"] == 0)]),
        "yellows": len(tdf[(tdf["event"] == "Card") & (tdf["Yellow Card"] == "Si")]),
    }


def _get_h2h_key_players(df, team_name, match_ids, top_n=3):
    """Top N most influential players in H2H matches."""
    tdf = df[(df["match_id"].isin(match_ids)) & (df["team_name"] == team_name) & (df["player_name"].notna())]
    players = []
    for (pid, pn), pdf in tdf.groupby(["player_id", "player_name"]):
        shots = pdf[pdf["event"].isin(SHOT_EVENTS)]
        xg = sum(_xg_from_distance(s["x"], s["y"], s.get("Head") == "Si", s.get("Big Chance") == "Si") for _, s in shots.iterrows())
        prog = pdf[(pdf["event"] == "Pass") & (pdf["Pass End X"].notna())]
        prog_p = prog[(prog["Pass End X"] - prog["x"]) > 10] if len(prog) > 0 else pd.DataFrame()
        pos = pdf["position"].mode()
        jersey = pdf["Jersey Number"].dropna()
        players.append({
            "name": pn, "position": pos.iloc[0] if len(pos) > 0 else "?",
            "jersey": int(jersey.iloc[0]) if len(jersey) > 0 else 0,
            "goals": len(pdf[pdf["event"] == "Goal"]),
            "xg": round(xg, 2),
            "assists": len(pdf[pdf["Assist"] == 16]),
            "shots": len(shots),
            "prog_passes": len(prog_p),
            "touches": len(pdf[pdf["x"].notna()]),
            "tackles": len(pdf[pdf["event"] == "Tackle"]),
            "interceptions": len(pdf[pdf["event"] == "Interception"]),
            "recoveries": len(pdf[pdf["event"] == "Ball recovery"]),
            "take_ons": len(pdf[(pdf["event"] == "Take On") & (pdf["outcome"] == 1)]),
        })
    # Score = goals*5 + xg*3 + assists*4 + prog_passes*0.3 + tackles*0.5
    for p in players:
        p["influence"] = p["goals"] * 5 + p["xg"] * 3 + p["assists"] * 4 + p["prog_passes"] * 0.3 + p["tackles"] * 0.5 + p["recoveries"] * 0.2
    players.sort(key=lambda x: -x["influence"])
    return players[:top_n]


# ══════════════════════════════════════════════════════════════════════════
#  H2H PAGE BUILDER
# ══════════════════════════════════════════════════════════════════════════
def build_h2h_page(lf, team_a, team_b):
    """Build the complete H2H page as Dash layout."""
    df = load_league_data(lf)
    ml = get_match_list(lf)
    h2h = get_head_to_head(lf, team_a, team_b)

    ca, cb = team_color(team_a), team_color(team_b)
    if ca == cb:
        cb = ACCENT_BLUE

    match_ids = []
    # Get match_ids from match_list (h2h["matches"] dicts don't contain match_id)
    h2h_ml = ml[((ml["home_team"] == team_a) & (ml["away_team"] == team_b)) |
                ((ml["home_team"] == team_b) & (ml["away_team"] == team_a))]
    match_ids = h2h_ml["match_id"].tolist()

    has_h2h = len(match_ids) > 0

    # Get H2H match stats
    if has_h2h:
        sa = _compute_h2h_team_stats(df, team_a, match_ids)
        sb = _compute_h2h_team_stats(df, team_b, match_ids)
    else:
        sa = sb = None

    # Get season-wide profiles for style comparison
    pa = compute_team_profile(lf, team_a, last_n=50)
    pb = compute_team_profile(lf, team_b, last_n=50)

    # H2H match event data (combined)
    h2h_df = df[df["match_id"].isin(match_ids)] if match_ids else pd.DataFrame()

    sections = []

    # ════ HEADER ════
    sections.append(html.Div(className="score-ban", children=[
        html.Div(className="score-row", children=[
            html.Div(className="score-team", children=[_logo(team_a, 52), html.Div(short(team_a), className="score-team-name", style={"color": ca})]),
            html.Div("VS", style={"fontFamily": "Orbitron", "fontSize": "24px", "color": MUTED, "fontWeight": "900"}),
            html.Div(className="score-team", children=[_logo(team_b, 52), html.Div(short(team_b), className="score-team-name", style={"color": cb})]),
        ]),
        html.Div(f"H2H: {h2h['a_wins']}W - {h2h['draws']}D - {h2h['b_wins']}W  ·  Goals: {h2h['a_goals']}-{h2h['b_goals']}  ·  {h2h['total']} match{'es' if h2h['total'] != 1 else ''}",
                 className="score-meta"),
    ]))

    # ════ 1. MATCHUP SNAPSHOT ════
    sections.append(_section(1, "Matchup Snapshot", f"{'H2H data from ' + str(len(match_ids)) + ' matches' if has_h2h else 'Season averages (no H2H matches yet)'}"))

    # Use H2H stats if available, else season profiles
    if has_h2h:
        snap_kpis = html.Div(className="row", style={"gap": "8px"}, children=[
            _kpi(h2h["a_wins"], f"Wins ({short(team_a)[:6]})", ca),
            _kpi(h2h["draws"], "Draws", GOLD),
            _kpi(h2h["b_wins"], f"Wins ({short(team_b)[:6]})", cb),
            _kpi(f"{sa['xg']:.1f}", f"xG ({short(team_a)[:5]})", ca),
            _kpi(f"{sb['xg']:.1f}", f"xG ({short(team_b)[:5]})", cb),
            _kpi(f"{sa['possession']:.0f}%", f"Poss ({short(team_a)[:4]})", ca),
            _kpi(f"{sb['possession']:.0f}%", f"Poss ({short(team_b)[:4]})", cb),
        ])
    else:
        snap_kpis = html.Div(className="row", style={"gap": "8px"}, children=[
            _kpi(f"{pa.get('xg_per_match',0):.1f}", f"xG/M ({short(team_a)[:5]})", ca),
            _kpi(f"{pb.get('xg_per_match',0):.1f}", f"xG/M ({short(team_b)[:5]})", cb),
            _kpi(f"{pa.get('possession_pct',50):.0f}%", f"Poss ({short(team_a)[:4]})", ca),
            _kpi(f"{pb.get('possession_pct',50):.0f}%", f"Poss ({short(team_b)[:4]})", cb),
            _kpi(f"{pa.get('ppda',10):.1f}", f"PPDA ({short(team_a)[:4]})", ca),
            _kpi(f"{pb.get('ppda',10):.1f}", f"PPDA ({short(team_b)[:4]})", cb),
        ])
    sections.append(snap_kpis)

    # H2H Match results table
    if h2h["matches"]:
        rows = []
        for m in h2h["matches"]:
            rows.append(html.Tr([
                html.Td(f"W{m['week']}"),
                html.Td(html.Div(className="team-cell", children=[_logo(m["home"], 18), html.Span(short(m["home"]))]), style={"textAlign": "left"}),
                html.Td(f"{m['home_goals']}-{m['away_goals']}", style={"fontWeight": "700", "fontFamily": "Orbitron"}),
                html.Td(html.Div(className="team-cell", style={"justifyContent": "flex-end"}, children=[html.Span(short(m["away"])), _logo(m["away"], 18)]), style={"textAlign": "right"}),
                html.Td(m["date"]),
            ]))
        sections.append(_card("Match Results", [html.Table(className="tbl", children=[
            html.Thead(html.Tr([html.Th("Wk"), html.Th("Home"), html.Th(""), html.Th("Away"), html.Th("Date")])),
            html.Tbody(rows),
        ])]))

    # ════ 2. STYLE CLASH ════
    sections.append(_section(2, "Style Clash", "Side-by-side tactical profiles (season data)"))

    sa_s = pa  # season profile A
    sb_s = pb  # season profile B
    style_bars = _card(f"{short(team_a)} vs {short(team_b)}", [
        _vs_bar("Possession %", sa_s.get("possession_pct", 50), sb_s.get("possession_pct", 50), ca, cb, "{:.1f}"),
        _vs_bar("xG / Match", sa_s.get("xg_per_match", 0), sb_s.get("xg_per_match", 0), ca, cb, "{:.2f}"),
        _vs_bar("PPDA (lower = more pressing)", sa_s.get("ppda", 10), sb_s.get("ppda", 10), ca, cb, "{:.1f}", higher_better=False),
        _vs_bar("Prog Passes / M", sa_s.get("prog_passes_pm", 0), sb_s.get("prog_passes_pm", 0), ca, cb, "{:.0f}"),
        _vs_bar("Final-Third Entries / M", sa_s.get("ft_entries_pm", 0), sb_s.get("ft_entries_pm", 0), ca, cb, "{:.0f}"),
        _vs_bar("Box Entries / M", sa_s.get("box_entries_pm", 0), sb_s.get("box_entries_pm", 0), ca, cb, "{:.0f}"),
        _vs_bar("Crosses / M", sa_s.get("crosses_pm", 0), sb_s.get("crosses_pm", 0), ca, cb, "{:.0f}"),
        _vs_bar("Through Balls / M", sa_s.get("through_balls_pm", 0), sb_s.get("through_balls_pm", 0), ca, cb, "{:.1f}"),
        _vs_bar("Big Chances / M", sa_s.get("big_chances_pm", 0), sb_s.get("big_chances_pm", 0), ca, cb, "{:.1f}"),
        _vs_bar("Def Action Height", sa_s.get("def_action_height", 45), sb_s.get("def_action_height", 45), ca, cb, "{:.0f}"),
        _vs_bar("High Regains / M", sa_s.get("high_regains_pm", 0), sb_s.get("high_regains_pm", 0), ca, cb, "{:.0f}"),
        _vs_bar("Fast-Break Shots / M", sa_s.get("fast_break_shots_pm", 0), sb_s.get("fast_break_shots_pm", 0), ca, cb, "{:.1f}"),
        _vs_bar("Set-Piece xG", sa_s.get("xg_set_piece", 0), sb_s.get("xg_set_piece", 0), ca, cb, "{:.2f}"),
    ])

    # Radar
    cats = ["Poss", "xG/M", "Pressing", "Prog", "FT Entry", "Box Entry", "Width", "Transition", "Set Piece", "Def Solidity"]
    def _norm(v, mx): return min(v / max(mx, 0.01) * 100, 100)
    va_r = [_norm(sa_s.get("possession_pct",50),70), _norm(sa_s.get("xg_per_match",0),3),
            _norm(18-min(sa_s.get("ppda",12),18),12), _norm(sa_s.get("prog_passes_pm",0),40),
            _norm(sa_s.get("ft_entries_pm",0),50), _norm(sa_s.get("box_entries_pm",0),15),
            _norm(max(sa_s.get("lane_distribution",{}).get("left",33),sa_s.get("lane_distribution",{}).get("right",33)),45),
            _norm(sa_s.get("fast_break_shots_pm",0),3), _norm(sa_s.get("xg_set_piece",0),3),
            _norm(50-min(sa_s.get("def_action_height",45),50),15)]
    vb_r = [_norm(sb_s.get("possession_pct",50),70), _norm(sb_s.get("xg_per_match",0),3),
            _norm(18-min(sb_s.get("ppda",12),18),12), _norm(sb_s.get("prog_passes_pm",0),40),
            _norm(sb_s.get("ft_entries_pm",0),50), _norm(sb_s.get("box_entries_pm",0),15),
            _norm(max(sb_s.get("lane_distribution",{}).get("left",33),sb_s.get("lane_distribution",{}).get("right",33)),45),
            _norm(sb_s.get("fast_break_shots_pm",0),3), _norm(sb_s.get("xg_set_piece",0),3),
            _norm(50-min(sb_s.get("def_action_height",45),50),15)]

    fig_radar = go.Figure()
    for vals, name, color in [(va_r, short(team_a), ca), (vb_r, short(team_b), cb)]:
        r, g, b = int(color[1:3],16), int(color[3:5],16), int(color[5:7],16)
        fig_radar.add_trace(go.Scatterpolar(r=vals+[vals[0]], theta=cats+[cats[0]], fill="toself",
                                            fillcolor=f"rgba({r},{g},{b},0.15)", line=dict(color=color, width=2), name=name))
    fig_radar.update_layout(polar=dict(bgcolor=CARD_BG, radialaxis=dict(visible=True, gridcolor=GRID, tickfont=dict(color=MUTED, size=8), range=[0,110]),
                                       angularaxis=dict(tickfont=dict(color=TEXT, size=10), gridcolor=GRID)),
                            paper_bgcolor=CARD_BG, font=dict(color=TEXT), height=400, margin=dict(l=55,r=55,t=30,b=30),
                            legend=dict(orientation="h", y=1.05, xanchor="center", x=0.5))

    sections.append(html.Div(className="row", children=[
        html.Div(className="c6", children=[style_bars]),
        html.Div(className="c6", children=[_card("Tactical Radar", [dcc.Graph(figure=fig_radar, config={"displayModeBar": False})])]),
    ]))

    # ════ 3. ATTACKING COMPARISON ════
    if has_h2h:
        sections.append(_section(3, "Attacking Comparison", "Shots, box entries, xG — H2H data"))
        sections.append(html.Div(className="row", children=[
            html.Div(className="c6", children=[_card(f"Attack — {short(team_a)} vs {short(team_b)}", [
                _vs_bar("Shots", sa["shots"], sb["shots"], ca, cb),
                _vs_bar("Shots on Target", sa["sot"], sb["sot"], ca, cb),
                _vs_bar("xG", sa["xg"], sb["xg"], ca, cb, "{:.2f}"),
                _vs_bar("Big Chances", sa["big_chances"], sb["big_chances"], ca, cb),
                _vs_bar("Box Entries", sa["box_entries"], sb["box_entries"], ca, cb),
                _vs_bar("FT Entries", sa["ft_entries"], sb["ft_entries"], ca, cb),
                _vs_bar("Crosses", sa["crosses"], sb["crosses"], ca, cb),
                _vs_bar("Through Balls", sa["through_balls"], sb["through_balls"], ca, cb),
            ])]),
            html.Div(className="c6", children=[_card("Shot Maps", [
                dcc.Graph(figure=shot_map(h2h_df), config={"displayModeBar": False}),
            ])]),
        ]))

        # ════ 4. DEFENSIVE COMPARISON ════
        sections.append(_section(4, "Defensive Comparison", "xG conceded, pressing, regains"))
        sections.append(html.Div(className="row", children=[
            html.Div(className="c6", children=[_card("Defense Comparison", [
                _vs_bar("xG Conceded", sa["xg_against"], sb["xg_against"], ca, cb, "{:.2f}", higher_better=False),
                _vs_bar("Shots Conceded", sb["shots"], sa["shots"], ca, cb, higher_better=False),
                _vs_bar("PPDA", sa["ppda"], sb["ppda"], ca, cb, "{:.1f}", higher_better=False),
                _vs_bar("Def Height", sa["def_height"], sb["def_height"], ca, cb, "{:.0f}"),
                _vs_bar("High Regains", sa["high_regains"], sb["high_regains"], ca, cb),
                _vs_bar("Tackles", sa["tackles"], sb["tackles"], ca, cb),
                _vs_bar("Interceptions", sa["interceptions"], sb["interceptions"], ca, cb),
                _vs_bar("Recoveries", sa["recoveries"], sb["recoveries"], ca, cb),
                _vs_bar("Clearances", sa["clearances"], sb["clearances"], ca, cb),
            ])]),
            html.Div(className="c6", children=[_card("Defensive Action Zones", [
                html.Div(style={"marginBottom": "8px"}, children=[
                    html.Span(f"{short(team_a)}", style={"fontSize": "11px", "fontWeight": "600", "color": ca}),
                ]),
                dcc.Graph(figure=action_heatmap(h2h_df, team_a, event_types=["Tackle", "Interception", "Ball recovery"]), config={"displayModeBar": False}),
            ])]),
        ]))

        # ════ 5. TRANSITION BATTLE ════
        sections.append(_section(5, "Transition Battle", "Fast-break danger, turnovers, counterpress"))
        sections.append(_card("Transition Comparison", [
            html.Div(className="row", style={"gap": "8px", "marginBottom": "12px"}, children=[
                _kpi(sa["fb_shots"], f"FB Shots ({short(team_a)[:5]})", ca),
                _kpi(sb["fb_shots"], f"FB Shots ({short(team_b)[:5]})", cb),
                _kpi(f"{sa['fb_xg']:.2f}", f"FB xG ({short(team_a)[:4]})", ca),
                _kpi(f"{sb['fb_xg']:.2f}", f"FB xG ({short(team_b)[:4]})", cb),
            ]),
            _vs_bar("Fast-Break Shots", sa["fb_shots"], sb["fb_shots"], ca, cb),
            _vs_bar("Fast-Break xG", sa["fb_xg"], sb["fb_xg"], ca, cb, "{:.2f}"),
            _vs_bar("High Turnovers Forced", sb["high_turnovers"], sa["high_turnovers"], ca, cb),
        ]))

        # ════ 6. TERRITORY & ZONES ════
        sections.append(_section(6, "Territory & Zone Maps", "Where each team attacks and defends"))
        sections.append(html.Div(className="row", children=[
            html.Div(className="c6", children=[_card(f"Attack Heatmap — {short(team_a)}", [
                dcc.Graph(figure=action_heatmap(h2h_df, team_a), config={"displayModeBar": False}),
            ])]),
            html.Div(className="c6", children=[_card(f"Attack Heatmap — {short(team_b)}", [
                dcc.Graph(figure=action_heatmap(h2h_df, team_b), config={"displayModeBar": False}),
            ])]),
        ]))
        # Lane comparison
        sections.append(_card("Attacking Lane Distribution", [
            _vs_bar("Left Wing %", sa["lane_left"], sb["lane_left"], ca, cb, "{:.0f}"),
            _vs_bar("Central %", sa["lane_center"], sb["lane_center"], ca, cb, "{:.0f}"),
            _vs_bar("Right Wing %", sa["lane_right"], sb["lane_right"], ca, cb, "{:.0f}"),
        ]))

        # ════ 7. SET PIECES ════
        sections.append(_section(7, "Set-Piece Battle", "Corners, dead-ball xG, vulnerability"))
        sections.append(_card("Set-Piece Comparison", [
            _vs_bar("Corners Won", sa["corners"], sb["corners"], ca, cb),
            _vs_bar("SP Shots", sa["sp_shots"], sb["sp_shots"], ca, cb),
            _vs_bar("SP xG", sa["sp_xg"], sb["sp_xg"], ca, cb, "{:.2f}"),
            _vs_bar("SP Shots Conceded", sa["opp_sp_shots"], sb["opp_sp_shots"], ca, cb, higher_better=False),
        ]))

        # ════ 8. KEY PLAYERS ════
        sections.append(_section(8, "Key Player Influence", "Top 3 most influential per team in H2H"))
        kp_a = _get_h2h_key_players(df, team_a, match_ids)
        kp_b = _get_h2h_key_players(df, team_b, match_ids)

        def _player_row(p, color):
            return html.Div(style={"display": "flex", "alignItems": "center", "gap": "8px", "padding": "8px 10px",
                                    "borderLeft": f"3px solid {color}", "borderRadius": "6px", "marginBottom": "4px",
                                    "background": f"{color}08"}, children=[
                html.Span(str(p["jersey"]), style={"fontFamily": "Orbitron", "fontWeight": "700", "color": color, "fontSize": "13px", "width": "24px"}),
                html.Div(style={"flex": "1"}, children=[
                    html.Div(p["name"], style={"fontWeight": "600", "fontSize": "12px"}),
                    html.Div(f"{p['position']} · {p['goals']}G {p['assists']}A {p['xg']:.1f}xG · {p['prog_passes']}pp {p['tackles']}tk",
                             style={"fontSize": "10px", "color": MUTED}),
                ]),
            ])

        sections.append(html.Div(className="row", children=[
            html.Div(className="c6", children=[_card(f"Key Players — {short(team_a)}", [_player_row(p, ca) for p in kp_a] if kp_a else [html.Div("No data", style={"color": MUTED})])]),
            html.Div(className="c6", children=[_card(f"Key Players — {short(team_b)}", [_player_row(p, cb) for p in kp_b] if kp_b else [html.Div("No data", style={"color": MUTED})])]),
        ]))

    # ════ 9. COACHING SUMMARY ════
    sections.append(_section(9, "Coaching Summary", "Edges, dangers, tactical takeaways"))
    edges = []
    # Determine edges from data
    if has_h2h:
        if sa["xg"] > sb["xg"] + 0.5: edges.append(_edge_badge("xG advantage in H2H", short(team_a), ca))
        elif sb["xg"] > sa["xg"] + 0.5: edges.append(_edge_badge("xG advantage in H2H", short(team_b), cb))
        if sa["possession"] > sb["possession"] + 5: edges.append(_edge_badge("Territory control", short(team_a), ca))
        elif sb["possession"] > sa["possession"] + 5: edges.append(_edge_badge("Territory control", short(team_b), cb))
        if sa["fb_xg"] > sb["fb_xg"] + 0.3: edges.append(_edge_badge("Transition threat", short(team_a), ca))
        elif sb["fb_xg"] > sa["fb_xg"] + 0.3: edges.append(_edge_badge("Transition threat", short(team_b), cb))
        if sa["sp_xg"] > sb["sp_xg"] + 0.3: edges.append(_edge_badge("Set-piece advantage", short(team_a), ca))
        elif sb["sp_xg"] > sa["sp_xg"] + 0.3: edges.append(_edge_badge("Set-piece advantage", short(team_b), cb))
    # Season-wide edges
    if pa.get("ppda", 12) < pb.get("ppda", 12) - 2: edges.append(_edge_badge("Better pressing intensity (season)", short(team_a), ca))
    elif pb.get("ppda", 12) < pa.get("ppda", 12) - 2: edges.append(_edge_badge("Better pressing intensity (season)", short(team_b), cb))
    if pa.get("xg_per_match", 0) > pb.get("xg_per_match", 0) + 0.3: edges.append(_edge_badge("Higher xG creation rate (season)", short(team_a), ca))
    elif pb.get("xg_per_match", 0) > pa.get("xg_per_match", 0) + 0.3: edges.append(_edge_badge("Higher xG creation rate (season)", short(team_b), cb))

    if not edges:
        edges.append(html.Div("Evenly matched — no clear tactical edge from data", style={"color": MUTED, "fontSize": "12px", "padding": "10px"}))

    sections.append(_card("Matchup Edges", edges))

    return html.Div(sections)
