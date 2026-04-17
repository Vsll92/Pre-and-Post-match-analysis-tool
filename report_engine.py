"""
components/report_engine.py — Pre-Match & Post-Match Report Data Engine
Computes all advanced tactical metrics from eventing data:
  PPDA, field tilt, progressive passes, xG model, buildup profiles,
  transition metrics, set-piece analysis, player role profiles, etc.
"""

import pandas as pd
import numpy as np
from data_loader import (
    load_league_data, get_match_list, get_match_data, get_teams,
    get_player_stats, get_team_results, compute_match_stats,
    get_match_lineup, short, team_color, filter_by_period,
    TEAM_COLORS, DEFAULT_CLUB,
)


# ══════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ══════════════════════════════════════════════════════════════════════════
SHOT_EVENTS = ["Goal", "Miss", "Post", "Saved Shot"]
DEF_ACTIONS = ["Tackle", "Interception", "Foul"]
BOX_X, BOX_Y_LO, BOX_Y_HI = 83.5, 21.1, 78.9
FINAL_THIRD_X = 66.6
MID_THIRD_X = 33.3


def _xg_from_distance(x, y, is_head=False, is_big_chance=False):
    """Distance + angle based xG model (calibrated to realistic range)."""
    dist = np.sqrt((100 - x)**2 + (50 - y)**2)
    angle = np.arctan2(7.32, max(dist, 1))  # radians
    # Base xG from distance (exponential decay)
    xg = np.exp(-dist / 16) * 0.55
    # Angle factor (narrow angle = lower xG)
    xg *= min(angle / 0.30, 1.0)
    xg = np.clip(xg, 0.02, 0.85)
    if is_head:
        xg *= 0.7
    if is_big_chance:
        xg = max(xg * 1.5, 0.35)
        xg = min(xg, 0.90)
    return round(xg, 3)


def _safe_pct(num, den):
    return round(num / max(den, 1) * 100, 1)


def _safe_div(num, den):
    return round(num / max(den, 1), 2)


# ══════════════════════════════════════════════════════════════════════════
#  TEAM PROFILE (multi-match aggregate for pre-match scouting)
# ══════════════════════════════════════════════════════════════════════════
def compute_team_profile(league_folder: str, team_name: str, last_n: int = 5) -> dict:
    """
    Build a comprehensive tactical profile for a team over recent matches.
    This powers the Pre-Match Report.
    """
    df = load_league_data(league_folder)
    ml = get_match_list(league_folder)

    # Get recent matches for this team
    tm_matches = ml[(ml["home_team"] == team_name) | (ml["away_team"] == team_name)]
    tm_matches = tm_matches.sort_values("week", ascending=False).head(last_n)
    match_ids = tm_matches["match_id"].tolist()

    if not match_ids:
        return {}

    tdf = df[(df["match_id"].isin(match_ids)) & (df["team_name"] == team_name)]
    opp_df = df[(df["match_id"].isin(match_ids)) & (df["team_name"] != team_name)]
    n_matches = len(match_ids)

    passes = tdf[tdf["event"] == "Pass"].copy()
    passes_with_end = passes.dropna(subset=["Pass End X", "Pass End Y"])
    succ_passes = passes[passes["outcome"] == 1]
    shots = tdf[tdf["event"].isin(SHOT_EVENTS)].copy()
    goals = tdf[tdf["event"] == "Goal"]
    tackles = tdf[tdf["event"] == "Tackle"]
    intercepts = tdf[tdf["event"] == "Interception"]
    recoveries = tdf[tdf["event"] == "Ball recovery"]
    clearances = tdf[tdf["event"] == "Clearance"]
    take_ons = tdf[tdf["event"] == "Take On"]
    aerials = tdf[tdf["event"] == "Aerial"]
    fouls_committed = tdf[(tdf["event"] == "Foul") & (tdf["outcome"] == 0)]
    corners = tdf[tdf["event"] == "Corner Awarded"]

    # Opponent data
    opp_passes = opp_df[opp_df["event"] == "Pass"]
    opp_shots = opp_df[opp_df["event"].isin(SHOT_EVENTS)]

    # ── A. GAME CONTROL ──
    total_events = len(tdf[tdf["x"].notna()])
    total_opp_events = len(opp_df[opp_df["x"].notna()])
    possession_pct = _safe_pct(len(passes), len(passes) + len(opp_passes))

    # Field tilt
    ft_touches = len(tdf[(tdf["x"].notna()) & (tdf["x"] > FINAL_THIRD_X)])
    field_tilt = _safe_pct(ft_touches, total_events)

    # Passes per sequence (approximate: count passes between turnovers)
    avg_pass_count = _safe_div(len(passes), n_matches)

    # ── B. PROGRESSION ──
    prog_passes = passes_with_end[(passes_with_end["Pass End X"] - passes_with_end["x"]) > 10]
    prog_carries = tdf[(tdf["event"] == "Take On") & (tdf["outcome"] == 1)]

    # Line-breaking (passes into final third)
    line_breaks = passes_with_end[
        (passes_with_end["x"] < FINAL_THIRD_X) &
        (passes_with_end["Pass End X"] >= FINAL_THIRD_X)
    ]

    # Final third entries
    ft_entries = passes_with_end[passes_with_end["Pass End X"] >= FINAL_THIRD_X]

    # Box entries
    box_entries = passes_with_end[
        (passes_with_end["Pass End X"] >= BOX_X) &
        (passes_with_end["Pass End Y"] >= BOX_Y_LO) &
        (passes_with_end["Pass End Y"] <= BOX_Y_HI)
    ]

    # Lane distribution (left/center/right based on y)
    left_prog = passes_with_end[passes_with_end["Pass End Y"] >= 66.6]
    center_prog = passes_with_end[(passes_with_end["Pass End Y"] >= 33.3) & (passes_with_end["Pass End Y"] < 66.6)]
    right_prog = passes_with_end[passes_with_end["Pass End Y"] < 33.3]

    total_prog = max(len(passes_with_end), 1)
    lane_dist = {
        "left": _safe_pct(len(left_prog), total_prog),
        "center": _safe_pct(len(center_prog), total_prog),
        "right": _safe_pct(len(right_prog), total_prog),
    }

    # Buildup side
    buildup_passes = passes_with_end[passes_with_end["x"] < MID_THIRD_X]
    if len(buildup_passes) > 0:
        avg_buildup_y = buildup_passes["y"].mean()
        buildup_side = "Left" if avg_buildup_y > 55 else ("Right" if avg_buildup_y < 45 else "Central")
    else:
        buildup_side = "Unknown"

    # Switches of play
    switches = len(passes[passes["Switch of play"] == "Si"]) if "Switch of play" in passes.columns else 0

    # ── C. CREATION ──
    # xG computation
    xg_total = 0
    shot_details = []
    for _, s in shots.iterrows():
        is_head = s.get("Head") == "Si"
        is_bc = s.get("Big Chance") == "Si"
        xg = _xg_from_distance(s["x"], s["y"], is_head, is_bc)
        xg_total += xg
        shot_details.append({
            "event": s["event"], "player": s.get("player_name", ""),
            "x": s["x"], "y": s["y"], "xg": xg,
            "body": "Head" if is_head else ("Left" if s.get("Left footed") == "Si" else "Right"),
            "context": "Set Piece" if s.get("Set piece") == "Si" else ("Fast Break" if s.get("Fast break") == "Si" else "Open Play"),
            "big_chance": is_bc, "minute": s.get("time_min", 0),
        })

    xg_per_match = _safe_div(xg_total, n_matches)
    xg_open_play = sum(s["xg"] for s in shot_details if s["context"] == "Open Play")
    xg_set_piece = sum(s["xg"] for s in shot_details if s["context"] == "Set Piece")
    xg_fast_break = sum(s["xg"] for s in shot_details if s["context"] == "Fast Break")

    big_chances = len(shots[shots["Big Chance"] == "Si"])
    crosses = len(passes[passes["Cross"] == "Si"])
    through_balls = len(passes[passes["Through ball"] == "Si"])
    long_balls = len(passes[passes["Long ball"] == "Si"])

    # Cut-backs (passes from wide into box, going backwards in x)
    cutbacks = passes_with_end[
        (passes_with_end["x"] > BOX_X) &
        (passes_with_end["Pass End X"] < passes_with_end["x"]) &
        (passes_with_end["Pass End X"] > BOX_X - 15) &
        ((passes_with_end["y"] < 30) | (passes_with_end["y"] > 70))
    ]

    # ── D. PRESSING / DEFENSIVE CONTROL ──
    # PPDA = opponent passes in their own half / our defensive actions in their half
    opp_passes_own_half = len(opp_passes[opp_passes["x"] < 50])
    our_def_actions_opp_half = len(tdf[
        (tdf["event"].isin(DEF_ACTIONS)) & (tdf["x"] > 50)
    ])
    ppda = _safe_div(opp_passes_own_half, our_def_actions_opp_half)

    # Defensive action height
    def_actions = tdf[tdf["event"].isin(["Tackle", "Interception", "Ball recovery"])]
    def_height = def_actions["x"].mean() if len(def_actions) > 0 else 50

    # High regains (in opponent half)
    high_regains = len(recoveries[recoveries["x"] > 50])

    # Opponent pass completion under our press
    opp_pass_acc = _safe_pct((opp_passes["outcome"] == 1).sum(), len(opp_passes))

    # ── E. TRANSITION ──
    # Fast break shots
    fast_break_shots = len(shots[shots["Fast break"] == "Si"])
    fast_break_xg = xg_fast_break

    # High turnovers (ball losses in own half)
    dispossessed = tdf[tdf["event"] == "Dispossessed"]
    high_turnovers = len(dispossessed[dispossessed["x"] > 50])

    # ── F. SET PIECES ──
    corner_count = len(tdf[tdf["Corner taken"] == "Si"])
    fk_count = len(tdf[tdf["Free kick taken"] == "Si"])
    sp_shots = len(shots[shots["Set piece"] == "Si"]) + len(shots[shots["From corner"] == "Si"])
    sp_goals = len(goals[(goals["Set piece"] == "Si") | (goals["From corner"] == "Si")])

    # Opponent set piece threat
    opp_sp_shots = len(opp_shots[(opp_shots["Set piece"] == "Si") | (opp_shots["From corner"] == "Si")])

    # ── G. FORMATIONS ──
    formations = tdf["formation"].dropna().unique()
    formation_strs = [str(int(f)) for f in formations if pd.notna(f)]
    # Format formation: e.g., "4231" -> "4-2-3-1"
    def fmt_form(s):
        return "-".join(list(s)) if len(s) <= 5 else s
    formation_display = [fmt_form(f) for f in formation_strs]

    # ── H. STYLE ARCHETYPE ──
    style_tags = []
    if possession_pct > 55:
        style_tags.append("Possession-based")
    elif possession_pct < 45:
        style_tags.append("Counter-attacking")
    if ppda < 9:
        style_tags.append("High-pressing")
    elif ppda > 13:
        style_tags.append("Mid/Low block")
    if lane_dist["left"] > 38 or lane_dist["right"] > 38:
        style_tags.append("Wing-oriented")
    if lane_dist["center"] > 40:
        style_tags.append("Central-focused")
    if long_balls / max(len(passes), 1) > 0.12:
        style_tags.append("Direct")
    else:
        style_tags.append("Patient buildup")
    if fast_break_shots / max(len(shots), 1) > 0.1:
        style_tags.append("Transition-heavy")
    if sp_goals / max(len(goals), 1) > 0.25:
        style_tags.append("Set-piece threat")
    if not style_tags:
        style_tags.append("Balanced")

    # ── WEAKNESSES / THREATS ──
    threats = []
    weaknesses = []

    if xg_per_match > 1.5:
        threats.append(f"High xG generation ({xg_per_match:.2f}/match)")
    if fast_break_xg > 0.5 * xg_total:
        threats.append("Dangerous in transition")
    if sp_shots > 3 * n_matches:
        threats.append("Strong set-piece threat")
    if big_chances > 2 * n_matches:
        threats.append(f"Create many big chances ({_safe_div(big_chances, n_matches):.1f}/match)")

    if ppda > 12:
        weaknesses.append(f"Passive pressing (PPDA {ppda:.1f})")
    if def_height < 42:
        weaknesses.append(f"Deep defensive line ({def_height:.0f} avg height)")
    if high_turnovers > 3 * n_matches:
        weaknesses.append(f"Turnover-prone in advanced areas ({_safe_div(high_turnovers, n_matches):.1f}/match)")
    if opp_pass_acc > 82:
        weaknesses.append(f"Allow high pass completion ({opp_pass_acc:.1f}%)")

    # Buildup primary side
    if buildup_side != "Central":
        weaknesses.append(f"Predictable buildup ({buildup_side} side)")

    return {
        "team": team_name,
        "matches_analyzed": n_matches,
        "match_ids": match_ids,
        # Form
        "results": get_team_results(league_folder, team_name).tail(last_n).to_dict("records"),
        # Style
        "style_tags": style_tags,
        "formations": formation_display,
        "buildup_side": buildup_side,
        # Game control
        "possession_pct": possession_pct,
        "field_tilt": field_tilt,
        "passes_per_match": _safe_div(len(passes), n_matches),
        "pass_accuracy": _safe_pct((passes["outcome"]==1).sum(), len(passes)),
        # Progression
        "prog_passes_pm": _safe_div(len(prog_passes), n_matches),
        "line_breaks_pm": _safe_div(len(line_breaks), n_matches),
        "ft_entries_pm": _safe_div(len(ft_entries), n_matches),
        "box_entries_pm": _safe_div(len(box_entries), n_matches),
        "lane_distribution": lane_dist,
        "switches_pm": _safe_div(switches, n_matches),
        "long_balls_pm": _safe_div(long_balls, n_matches),
        # Creation
        "xg_total": round(xg_total, 2),
        "xg_per_match": xg_per_match,
        "xg_open_play": round(xg_open_play, 2),
        "xg_set_piece": round(xg_set_piece, 2),
        "xg_fast_break": round(xg_fast_break, 2),
        "shots_pm": _safe_div(len(shots), n_matches),
        "shots_on_target_pm": _safe_div(len(tdf[tdf["event"].isin(["Goal","Saved Shot"])]), n_matches),
        "big_chances_pm": _safe_div(big_chances, n_matches),
        "crosses_pm": _safe_div(crosses, n_matches),
        "through_balls_pm": _safe_div(through_balls, n_matches),
        "cutbacks_pm": _safe_div(len(cutbacks), n_matches),
        "goals_pm": _safe_div(len(goals), n_matches),
        "shot_details": shot_details,
        # Pressing / Defense
        "ppda": ppda,
        "def_action_height": round(def_height, 1),
        "high_regains_pm": _safe_div(high_regains, n_matches),
        "tackles_pm": _safe_div(len(tackles), n_matches),
        "interceptions_pm": _safe_div(len(intercepts), n_matches),
        "recoveries_pm": _safe_div(len(recoveries), n_matches),
        "clearances_pm": _safe_div(len(clearances), n_matches),
        "opp_pass_acc": opp_pass_acc,
        # Transition
        "fast_break_shots_pm": _safe_div(fast_break_shots, n_matches),
        "fast_break_xg": round(fast_break_xg, 2),
        "high_turnovers_pm": _safe_div(high_turnovers, n_matches),
        # Set pieces
        "corners_pm": _safe_div(corner_count, n_matches),
        "fk_pm": _safe_div(fk_count, n_matches),
        "sp_shots_pm": _safe_div(sp_shots, n_matches),
        "sp_goals": sp_goals,
        "opp_sp_shots_pm": _safe_div(opp_sp_shots, n_matches),
        # Analysis
        "threats": threats,
        "weaknesses": weaknesses,
    }


# ══════════════════════════════════════════════════════════════════════════
#  POST-MATCH REPORT
# ══════════════════════════════════════════════════════════════════════════
def compute_post_match_report(league_folder: str, match_id: str) -> dict:
    """
    Full post-match analytics for a single match.
    Powers the Post-Match Report with plan-vs-reality evaluation.
    """
    mdf = get_match_data(league_folder, match_id)
    if mdf.empty:
        return {}

    ml = get_match_list(league_folder)
    info_df = ml[ml["match_id"] == match_id]
    if info_df.empty:
        return {}
    info = info_df.iloc[0]

    home_name = info["home_team"]
    away_name = info["away_team"]

    report = {"match_id": match_id, "home": {}, "away": {}}
    report["meta"] = {
        "home_team": home_name, "away_team": away_name,
        "home_goals": int(info["home_goals"]), "away_goals": int(info["away_goals"]),
        "week": int(info["week"]), "date": info["local_date"],
        "venue": info.get("venue", ""),
    }

    for side, team_name in [("home", home_name), ("away", away_name)]:
        tdf = mdf[mdf["team_name"] == team_name]
        odf = mdf[mdf["team_name"] != team_name]

        passes = tdf[tdf["event"] == "Pass"].copy()
        passes_end = passes.dropna(subset=["Pass End X", "Pass End Y"])
        shots = tdf[tdf["event"].isin(SHOT_EVENTS)].copy()
        goals = tdf[tdf["event"] == "Goal"]
        opp_passes = odf[odf["event"] == "Pass"]
        opp_shots = odf[odf["event"].isin(SHOT_EVENTS)]

        # ── Game Control ──
        possession = _safe_pct(len(passes), len(passes) + len(opp_passes))
        total_touch = len(tdf[tdf["x"].notna()])
        ft_touch = len(tdf[(tdf["x"].notna()) & (tdf["x"] > FINAL_THIRD_X)])
        field_tilt = _safe_pct(ft_touch, total_touch)

        # ── Progression ──
        prog_passes = passes_end[(passes_end["Pass End X"] - passes_end["x"]) > 10]
        line_breaks = passes_end[(passes_end["x"] < FINAL_THIRD_X) & (passes_end["Pass End X"] >= FINAL_THIRD_X)]
        ft_entries = passes_end[passes_end["Pass End X"] >= FINAL_THIRD_X]
        box_entries = passes_end[
            (passes_end["Pass End X"] >= BOX_X) &
            (passes_end["Pass End Y"] >= BOX_Y_LO) &
            (passes_end["Pass End Y"] <= BOX_Y_HI)
        ]

        # Lane distribution
        left = len(passes_end[passes_end["Pass End Y"] >= 66.6])
        center = len(passes_end[(passes_end["Pass End Y"] >= 33.3) & (passes_end["Pass End Y"] < 66.6)])
        right = len(passes_end[passes_end["Pass End Y"] < 33.3])
        total_lane = max(left + center + right, 1)

        # Switches
        switches = len(passes[passes.get("Switch of play", pd.Series()) == "Si"]) if "Switch of play" in passes.columns else 0

        # ── Creation & xG ──
        xg_total = 0
        xg_by_context = {"Open Play": 0, "Set Piece": 0, "Fast Break": 0}
        shot_list = []
        for _, s in shots.iterrows():
            is_head = s.get("Head") == "Si"
            is_bc = s.get("Big Chance") == "Si"
            xg = _xg_from_distance(s["x"], s["y"], is_head, is_bc)
            xg_total += xg
            ctx = "Set Piece" if s.get("Set piece") == "Si" or s.get("From corner") == "Si" else (
                "Fast Break" if s.get("Fast break") == "Si" else "Open Play")
            xg_by_context[ctx] += xg
            shot_list.append({
                "event": s["event"], "player": s.get("player_name", ""),
                "x": s["x"], "y": s["y"], "xg": xg, "minute": s.get("time_min", 0),
                "context": ctx,
                "body": "Head" if is_head else ("Left" if s.get("Left footed") == "Si" else "Right"),
                "big_chance": is_bc,
            })

        big_chances = len(shots[shots["Big Chance"] == "Si"])
        crosses = len(passes[passes["Cross"] == "Si"])
        through_balls = len(passes[passes["Through ball"] == "Si"])

        # ── Pressing ──
        opp_passes_own = len(opp_passes[opp_passes["x"] < 50])
        our_def_opp = len(tdf[(tdf["event"].isin(DEF_ACTIONS)) & (tdf["x"] > 50)])
        ppda = _safe_div(opp_passes_own, our_def_opp)

        def_actions = tdf[tdf["event"].isin(["Tackle", "Interception", "Ball recovery"])]
        def_height = def_actions["x"].mean() if len(def_actions) > 0 else 50
        high_regains = len(tdf[(tdf["event"] == "Ball recovery") & (tdf["x"] > 50)])

        # Counterpress (recoveries within 5 seconds concept — approximate by recoveries in opp half)
        counterpress = len(tdf[(tdf["event"] == "Ball recovery") & (tdf["x"] > 60)])

        # ── Transition ──
        fast_break_shots = len(shots[shots["Fast break"] == "Si"])
        opp_fb_shots = len(opp_shots[opp_shots["Fast break"] == "Si"])
        transition_xg_for = sum(s["xg"] for s in shot_list if s["context"] == "Fast Break")
        # opponent transition xG against
        opp_fb_xg = 0
        for _, s in opp_shots[opp_shots["Fast break"] == "Si"].iterrows():
            opp_fb_xg += _xg_from_distance(s["x"], s["y"], s.get("Head") == "Si", s.get("Big Chance") == "Si")

        # ── Set Pieces ──
        sp_shots = len(shots[(shots["Set piece"] == "Si") | (shots["From corner"] == "Si")])
        sp_goals = len(goals[(goals["Set piece"] == "Si") | (goals["From corner"] == "Si")])
        opp_sp_shots = len(opp_shots[(opp_shots["Set piece"] == "Si") | (opp_shots["From corner"] == "Si")])
        corners = len(tdf[tdf["Corner taken"] == "Si"])

        # ── Duels ──
        tackles_data = tdf[tdf["event"] == "Tackle"]
        aerials_data = tdf[tdf["event"] == "Aerial"]
        take_ons_data = tdf[tdf["event"] == "Take On"]

        # ── Game Story ──
        h1_shots = len(shots[shots["time_min"] <= 45])
        h2_shots = len(shots[shots["time_min"] > 45])
        h1_xg = sum(s["xg"] for s in shot_list if s["minute"] <= 45)
        h2_xg = sum(s["xg"] for s in shot_list if s["minute"] > 45)

        # ── xG Timeline (rolling) ──
        sorted_shots = sorted(shot_list, key=lambda s: s["minute"])
        xg_timeline = []
        cum_xg = 0
        for s in sorted_shots:
            cum_xg += s["xg"]
            xg_timeline.append({"minute": s["minute"], "cum_xg": round(cum_xg, 3), "event": s["event"], "player": s["player"]})

        report[side] = {
            "team": team_name,
            # Control
            "possession": possession,
            "field_tilt": field_tilt,
            "pass_accuracy": _safe_pct((passes["outcome"]==1).sum(), len(passes)),
            "passes": len(passes),
            # Progression
            "prog_passes": len(prog_passes),
            "line_breaks": len(line_breaks),
            "ft_entries": len(ft_entries),
            "box_entries": len(box_entries),
            "lane_left": _safe_pct(left, total_lane),
            "lane_center": _safe_pct(center, total_lane),
            "lane_right": _safe_pct(right, total_lane),
            "switches": switches,
            # Creation
            "xg": round(xg_total, 2),
            "xg_by_context": {k: round(v, 2) for k, v in xg_by_context.items()},
            "shots": len(shots),
            "shots_on_target": len(tdf[tdf["event"].isin(["Goal", "Saved Shot"])]),
            "goals": len(goals),
            "big_chances": big_chances,
            "crosses": crosses,
            "through_balls": through_balls,
            "shot_list": shot_list,
            "xg_timeline": xg_timeline,
            # Pressing
            "ppda": ppda,
            "def_height": round(def_height, 1),
            "high_regains": high_regains,
            "counterpress": counterpress,
            "tackles": len(tackles_data),
            "tackles_won": len(tackles_data[tackles_data["outcome"]==1]),
            "interceptions": len(tdf[tdf["event"] == "Interception"]),
            "recoveries": len(tdf[tdf["event"] == "Ball recovery"]),
            "clearances": len(tdf[tdf["event"] == "Clearance"]),
            # Transition
            "fast_break_shots": fast_break_shots,
            "transition_xg_for": round(transition_xg_for, 2),
            "transition_xg_against": round(opp_fb_xg, 2),
            "opp_fast_break_shots": opp_fb_shots,
            # Set pieces
            "corners": corners,
            "sp_shots": sp_shots,
            "sp_goals": sp_goals,
            "opp_sp_shots": opp_sp_shots,
            # Duels
            "aerials_won": len(aerials_data[aerials_data["outcome"]==1]),
            "aerials_total": len(aerials_data),
            "take_ons_won": len(take_ons_data[take_ons_data["outcome"]==1]),
            "take_ons_total": len(take_ons_data),
            "fouls_committed": len(tdf[(tdf["event"]=="Foul") & (tdf["outcome"]==0)]),
            "yellow_cards": len(tdf[(tdf["event"]=="Card") & (tdf["Yellow Card"]=="Si")]),
            "red_cards": len(tdf[(tdf["event"]=="Card") & (tdf["Red Card"]=="Si")]),
            # Halves
            "h1_xg": round(h1_xg, 2),
            "h2_xg": round(h2_xg, 2),
            "h1_shots": h1_shots,
            "h2_shots": h2_shots,
        }

    # ── Game Story Classification ──
    h = report["home"]
    a = report["away"]
    total_shots = h["shots"] + a["shots"]
    total_xg = h["xg"] + a["xg"]
    xg_diff = abs(h["xg"] - a["xg"])
    poss_diff = abs(h["possession"] - a["possession"])
    fb_total = h["fast_break_shots"] + a["fast_break_shots"]
    sp_total = h["sp_goals"] + a["sp_goals"]

    if xg_diff > 1.5 and poss_diff > 10:
        game_story = "Controlled Dominance"
    elif fb_total > 4:
        game_story = "Transition Battle"
    elif total_shots > 30 and total_xg > 3:
        game_story = "Open & Chaotic"
    elif total_shots < 16:
        game_story = "Cagey / Low-Block Struggle"
    elif sp_total >= 2:
        game_story = "Set-Piece Decided"
    elif poss_diff > 15 and xg_diff < 0.5:
        game_story = "Sterile Dominance"
    elif fb_total > 2:
        game_story = "Transition-Heavy"
    else:
        game_story = "Competitive / Balanced"

    report["game_story"] = game_story

    return report


# ══════════════════════════════════════════════════════════════════════════
#  PLAYER ROLE PROFILES (for a specific team in recent matches)
# ══════════════════════════════════════════════════════════════════════════
def compute_player_roles(league_folder: str, team_name: str, last_n: int = 5) -> list:
    """
    Role-based player profiles: touches by zone, progressive actions,
    chance creation, ball losses, duel profile, defensive contribution.
    """
    df = load_league_data(league_folder)
    ml = get_match_list(league_folder)
    tm = ml[(ml["home_team"] == team_name) | (ml["away_team"] == team_name)]
    tm = tm.sort_values("week", ascending=False).head(last_n)
    mids = tm["match_id"].tolist()
    n = len(mids)

    tdf = df[(df["match_id"].isin(mids)) & (df["team_name"] == team_name) & (df["player_name"].notna())]

    players = []
    for (pid, pname), pdf in tdf.groupby(["player_id", "player_name"]):
        pos = pdf["position"].mode()
        position = pos.iloc[0] if len(pos) > 0 else "?"
        jersey = pdf["Jersey Number"].dropna()
        jnum = int(jersey.iloc[0]) if len(jersey) > 0 else 0

        passes = pdf[pdf["event"] == "Pass"]
        passes_end = passes.dropna(subset=["Pass End X", "Pass End Y"])
        shots = pdf[pdf["event"].isin(SHOT_EVENTS)]
        prog = passes_end[(passes_end["Pass End X"] - passes_end["x"]) > 10] if len(passes_end) > 0 else pd.DataFrame()

        # Touch zones
        touches = pdf[pdf["x"].notna()]
        def_third = len(touches[touches["x"] < MID_THIRD_X])
        mid_third = len(touches[(touches["x"] >= MID_THIRD_X) & (touches["x"] < FINAL_THIRD_X)])
        att_third = len(touches[touches["x"] >= FINAL_THIRD_X])

        # xG/xA
        player_xg = 0
        for _, s in shots.iterrows():
            player_xg += _xg_from_distance(s["x"], s["y"], s.get("Head") == "Si", s.get("Big Chance") == "Si")

        # Key passes
        key_p = len(passes[passes.get("Leading to attempt", pd.Series()).notna()]) if "Leading to attempt" in passes.columns else 0

        # Ball losses
        dispossessed = len(pdf[pdf["event"] == "Dispossessed"])
        bad_passes = len(passes[passes["outcome"] == 0])

        players.append({
            "player_id": pid, "name": pname, "position": position, "jersey": jnum,
            "matches": pdf["match_id"].nunique(),
            "touches": len(touches),
            "touch_def": def_third, "touch_mid": mid_third, "touch_att": att_third,
            "passes": len(passes),
            "pass_acc": _safe_pct((passes["outcome"]==1).sum(), len(passes)),
            "prog_passes": len(prog),
            "prog_carries": len(pdf[(pdf["event"]=="Take On") & (pdf["outcome"]==1)]),
            "key_passes": key_p,
            "shots": len(shots),
            "goals": len(pdf[pdf["event"]=="Goal"]),
            "xg": round(player_xg, 2),
            "assists": len(pdf[pdf["Assist"] == 16]) if "Assist" in pdf.columns else 0,
            "crosses": len(passes[passes["Cross"]=="Si"]) if "Cross" in passes.columns else 0,
            "through_balls": len(passes[passes["Through ball"]=="Si"]) if "Through ball" in passes.columns else 0,
            "tackles": len(pdf[pdf["event"]=="Tackle"]),
            "tackles_won": len(pdf[(pdf["event"]=="Tackle") & (pdf["outcome"]==1)]),
            "interceptions": len(pdf[pdf["event"]=="Interception"]),
            "recoveries": len(pdf[pdf["event"]=="Ball recovery"]),
            "aerials_won": len(pdf[(pdf["event"]=="Aerial") & (pdf["outcome"]==1)]),
            "aerials_total": len(pdf[pdf["event"]=="Aerial"]),
            "take_ons": len(pdf[pdf["event"]=="Take On"]),
            "take_ons_won": len(pdf[(pdf["event"]=="Take On") & (pdf["outcome"]==1)]),
            "dispossessed": dispossessed,
            "bad_passes": bad_passes,
            "ball_losses": dispossessed + bad_passes,
            "fouls": len(pdf[(pdf["event"]=="Foul") & (pdf["outcome"]==0)]),
        })

    # Sort by touches (involvement)
    players.sort(key=lambda p: p["touches"], reverse=True)
    return players


# ══════════════════════════════════════════════════════════════════════════
#  PLAN vs REALITY (auto-generate tactical targets from team profile)
# ══════════════════════════════════════════════════════════════════════════
def generate_plan_targets(our_profile: dict, opp_profile: dict) -> list:
    """Generate pre-match tactical targets based on profiles."""
    targets = []

    # PPDA target
    if opp_profile.get("ppda", 10) > 11:
        targets.append({"metric": "PPDA", "target": "< 9.0", "rationale": "Opponent passive — press them high"})
    else:
        targets.append({"metric": "PPDA", "target": "< 11.0", "rationale": "Match opponent pressing intensity"})

    # Box entries
    if opp_profile.get("def_action_height", 50) < 42:
        targets.append({"metric": "Box Entries", "target": "> 12", "rationale": "Opponent deep block — need box entries"})
    else:
        targets.append({"metric": "Box Entries", "target": "> 8", "rationale": "Target final-third penetration"})

    # xG target
    avg_xg = our_profile.get("xg_per_match", 1.2)
    targets.append({"metric": "xG", "target": f"> {max(avg_xg, 1.0):.1f}", "rationale": "Maintain or exceed scoring rate"})

    # Transition control
    if opp_profile.get("fast_break_shots_pm", 0) > 1:
        targets.append({"metric": "Transition xG Against", "target": "< 0.30", "rationale": "Opponent dangerous in transition"})
    else:
        targets.append({"metric": "Transition xG Against", "target": "< 0.50", "rationale": "Standard transition control"})

    # Opponent central access
    if opp_profile.get("lane_distribution", {}).get("center", 33) > 38:
        targets.append({"metric": "Central Access Allowed", "target": "< 35%", "rationale": "Block opponent central play"})

    # Possession target
    targets.append({"metric": "Possession", "target": f"> {our_profile.get('possession_pct', 50):.0f}%",
                     "rationale": "Control tempo"})

    # Set piece defense
    if opp_profile.get("sp_shots_pm", 0) > 2:
        targets.append({"metric": "Set-Piece Shots Conceded", "target": "< 3", "rationale": "Opponent strong from set pieces"})

    return targets


def evaluate_plan(targets: list, actual_report: dict, side: str) -> list:
    """Compare plan targets vs actual post-match numbers."""
    data = actual_report.get(side, {})
    results = []

    for t in targets:
        metric = t["metric"]
        target_str = t["target"]
        actual = None
        status = "amber"  # default

        if metric == "PPDA":
            actual = data.get("ppda", 0)
        elif metric == "Box Entries":
            actual = data.get("box_entries", 0)
        elif metric == "xG":
            actual = data.get("xg", 0)
        elif metric == "Transition xG Against":
            actual = data.get("transition_xg_against", 0)
        elif metric == "Central Access Allowed":
            actual = data.get("lane_center", 33)
        elif metric == "Possession":
            actual = data.get("possession", 50)
        elif metric == "Set-Piece Shots Conceded":
            actual = data.get("opp_sp_shots", 0)

        if actual is not None:
            # Parse target
            if "<" in target_str:
                threshold = float(target_str.replace("<", "").replace(">", "").replace("%", "").strip())
                status = "green" if actual < threshold else ("amber" if actual < threshold * 1.2 else "red")
            elif ">" in target_str:
                threshold = float(target_str.replace(">", "").replace("%", "").strip())
                status = "green" if actual > threshold else ("amber" if actual > threshold * 0.8 else "red")

        results.append({
            **t,
            "actual": actual if actual is not None else "N/A",
            "status": status,
        })

    return results
