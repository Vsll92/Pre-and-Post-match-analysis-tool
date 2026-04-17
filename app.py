"""
═══════════════════════════════════════════════════════════════════════════════
  FOOTBALL ANALYTICS PRO — Multi-League Match Intelligence Dashboard
  Stack: Dash 2.x + Plotly + Flask
  Default: RC Lens (Sang et Or)
  Data: Auto-discovers league-season folders in data/
═══════════════════════════════════════════════════════════════════════════════
"""

import dash
from dash import dcc, html, Input, Output, State, callback, no_update
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import os, sys

from data_loader import (
    discover_leagues, load_league_data, get_match_list, get_teams,
    get_match_data, filter_by_period, filter_by_minutes,
    compute_league_table, compute_match_stats, get_player_stats,
    get_match_lineup, get_head_to_head, get_top_scorers, get_top_assists,
    get_week_fixtures, get_team_results,
    get_logo_base64, short, team_color, TEAM_COLORS,
    DEFAULT_CLUB, LENS_GOLD, LENS_RED,
)
from components.charts import (
    match_stats_bars, shot_map, pass_map,
    defensive_map, pass_network, match_timeline, player_radar,
    player_comparison_radar, possession_zones, team_form_chart,
    shot_quality_scatter, BG, CARD_BG, GRID, TEXT, MUTED, GOLD,
    ACCENT_GREEN, ACCENT_BLUE, ACCENT_RED, ACCENT_PURPLE, _tmpl,
)
from components.heatmaps import (
    action_heatmap, touch_heatmap, pass_origin_heatmap,
    reception_heatmap, defensive_heatmap, shot_heatmap,
    zone_occupancy_heatmap, player_season_heatmap,
)
from components.report_pages import build_pre_match_report, build_post_match_report

# ═══════════════════════════════════════════════════════════════════════════
#  INIT
# ═══════════════════════════════════════════════════════════════════════════
print("⚽ Discovering leagues...")
leagues = discover_leagues()
if not leagues:
    print("❌ No data found in data/ folder. Add league-season subfolders with CSVs.")
    sys.exit(1)

DEFAULT_LEAGUE = leagues[0]["folder"]
for lg in leagues:
    print(f"  📂 {lg['display_name']} — {lg['csv_count']} matches")

print(f"\n⚽ Loading default league: {DEFAULT_LEAGUE}")
_ = load_league_data(DEFAULT_LEAGUE)
ml = get_match_list(DEFAULT_LEAGUE)
teams = get_teams(DEFAULT_LEAGUE)
print(f"✅ {len(ml)} matches, {len(teams)} teams loaded")

app = dash.Dash(
    __name__,
    suppress_callback_exceptions=True,
    title="Football Analytics Pro",
    update_title="Loading…",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server

# ═══════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════════
def logo_img(team, size=40):
    src = get_logo_base64(team)
    if src:
        return html.Img(src=src, style={"width": f"{size}px", "height": f"{size}px", "objectFit": "contain"})
    return html.Span(short(team)[:3], style={"fontWeight": "700", "fontSize": f"{size//3}px"})

def kpi(val, label, color=GOLD):
    return html.Div(className="kpi", children=[
        html.Div(str(val), className="kpi-v", style={"color": color}),
        html.Div(label, className="kpi-l"),
    ])

def card(title, children, **kwargs):
    return html.Div(className="card", children=[
        html.Div(title, className="card-t") if title else None,
        *(children if isinstance(children, list) else [children]),
    ], **kwargs)

def form_dots(form_list):
    return html.Span([html.Span(r, className=f"form-dot form-{r}") for r in form_list])

def empty_fig(h=380):
    fig = go.Figure()
    fig.update_layout(paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG, height=h,
                      font=dict(color=TEXT), xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig

def match_opts(lf):
    ml = get_match_list(lf)
    opts = []
    for _, r in ml.sort_values(["week", "local_date"]).iterrows():
        label = f"W{r['week']}  {short(r['home_team'])} {r['home_goals']}-{r['away_goals']} {short(r['away_team'])}  ({r['local_date']})"
        opts.append({"label": label, "value": r["match_id"]})
    return opts

def team_opts(lf):
    return [{"label": short(t), "value": t} for t in get_teams(lf)]

def week_opts(lf):
    ml = get_match_list(lf)
    return [{"label": f"Matchweek {int(w)}", "value": int(w)} for w in sorted(ml["week"].unique())]

def find_default_team(lf):
    """Return Lens if in this league, else first team."""
    teams = get_teams(lf)
    if DEFAULT_CLUB in teams:
        return DEFAULT_CLUB
    return teams[0] if teams else None


# ═══════════════════════════════════════════════════════════════════════════
#  LAYOUT
# ═══════════════════════════════════════════════════════════════════════════
lens_logo_b64 = get_logo_base64(DEFAULT_CLUB)

app.layout = html.Div(style={"backgroundColor": "#0B0E11", "minHeight": "100vh"}, children=[
    # Store for current league
    dcc.Store(id="store-league", data=DEFAULT_LEAGUE),

    # ── Header ─────────────────────────────────────────────────────────
    html.Div(className="hdr", children=[
        html.Img(src=lens_logo_b64, className="hdr-logo") if lens_logo_b64 else html.Span("⚽", style={"fontSize": "24px"}),
        html.Div("Football Analytics Pro", className="hdr-title"),
        html.Div(className="hdr-sub", children=[
            html.Span(className="pulse"),
            html.Span("Multi-League · Eventing Data Engine"),
        ]),
        html.Div(className="hdr-league-sel", children=[
            dcc.Dropdown(
                id="league-selector",
                options=[{"label": lg["display_name"], "value": lg["folder"]} for lg in leagues],
                value=DEFAULT_LEAGUE,
                clearable=False, className="dd",
            ),
        ]),
    ]),

    # ── Tabs ───────────────────────────────────────────────────────────
    dcc.Tabs(id="tabs", value="tab-overview", className="custom-tabs", children=[
        dcc.Tab(label="📊 Overview", value="tab-overview", className="tab", selected_className="tab tab--selected"),
        dcc.Tab(label="⚽ Match Center", value="tab-match", className="tab", selected_className="tab tab--selected"),
        dcc.Tab(label="⚔️ Head-to-Head", value="tab-h2h", className="tab", selected_className="tab tab--selected"),
        dcc.Tab(label="👤 Player Hub", value="tab-players", className="tab", selected_className="tab tab--selected"),
        dcc.Tab(label="🗺️ Pitch Maps", value="tab-maps", className="tab", selected_className="tab tab--selected"),
        dcc.Tab(label="📈 Trends", value="tab-trends", className="tab", selected_className="tab tab--selected"),
        dcc.Tab(label="📋 Match Reports", value="tab-reports", className="tab", selected_className="tab tab--selected"),
    ]),

    html.Div(id="tab-content", className="content"),
])


# ═══════════════════════════════════════════════════════════════════════════
#  TAB ROUTER
# ═══════════════════════════════════════════════════════════════════════════
@callback(Output("tab-content", "children"),
          Input("tabs", "value"), Input("league-selector", "value"))
def route(tab, lf):
    if tab == "tab-overview": return page_overview(lf)
    if tab == "tab-match": return page_match(lf)
    if tab == "tab-h2h": return page_h2h(lf)
    if tab == "tab-players": return page_players(lf)
    if tab == "tab-maps": return page_maps(lf)
    if tab == "tab-trends": return page_trends(lf)
    if tab == "tab-reports": return page_reports(lf)
    return html.Div("Select a tab")


# ═══════════════════════════════════════════════════════════════════════════
#  TAB 1: OVERVIEW (with sub-tabs: Home Page + General Stats)
# ═══════════════════════════════════════════════════════════════════════════
def page_overview(lf):
    dt = find_default_team(lf)
    return html.Div([
        html.Div(className="fbar", children=[
            html.Div(className="fg", children=[
                html.Div("My Club", className="fl"),
                dcc.Dropdown(id="ov-team", options=team_opts(lf), value=dt, clearable=False, className="dd"),
            ]),
            html.Div(className="fg", children=[
                html.Div("View", className="fl"),
                dcc.Dropdown(id="ov-sub", options=[
                    {"label": "🏠 Home Page", "value": "home"},
                    {"label": "📊 General Stats", "value": "stats"},
                ], value="home", clearable=False, className="dd"),
            ]),
        ]),
        html.Div(id="ov-content"),
    ])


@callback(Output("ov-content", "children"),
          Input("ov-team", "value"), Input("ov-sub", "value"), Input("league-selector", "value"))
def update_overview(team, sub, lf):
    if not team:
        return html.Div()
    if sub == "home":
        return _overview_home(lf, team)
    return _overview_stats(lf, team)


def _overview_home(lf, team):
    """Home Page: club header, club summary (API-powered), recent form, key stats."""
    ml = get_match_list(lf)
    lt = compute_league_table(lf)
    tr = get_team_results(lf, team)
    tc = team_color(team)

    pos = lt[lt["Team"] == team].index[0] + 1 if team in lt["Team"].values else "?"
    row = lt[lt["Team"] == team].iloc[0] if team in lt["Team"].values else {}

    # Club header
    header = html.Div(className="score-ban", children=[
        html.Div(className="score-row", children=[
            logo_img(team, 64),
            html.Div([
                html.Div(short(team), style={"fontFamily": "Orbitron", "fontSize": "28px", "fontWeight": "900", "color": tc}),
                html.Div(f"#{pos} · {row.get('Pts',0)} pts · {row.get('W',0)}W {row.get('D',0)}D {row.get('L',0)}L · GD {row.get('GD',0):+d}", className="score-meta"),
            ]),
        ]),
    ])

    # KPIs
    kpis = html.Div(className="row", children=[
        html.Div(className="c3", children=[kpi(row.get("Pts", 0), "Points", GOLD)]),
        html.Div(className="c3", children=[kpi(row.get("W", 0), "Wins", ACCENT_GREEN)]),
        html.Div(className="c3", children=[kpi(row.get("GF", 0), "Goals For", ACCENT_BLUE)]),
        html.Div(className="c3", children=[kpi(f"{row.get('GD', 0):+d}", "Goal Diff",
                                                ACCENT_GREEN if row.get("GD", 0) > 0 else ACCENT_RED)]),
    ])

    # Club summary — AI-generated or fallback
    summary_card = _club_summary_card(team, lf)

    # Recent form
    recent = _results_table(tr.sort_values("week", ascending=False).head(5), team)
    form = team_form_chart(ml, team, tc)

    return html.Div([
        header, kpis,
        html.Div(className="row", children=[
            html.Div(className="c6", children=[summary_card]),
            html.Div(className="c6", children=[
                card("Points Progression", [dcc.Graph(figure=form, config={"displayModeBar": False})]),
            ]),
        ]),
        card("Recent Results", [recent]),
    ])


def _club_summary_card(team, lf):
    """Generate club summary using Anthropic API if available, else a placeholder."""
    import os
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")

    if api_key:
        try:
            import requests
            league_display = lf.replace("_", " ")
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": api_key, "content-type": "application/json", "anthropic-version": "2023-06-01"},
                json={
                    "model": "claude-sonnet-4-20250514",
                    "max_tokens": 500,
                    "messages": [{"role": "user", "content":
                        f"Write a concise 4-5 sentence club profile for {team} competing in {league_display}. "
                        f"Include: founded year, stadium name & capacity, city, nickname, "
                        f"historical highlights (major trophies), and current era identity. "
                        f"Be factual and professional. No markdown formatting."}],
                },
                timeout=15,
            )
            if resp.status_code == 200:
                data = resp.json()
                text = data["content"][0]["text"]
                return card("🏟️ Club Profile", [
                    html.Div(text, style={"fontSize": "13px", "lineHeight": "1.7", "color": TEXT}),
                    html.Div("Generated by Claude AI", style={"fontSize": "9px", "color": MUTED, "marginTop": "8px", "fontStyle": "italic"}),
                ])
        except Exception:
            pass

    # Fallback: basic info
    return card("🏟️ Club Profile", [
        html.Div(f"{short(team)} — {lf.replace('_', ' ')}", style={"fontSize": "14px", "fontWeight": "600", "marginBottom": "8px"}),
        html.Div("Set ANTHROPIC_API_KEY environment variable to auto-generate detailed club profiles with stadium, history, and more.",
                 style={"fontSize": "12px", "color": MUTED, "lineHeight": "1.6"}),
    ])


def _overview_stats(lf, team):
    """General Stats: league table, top scorers, top assists, fixtures, all results."""
    ml = get_match_list(lf)
    lt = compute_league_table(lf)
    tr = get_team_results(lf, team)
    tc = team_color(team)
    max_week = int(ml["week"].max())

    # Club header (compact)
    pos = lt[lt["Team"] == team].index[0] + 1 if team in lt["Team"].values else "?"
    row = lt[lt["Team"] == team].iloc[0] if team in lt["Team"].values else {}

    header = html.Div(className="score-ban", style={"padding": "16px 30px"}, children=[
        html.Div(className="score-row", children=[
            logo_img(team, 48),
            html.Div([
                html.Div(short(team), style={"fontFamily": "Orbitron", "fontSize": "22px", "fontWeight": "900", "color": tc}),
                html.Div(f"#{pos} · {row.get('Pts',0)} pts · {row.get('W',0)}W {row.get('D',0)}D {row.get('L',0)}L", className="score-meta"),
            ]),
        ]),
    ])

    # KPIs
    kpis = html.Div(className="row", children=[
        html.Div(className="c3", children=[kpi(row.get("Pts", 0), "Points", GOLD)]),
        html.Div(className="c3", children=[kpi(row.get("W", 0), "Wins", ACCENT_GREEN)]),
        html.Div(className="c3", children=[kpi(row.get("GF", 0), "Goals For", ACCENT_BLUE)]),
        html.Div(className="c3", children=[kpi(f"{row.get('GD', 0):+d}", "Goal Diff",
                                                ACCENT_GREEN if row.get("GD", 0) > 0 else ACCENT_RED)]),
    ])

    # League table
    league_table = _league_mini_table(lt)

    # Top scorers + assists
    scorers = get_top_scorers(lf)
    assists = get_top_assists(lf)

    def _top_table(df, col, title, emoji):
        rows = []
        for i, (_, r) in enumerate(df.head(10).iterrows()):
            rows.append(html.Tr([
                html.Td(str(i+1), style={"color": GOLD, "fontWeight": "700"}),
                html.Td(html.Div(className="team-cell", children=[logo_img(r["team_name"], 18), html.Span(r["player_name"])]),
                         style={"textAlign": "left"}),
                html.Td(r["team_short"]),
                html.Td(r["matches"]),
                html.Td(html.Span(str(r[col]), className="pts-hl")),
            ]))
        return card(f"{emoji} {title}", [html.Table(className="tbl", children=[
            html.Thead(html.Tr([html.Th("#"), html.Th("Player"), html.Th("Team"), html.Th("MP"), html.Th(col.title())])),
            html.Tbody(rows),
        ])])

    sc = _top_table(scorers, "goals", "Top Scorers", "🏅") if not scorers.empty else html.Div()
    ac = _top_table(assists, "assists", "Top Assists", "🎯") if not assists.empty else html.Div()

    # Recent results + form chart
    recent = _results_table(tr.sort_values("week", ascending=False).head(5), team)
    form = team_form_chart(ml, team, tc)

    # Fixtures
    last_played_week = int(tr["week"].max()) if not tr.empty else max_week
    last_fixtures = _fixtures_card(lf, last_played_week, f"Matchweek {last_played_week} Results")
    next_week = last_played_week + 1
    next_wk_data = get_week_fixtures(lf, next_week)
    if not next_wk_data.empty:
        next_fixtures = _fixtures_card(lf, next_week, f"Matchweek {next_week} Fixtures")
    else:
        next_fixtures = card("Upcoming Fixtures", [html.Div("No upcoming fixtures found", style={"color": MUTED, "textAlign": "center", "padding": "20px"})])

    return html.Div([
        header, kpis,
        html.Div(className="row", children=[
            html.Div(className="c6", children=[league_table]),
            html.Div(className="c6", children=[
                card("Points Progression", [dcc.Graph(figure=form, config={"displayModeBar": False})]),
            ]),
        ]),
        html.Div(className="row", children=[
            html.Div(className="c6", children=[sc]),
            html.Div(className="c6", children=[ac]),
        ]),
        html.Div(className="row", children=[
            html.Div(className="c6", children=[card("Recent Results", [recent])]),
            html.Div(className="c6", children=[
                html.Div(className="row", style={"flexDirection": "column", "gap": "14px"}, children=[
                    last_fixtures, next_fixtures,
                ]),
            ]),
        ]),
    ])


def _results_table(tr_df, team):
    rows = []
    for _, r in tr_df.iterrows():
        badge = html.Span(r["result"], className=f"badge badge-{r['result']}")
        rows.append(html.Tr([
            html.Td(f"W{int(r['week'])}"),
            html.Td(html.Div(className="team-cell", children=[logo_img(r["opponent"], 20), html.Span(short(r["opponent"]))]),
                     style={"textAlign": "left"}),
            html.Td(r["venue"]),
            html.Td(f"{r['gf']}-{r['ga']}", style={"fontWeight": "700"}),
            html.Td(badge),
        ]))
    return html.Table(className="tbl", children=[
        html.Thead(html.Tr([html.Th("Wk"), html.Th("Opponent"), html.Th("H/A"), html.Th("Score"), html.Th("")])),
        html.Tbody(rows),
    ])


def _league_mini_table(lt):
    rows = []
    for i, r in lt.iterrows():
        rank = i + 1
        cls = "rk-1" if rank == 1 else "rk-2" if rank == 2 else "rk-3" if rank == 3 else "rk-ucl" if rank <= 5 else "rk-rel" if rank >= 17 else ""
        rows.append(html.Tr([
            html.Td(html.Span(str(rank), className=f"rk {cls}")),
            html.Td(html.Div(className="team-cell", children=[logo_img(r["Team"], 20), html.Span(r["Short"])]),
                     style={"textAlign": "left"}),
            html.Td(r["P"]),
            html.Td(f"{r['GD']:+d}", style={"color": ACCENT_GREEN if r["GD"] > 0 else (ACCENT_RED if r["GD"] < 0 else TEXT)}),
            html.Td(html.Span(r["Pts"], className="pts-hl")),
            html.Td(form_dots(r["Form"]) if isinstance(r.get("Form"), list) else ""),
        ]))
    return card("League Table", [html.Table(className="tbl", children=[
        html.Thead(html.Tr([html.Th("#"), html.Th("Team"), html.Th("P"), html.Th("GD"), html.Th("Pts"), html.Th("Form")])),
        html.Tbody(rows),
    ])])


def _fixtures_card(lf, week, title):
    fx = get_week_fixtures(lf, week)
    rows = []
    for _, r in fx.iterrows():
        rows.append(html.Tr([
            html.Td(html.Div(className="team-cell", children=[logo_img(r["home_team"], 18), html.Span(short(r["home_team"]))]),
                     style={"textAlign": "left"}),
            html.Td(f"{r['home_goals']}-{r['away_goals']}", style={"fontWeight": "700", "fontFamily": "Orbitron", "fontSize": "14px"}),
            html.Td(html.Div(className="team-cell", style={"justifyContent": "flex-end"},
                             children=[html.Span(short(r["away_team"])), logo_img(r["away_team"], 18)]),
                     style={"textAlign": "right"}),
        ]))
    return card(title, [html.Table(className="tbl", children=[
        html.Thead(html.Tr([html.Th("Home"), html.Th(""), html.Th("Away")])),
        html.Tbody(rows),
    ])])


# ═══════════════════════════════════════════════════════════════════════════
#  TAB 2: MATCH CENTER
# ═══════════════════════════════════════════════════════════════════════════
def page_match(lf):
    dt = find_default_team(lf)
    ml = get_match_list(lf)
    # Default: last Lens match
    tm = ml[(ml["home_team"] == dt) | (ml["away_team"] == dt)] if dt else ml
    default_mid = tm.iloc[-1]["match_id"] if not tm.empty else (ml.iloc[-1]["match_id"] if not ml.empty else None)

    return html.Div([
        html.Div(className="fbar", children=[
            html.Div(className="fg", children=[
                html.Div("Filter Week", className="fl"),
                dcc.Dropdown(id="mc-week", options=week_opts(lf), placeholder="All", className="dd"),
            ]),
            html.Div(className="fg-wide", children=[
                html.Div("Select Match", className="fl"),
                dcc.Dropdown(id="mc-match", options=match_opts(lf), value=default_mid, clearable=False, className="dd"),
            ]),
            html.Div(className="fg", children=[
                html.Div("Half", className="fl"),
                dcc.Dropdown(id="mc-half", options=[
                    {"label": "Full Match", "value": "all"},
                    {"label": "1st Half", "value": "1st"},
                    {"label": "2nd Half", "value": "2nd"},
                ], value="all", clearable=False, className="dd"),
            ]),
            html.Div(className="fg", children=[
                html.Div("Minutes Range", className="fl"),
                dcc.RangeSlider(id="mc-minutes", min=0, max=100, step=1, value=[0, 100],
                                marks={0: "0'", 15: "15'", 30: "30'", 45: "45'", 60: "60'", 75: "75'", 90: "90'", 100: "90+"},
                                tooltip={"placement": "bottom"}),
            ]),
        ]),
        html.Div(id="mc-content"),
    ])


@callback(Output("mc-match", "options"), Input("mc-week", "value"), Input("league-selector", "value"))
def filter_mc_matches(week, lf):
    if week:
        ml = get_match_list(lf)
        fml = ml[ml["week"] == week]
        return [{"label": f"W{r['week']}  {short(r['home_team'])} {r['home_goals']}-{r['away_goals']} {short(r['away_team'])}", "value": r["match_id"]} for _, r in fml.iterrows()]
    return match_opts(lf)


@callback(Output("mc-content", "children"),
          Input("mc-match", "value"), Input("mc-half", "value"),
          Input("mc-minutes", "value"), Input("league-selector", "value"))
def update_match(mid, half, mins, lf):
    if not mid:
        return html.Div()

    stats = compute_match_stats(lf, mid, period=half, min_from=mins[0], min_to=mins[1])
    if not stats:
        return html.Div("No data for this match", style={"color": MUTED, "textAlign": "center", "padding": "40px"})

    h, a = stats["home"], stats["away"]
    hc, ac = team_color(h["team"]), team_color(a["team"])
    if hc == ac:
        ac = ACCENT_BLUE

    ml = get_match_list(lf)
    info_df = ml[ml["match_id"] == mid]
    if info_df.empty:
        return html.Div("Match not found in current season", style={"color": MUTED, "textAlign": "center", "padding": "40px"})
    info = info_df.iloc[0]

    # Full match data (for charts)
    mdf = get_match_data(lf, mid)
    mdf_filtered = filter_by_period(mdf, half)
    mdf_filtered = filter_by_minutes(mdf_filtered, mins[0], mins[1])

    # Score
    banner = html.Div(className="score-ban", children=[
        html.Div(className="score-row", children=[
            html.Div(className="score-team", children=[logo_img(h["team"], 56), html.Div(short(h["team"]), className="score-team-name")]),
            html.Div(f"{h['goals']}  —  {a['goals']}", className="score-num"),
            html.Div(className="score-team", children=[logo_img(a["team"], 56), html.Div(short(a["team"]), className="score-team-name")]),
        ]),
        html.Div(f"Matchweek {info['week']}  ·  {info['local_date']}  ·  {info.get('venue','')}", className="score-meta"),
    ])

    # KPIs
    kpis = html.Div(className="row", style={"gap": "10px"}, children=[
        html.Div(className="c3", children=[kpi(h["shots"], f"Shots ({short(h['team'])})", hc)]),
        html.Div(className="c3", children=[kpi(a["shots"], f"Shots ({short(a['team'])})", ac)]),
        html.Div(className="c3", children=[kpi(f"{h['pass_accuracy']}%", f"Pass% ({short(h['team'])})", hc)]),
        html.Div(className="c3", children=[kpi(f"{a['pass_accuracy']}%", f"Pass% ({short(a['team'])})", ac)]),
    ])

    # Timeline
    timeline = card("Match Timeline", [dcc.Graph(figure=match_timeline(mdf), config={"displayModeBar": False})])

    # Stats + Possession
    stats_chart = card("Match Statistics", [dcc.Graph(figure=match_stats_bars(stats, hc, ac), config={"displayModeBar": False})])
    poss = card("Possession Zones", [dcc.Graph(figure=possession_zones(mdf_filtered, h["team"], a["team"]), config={"displayModeBar": False})])

    # Shots + xG
    shots = card("Shot Map", [dcc.Graph(figure=shot_map(mdf_filtered), config={"displayModeBar": False})])
    xg = card("Shot Quality (xG)", [dcc.Graph(figure=shot_quality_scatter(mdf_filtered), config={"displayModeBar": False})])

    # Lineups
    lineup_data = get_match_lineup(lf, mid)
    lineup_card = _lineup_card(lineup_data)

    return html.Div([
        banner, kpis, timeline,
        html.Div(className="row", children=[html.Div(className="c6", children=[stats_chart]), html.Div(className="c6", children=[poss])]),
        html.Div(className="row", children=[html.Div(className="c6", children=[shots]), html.Div(className="c6", children=[xg])]),
        lineup_card,
    ])


def _lineup_card(data):
    cols = []
    for side in ["home", "away"]:
        sd = data.get(side, {})
        if not sd:
            continue
        team = sd.get("team", "")
        formation = sd.get("formation", "?")
        players = sd.get("players", [])
        starters = [p for p in players if p.get("starter")]
        subs = [p for p in players if not p.get("starter")]

        items = []
        items.append(html.H4([logo_img(team, 20), short(team)]))
        items.append(html.Div(formation, className="lineup-formation"))
        for p in starters:
            items.append(html.Div(className="lineup-player", children=[
                html.Span(str(p["jersey"]), className="lineup-jersey"),
                html.Span(p["position"], className="lineup-pos"),
                html.Span(p["name"]),
            ]))
        if subs:
            items.append(html.Div("Substitutes", style={"fontSize": "10px", "color": MUTED, "textTransform": "uppercase",
                                                          "letterSpacing": "1px", "marginTop": "10px", "marginBottom": "6px"}))
            for p in subs[:5]:
                items.append(html.Div(className="lineup-player lineup-sub", children=[
                    html.Span(str(p["jersey"]), className="lineup-jersey"),
                    html.Span(p["position"], className="lineup-pos"),
                    html.Span(p["name"]),
                ]))
        cols.append(html.Div(className="lineup-team", children=items))

    return card("Lineups & Formation", [html.Div(className="lineup-grid", children=cols)])


# ═══════════════════════════════════════════════════════════════════════════
#  TAB 4: HEAD-TO-HEAD (comprehensive rewrite)
# ═══════════════════════════════════════════════════════════════════════════
def page_h2h(lf):
    dt = find_default_team(lf)
    teams = get_teams(lf)
    team_b = [t for t in teams if t != dt]
    return html.Div([
        html.Div(className="fbar", children=[
            html.Div(className="fg", children=[
                html.Div("Team A", className="fl"),
                dcc.Dropdown(id="h2h-a", options=team_opts(lf), value=dt, clearable=False, className="dd"),
            ]),
            html.Div(className="fg", children=[
                html.Div("Team B", className="fl"),
                dcc.Dropdown(id="h2h-b", options=team_opts(lf), value=team_b[0] if team_b else None, clearable=False, className="dd"),
            ]),
        ]),
        dcc.Loading(type="circle", color=GOLD, children=[
            html.Div(id="h2h-content"),
        ]),
    ])


@callback(Output("h2h-content", "children"),
          Input("h2h-a", "value"), Input("h2h-b", "value"), Input("league-selector", "value"))
def update_h2h(ta, tb, lf):
    if not ta or not tb or ta == tb:
        return html.Div("Select two different teams", style={"color": MUTED, "textAlign": "center", "padding": "40px"})
    from components.h2h_engine import build_h2h_page
    return build_h2h_page(lf, ta, tb)


# ═══════════════════════════════════════════════════════════════════════════
#  TAB 5: PLAYER HUB (with comparison)
# ═══════════════════════════════════════════════════════════════════════════
def page_players(lf):
    dt = find_default_team(lf)
    return html.Div([
        html.Div(className="fbar", children=[
            html.Div(className="fg", children=[
                html.Div("Team", className="fl"),
                dcc.Dropdown(id="pl-team", options=team_opts(lf), value=dt, className="dd"),
            ]),
            html.Div(className="fg", children=[
                html.Div("Position", className="fl"),
                dcc.Dropdown(id="pl-pos", options=[{"label": p, "value": p} for p in
                    ["GK","CB","LB","RB","LWB","RWB","CDM","CM","MC","CAM","LM","RM","LW","RW","SS","CF"]],
                    placeholder="All", className="dd"),
            ]),
            html.Div(className="fg", children=[
                html.Div("Player A", className="fl"),
                dcc.Dropdown(id="pl-a", placeholder="Select player…", className="dd"),
            ]),
            html.Div(className="fg", children=[
                html.Div("Player B (compare)", className="fl"),
                dcc.Dropdown(id="pl-b", placeholder="Optional…", className="dd"),
            ]),
        ]),
        html.Div(id="pl-content"),
    ])


@callback(Output("pl-a", "options"), Output("pl-b", "options"),
          Input("pl-team", "value"), Input("pl-pos", "value"), Input("league-selector", "value"))
def update_player_opts(team, pos, lf):
    ps = get_player_stats(lf, team)
    if pos:
        ps = ps[ps["position"] == pos]
    opts = [{"label": f"#{r['jersey']} {r['player_name']} ({r['team_short']}, {r['position']})", "value": r["player_id"]}
            for _, r in ps.iterrows()]
    return opts, opts


@callback(Output("pl-content", "children"),
          Input("pl-a", "value"), Input("pl-b", "value"),
          Input("pl-team", "value"), Input("pl-pos", "value"),
          Input("league-selector", "value"))
def update_players(pa, pb, team, pos, lf):
    ps = get_player_stats(lf, team)
    if pos:
        ps = ps[ps["position"] == pos]

    content = []

    # Player A card
    if pa:
        p = ps[ps["player_id"] == pa]
        if not p.empty:
            p = p.iloc[0]
            tc = team_color(p["team_name"])
            content.append(html.Div(className="score-ban", children=[
                html.Div(className="score-row", children=[
                    logo_img(p["team_name"], 44),
                    html.Div([
                        html.Div(f"#{p['jersey']} {p['player_name']}", style={"fontFamily": "Orbitron", "fontSize": "22px", "fontWeight": "700"}),
                        html.Div(f"{p['position']} · {p['team_short']} · {p['matches']} matches", className="score-meta"),
                    ]),
                ]),
                html.Div(className="row", style={"marginTop": "14px", "justifyContent": "center", "gap": "8px"}, children=[
                    kpi(p["goals"], "Goals", ACCENT_GREEN), kpi(p["assists"], "Assists", ACCENT_BLUE),
                    kpi(p["shots"], "Shots", GOLD), kpi(f"{p['pass_accuracy']}%", "Pass%", TEXT),
                    kpi(p["tackles"], "Tackles", ACCENT_GREEN), kpi(p["interceptions"], "Intercepts", ACCENT_BLUE),
                ]),
            ]))

            # Radar or comparison radar
            if pb:
                p2 = ps[ps["player_id"] == pb]
                if not p2.empty:
                    p2 = p2.iloc[0]
                    tc2 = team_color(p2["team_name"])
                    if tc2 == tc: tc2 = ACCENT_BLUE
                    fig = player_comparison_radar(p.to_dict(), p["player_name"], tc,
                                                  p2.to_dict(), p2["player_name"], tc2)
                    content.append(html.Div(className="row", children=[
                        html.Div(className="c6", children=[card("Player Comparison Radar", [dcc.Graph(figure=fig, config={"displayModeBar": False})])]),
                        html.Div(className="c6", children=[card("Player Heatmap", [dcc.Graph(figure=_player_heatmap(lf, pa), config={"displayModeBar": False})])]),
                    ]))
                else:
                    fig = player_radar(p.to_dict(), p["player_name"], tc)
                    content.append(html.Div(className="row", children=[
                        html.Div(className="c6", children=[card("Player Radar", [dcc.Graph(figure=fig, config={"displayModeBar": False})])]),
                        html.Div(className="c6", children=[card("Player Heatmap", [dcc.Graph(figure=_player_heatmap(lf, pa), config={"displayModeBar": False})])]),
                    ]))
            else:
                fig = player_radar(p.to_dict(), p["player_name"], tc)
                content.append(html.Div(className="row", children=[
                    html.Div(className="c6", children=[card("Player Radar", [dcc.Graph(figure=fig, config={"displayModeBar": False})])]),
                    html.Div(className="c6", children=[card("Player Heatmap", [dcc.Graph(figure=_player_heatmap(lf, pa), config={"displayModeBar": False})])]),
                ]))

    # Table
    tdf = ps.head(50)[["player_name", "team_short", "position", "jersey", "matches", "goals", "assists",
                        "shots", "shots_on_target", "pass_accuracy", "key_passes",
                        "tackles", "interceptions", "recoveries", "yellow_cards"]].copy()
    tdf.columns = ["Player", "Team", "Pos", "#", "MP", "G", "A", "Sh", "SOT", "Pass%", "KP", "Tkl", "Int", "Rec", "YC"]
    rows = [html.Tr([html.Td(r[c]) for c in tdf.columns]) for _, r in tdf.iterrows()]
    content.append(card("Player Statistics", [html.Div(style={"overflowX": "auto"}, children=[html.Table(className="tbl", children=[
        html.Thead(html.Tr([html.Th(c) for c in tdf.columns])),
        html.Tbody(rows),
    ])])]))

    return html.Div(content)


def _player_heatmap(lf, pid):
    df = load_league_data(lf)
    return player_season_heatmap(df, pid)


# ═══════════════════════════════════════════════════════════════════════════
#  TAB 6: PITCH MAPS
# ═══════════════════════════════════════════════════════════════════════════
def page_maps(lf):
    dt = find_default_team(lf)
    ml = get_match_list(lf)
    tm = ml[(ml["home_team"] == dt) | (ml["away_team"] == dt)] if dt else ml
    default_mid = tm.iloc[-1]["match_id"] if not tm.empty else (ml.iloc[-1]["match_id"] if not ml.empty else None)

    return html.Div([
        html.Div(className="fbar", children=[
            html.Div(className="fg-wide", children=[
                html.Div("Match", className="fl"),
                dcc.Dropdown(id="pm-match", options=match_opts(lf), value=default_mid, clearable=False, className="dd"),
            ]),
            html.Div(className="fg", children=[
                html.Div("Team", className="fl"),
                dcc.Dropdown(id="pm-team", className="dd", placeholder="Both"),
            ]),
            html.Div(className="fg", children=[
                html.Div("Half", className="fl"),
                dcc.Dropdown(id="pm-half", options=[
                    {"label": "Full Match", "value": "all"}, {"label": "1st Half", "value": "1st"}, {"label": "2nd Half", "value": "2nd"},
                ], value="all", clearable=False, className="dd"),
            ]),
            html.Div(className="fg-wide", children=[
                html.Div("Layers", className="fl"),
                dcc.Checklist(id="pm-layers", options=[
                    {"label": " Touch Map", "value": "touch"}, {"label": " Pass Origins", "value": "passorg"},
                    {"label": " Receptions", "value": "recept"}, {"label": " Shot Zone Profile", "value": "shotzone"},
                    {"label": " Defensive", "value": "defheat"}, {"label": " Zone Occupancy", "value": "occupy"},
                    {"label": " Pass Network", "value": "net"}, {"label": " Shot Map (Events)", "value": "shotmap"},
                ], value=["touch"], inline=True, className="chk",
                   labelStyle={"display": "inline-block", "marginRight": "14px"}),
            ]),
            html.Div(className="fg", id="pm-minpass-wrap", children=[
                html.Div("Min Passes (Network)", className="fl"),
                dcc.Dropdown(id="pm-minpass", options=[
                    {"label": "1+", "value": 1}, {"label": "2+", "value": 2},
                    {"label": "3+", "value": 3}, {"label": "5+", "value": 5},
                    {"label": "8+", "value": 8}, {"label": "10+", "value": 10},
                ], value=2, clearable=False, className="dd"),
            ]),
        ]),
        html.Div(id="pm-content"),
    ])


@callback(Output("pm-team", "options"), Output("pm-team", "value"),
          Input("pm-match", "value"), Input("league-selector", "value"))
def pm_team_opts(mid, lf):
    if not mid:
        return [], None
    mdf = get_match_data(lf, mid)
    teams = mdf["team_name"].dropna().unique().tolist()
    opts = [{"label": short(t), "value": t} for t in teams]
    # Default to Lens if present
    dt = find_default_team(lf)
    val = dt if dt in teams else (teams[0] if teams else None)
    return opts, val


@callback(Output("pm-content", "children"),
          Input("pm-match", "value"), Input("pm-team", "value"),
          Input("pm-half", "value"), Input("pm-layers", "value"),
          Input("pm-minpass", "value"),
          Input("league-selector", "value"))
def update_maps(mid, team, half, layers, min_passes, lf):
    if not mid:
        return html.Div()

    mdf = get_match_data(lf, mid)
    mdf = filter_by_period(mdf, half)
    layers = layers or []
    min_passes = min_passes or 2
    cards = []

    if "touch" in layers:
        cards.append(html.Div(className="c6", children=[
            card(f"Touch Map — {short(team) if team else 'All'}", [dcc.Graph(figure=touch_heatmap(mdf, team), config={"displayModeBar": False})])]))
    if "passorg" in layers and team:
        cards.append(html.Div(className="c6", children=[
            card(f"Pass Origins — {short(team)}", [dcc.Graph(figure=pass_origin_heatmap(mdf, team), config={"displayModeBar": False})])]))
    if "recept" in layers and team:
        cards.append(html.Div(className="c6", children=[
            card(f"Reception Zones — {short(team)}", [dcc.Graph(figure=reception_heatmap(mdf, team), config={"displayModeBar": False})])]))
    if "shotzone" in layers:
        cards.append(html.Div(className="c6", children=[
            card(f"Shot Zone Profile — {short(team) if team else 'All'}", [dcc.Graph(figure=shot_heatmap(mdf, team), config={"displayModeBar": False})])]))
    if "defheat" in layers and team:
        cards.append(html.Div(className="c6", children=[
            card(f"Defensive Actions — {short(team)}", [dcc.Graph(figure=defensive_heatmap(mdf, team), config={"displayModeBar": False})])]))
    if "occupy" in layers and team:
        cards.append(html.Div(className="c6", children=[
            card(f"Zone Occupancy — {short(team)}", [dcc.Graph(figure=zone_occupancy_heatmap(mdf, team), config={"displayModeBar": False})])]))
    if "shotmap" in layers:
        cards.append(html.Div(className="c6", children=[
            card(f"Shot Map — {short(team) if team else 'All'}", [dcc.Graph(figure=shot_map(mdf, team), config={"displayModeBar": False})])]))
    if "net" in layers and team:
        cards.append(html.Div(className="c6", children=[
            card(f"Pass Network — {short(team)} (min {min_passes} passes)", [dcc.Graph(figure=pass_network(mdf, team, min_passes=min_passes), config={"displayModeBar": False})])]))

    if not cards:
        cards = [html.Div(className="c1", style={"textAlign": "center", "padding": "50px", "color": MUTED},
                          children=["Select map layers above"])]

    return html.Div(className="row", children=cards)


# ═══════════════════════════════════════════════════════════════════════════
#  TAB 7: SEASON TRENDS (comprehensive rewrite — 8 blocks)
# ═══════════════════════════════════════════════════════════════════════════
def page_trends(lf):
    dt = find_default_team(lf)
    return html.Div([
        html.Div(className="fbar", children=[
            html.Div(className="fg", children=[
                html.Div("Team", className="fl"),
                dcc.Dropdown(id="tr-team", options=team_opts(lf), value=dt, clearable=False, className="dd"),
            ]),
            html.Div(className="fg", children=[
                html.Div("Rolling Window", className="fl"),
                dcc.Dropdown(id="tr-window", options=[
                    {"label": "3-match", "value": 3}, {"label": "5-match", "value": 5},
                    {"label": "10-match", "value": 10},
                ], value=5, clearable=False, className="dd"),
            ]),
        ]),
        dcc.Loading(type="circle", color=GOLD, children=[
            html.Div(id="tr-content"),
        ]),
    ])


@callback(Output("tr-content", "children"),
          Input("tr-team", "value"), Input("tr-window", "value"), Input("league-selector", "value"))
def update_trends(team, window, lf):
    if not team:
        return html.Div()
    from components.trends_engine import build_trends_page
    return build_trends_page(lf, team, rolling_window=window or 5)


# ═══════════════════════════════════════════════════════════════════════════
#  TAB 8: MATCH REPORTS (Pre-Match & Post-Match)
# ═══════════════════════════════════════════════════════════════════════════
def page_reports(lf):
    dt = find_default_team(lf)
    teams = get_teams(lf)
    opp_default = [t for t in teams if t != dt]

    return html.Div([
        # Report type selector
        html.Div(className="fbar", children=[
            html.Div(className="fg", children=[
                html.Div("Report Type", className="fl"),
                dcc.Dropdown(id="rp-type", options=[
                    {"label": "📋 Pre-Match Report", "value": "pre"},
                    {"label": "📊 Post-Match Report", "value": "post"},
                ], value="pre", clearable=False, className="dd"),
            ]),
            html.Div(className="fg", children=[
                html.Div("Our Team", className="fl"),
                dcc.Dropdown(id="rp-our-team", options=team_opts(lf), value=dt, clearable=False, className="dd"),
            ]),
            # Pre-match: opponent selector / Post-match: match selector
            html.Div(className="fg", id="rp-opp-wrap", children=[
                html.Div("Opponent", className="fl"),
                dcc.Dropdown(id="rp-opponent", options=team_opts(lf),
                             value=opp_default[0] if opp_default else None, clearable=False, className="dd"),
            ]),
            html.Div(className="fg-wide", id="rp-match-wrap", children=[
                html.Div("Match", className="fl"),
                dcc.Dropdown(id="rp-match", options=match_opts(lf), className="dd"),
            ]),
            html.Div(className="fg", children=[
                html.Div("Sample Size", className="fl"),
                dcc.Dropdown(id="rp-sample", options=[
                    {"label": "Last 3", "value": 3}, {"label": "Last 5", "value": 5},
                    {"label": "Last 10", "value": 10}, {"label": "All", "value": 50},
                ], value=5, clearable=False, className="dd"),
            ]),
            html.Div(style={"display": "flex", "alignItems": "flex-end"}, children=[
                html.Button("Generate Report", id="rp-generate",
                    style={
                        "background": f"linear-gradient(135deg, {GOLD}, #B8960F)",
                        "color": "#000", "fontWeight": "700", "fontSize": "12px",
                        "padding": "10px 24px", "border": "none", "borderRadius": "8px",
                        "cursor": "pointer", "letterSpacing": "0.5px", "textTransform": "uppercase",
                        "fontFamily": "Inter, sans-serif",
                    }),
            ]),
        ]),
        # Loading indicator
        dcc.Loading(id="rp-loading", type="circle", color=GOLD, children=[
            html.Div(id="rp-content", style={"minHeight": "300px"}),
        ]),
    ])


@callback(
    Output("rp-opp-wrap", "style"),
    Output("rp-match-wrap", "style"),
    Input("rp-type", "value"),
)
def toggle_report_selectors(rtype):
    if rtype == "pre":
        return {"display": "block", "flex": "1", "minWidth": "150px"}, {"display": "none"}
    else:
        return {"display": "none"}, {"display": "block", "flex": "2", "minWidth": "250px"}


@callback(
    Output("rp-match", "options"),
    Output("rp-match", "value"),
    Input("rp-our-team", "value"),
    Input("league-selector", "value"),
)
def update_report_match_options(our_team, lf):
    if not our_team:
        return match_opts(lf), None
    ml = get_match_list(lf)
    tm = ml[(ml["home_team"] == our_team) | (ml["away_team"] == our_team)]
    tm = tm.sort_values("week", ascending=False)
    opts = []
    for _, r in tm.iterrows():
        label = f"W{r['week']}  {short(r['home_team'])} {r['home_goals']}-{r['away_goals']} {short(r['away_team'])}"
        opts.append({"label": label, "value": r["match_id"]})
    default = opts[0]["value"] if opts else None
    return opts, default


@callback(
    Output("rp-content", "children"),
    Input("rp-generate", "n_clicks"),
    State("rp-type", "value"),
    State("rp-our-team", "value"),
    State("rp-opponent", "value"),
    State("rp-match", "value"),
    State("rp-sample", "value"),
    State("league-selector", "value"),
    prevent_initial_call=True,
)
def generate_report(n_clicks, rtype, our_team, opponent, match_id, sample, lf):
    if not our_team:
        return html.Div("Select our team", style={"color": MUTED, "textAlign": "center", "padding": "60px"})

    try:
        if rtype == "pre":
            if not opponent:
                return html.Div("Select opponent team", style={"color": MUTED, "textAlign": "center", "padding": "60px"})
            if opponent == our_team:
                return html.Div("Select a different opponent", style={"color": MUTED, "textAlign": "center", "padding": "60px"})
            return build_pre_match_report(lf, our_team, opponent, last_n=sample or 5)
        else:
            if not match_id:
                return html.Div("Select a match", style={"color": MUTED, "textAlign": "center", "padding": "60px"})
            return build_post_match_report(lf, match_id, our_team)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"Report generation error: {e}\n{tb}")
        return html.Div(style={"textAlign": "center", "padding": "60px"}, children=[
            html.Div("⚠️ Report Generation Error", style={"color": ACCENT_RED, "fontWeight": "700", "fontSize": "16px", "marginBottom": "12px"}),
            html.Div(f"Could not generate the report for this match. This may happen when switching seasons or selecting a match from a different dataset.",
                     style={"color": MUTED, "fontSize": "13px", "maxWidth": "500px", "margin": "0 auto", "lineHeight": "1.6"}),
            html.Div(f"Error: {str(e)[:200]}", style={"color": "#5A6575", "fontSize": "11px", "marginTop": "12px", "fontFamily": "monospace"}),
        ])


# ═══════════════════════════════════════════════════════════════════════════
#  RUN
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n🚀 Dashboard running at http://127.0.0.1:8050\n")
    app.run(debug=True, host="0.0.0.0", port=8050)
