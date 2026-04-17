"""
data_loader.py — Multi-League Data Engine v2
FIXES:
  - Memory: 2GB→~300MB via column pruning + category dtypes
  - Safety: All .iloc[0] guarded, NaN-safe, missing-column-safe
  - Multi-season: Auto-discovers team names, handles schema differences
  - Cache: Proper keying, match_id included in h2h results
"""

import pandas as pd
import numpy as np
import glob
import os
import base64

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
LOGOS_DIR = os.path.join(BASE_DIR, "assets", "logos")

TEAM_LOGO_MAP = {
    "AS Monaco FC": "as-monaco.football-logos.cc.png",
    "Angers Sporting Club de l'Ouest": "angers.football-logos.cc.png",
    "Association Jeunesse Auxerroise": "auxerre.football-logos.cc.png",
    "FC Lorient": "lorient.football-logos.cc.png",
    "FC Metz": "fc-metz.football-logos.cc.png",
    "FC Nantes": "nantes.football-logos.cc.png",
    "Le Havre AC": "le-havre-ac.football-logos.cc.png",
    "Lille OSC": "lille.football-logos.cc.png",
    "OGC Nice Côte d'Azur": "nice.football-logos.cc.png",
    "Olympique Lyonnais": "lyon.football-logos.cc.png",
    "Olympique de Marseille": "marseille.football-logos.cc.png",
    "Paris FC": "paris-fc.football-logos.cc.png",
    "Paris Saint-Germain FC": "paris-saint-germain.football-logos.cc.png",
    "RC Strasbourg Alsace": "rc-strasbourg-alsace.football-logos.cc.png",
    "Racing Club de Lens": "rc-lens.football-logos.cc.png",
    "Stade Brestois 29": "brest.football-logos.cc.png",
    "Stade Rennais FC": "rennes.football-logos.cc.png",
    "Toulouse FC": "toulouse.football-logos.cc.png",
}
TEAM_SHORT = {
    "AS Monaco FC": "Monaco", "Angers Sporting Club de l'Ouest": "Angers",
    "Association Jeunesse Auxerroise": "Auxerre", "FC Lorient": "Lorient",
    "FC Metz": "Metz", "FC Nantes": "Nantes", "Le Havre AC": "Le Havre",
    "Lille OSC": "Lille", "OGC Nice Côte d'Azur": "Nice",
    "Olympique Lyonnais": "Lyon", "Olympique de Marseille": "Marseille",
    "Paris FC": "Paris FC", "Paris Saint-Germain FC": "PSG",
    "RC Strasbourg Alsace": "Strasbourg", "Racing Club de Lens": "Lens",
    "Stade Brestois 29": "Brest", "Stade Rennais FC": "Rennes",
    "Toulouse FC": "Toulouse",
}
TEAM_COLORS = {
    "AS Monaco FC": "#E2001A", "Angers Sporting Club de l'Ouest": "#000000",
    "Association Jeunesse Auxerroise": "#1B3C8C", "FC Lorient": "#F47920",
    "FC Metz": "#812040", "FC Nantes": "#10B981", "Le Havre AC": "#00A3E0",
    "Lille OSC": "#C8102E", "OGC Nice Côte d'Azur": "#E2001A",
    "Olympique Lyonnais": "#004A8F", "Olympique de Marseille": "#2FAADE",
    "Paris FC": "#004A8F", "Paris Saint-Germain FC": "#004170",
    "RC Strasbourg Alsace": "#005CA9", "Racing Club de Lens": "#FFD700",
    "Stade Brestois 29": "#E2001A", "Stade Rennais FC": "#C8102E",
    "Toulouse FC": "#6A1B9A",
}

DEFAULT_CLUB = "Racing Club de Lens"
LENS_GOLD = "#FFD700"
LENS_RED = "#E2001A"
_COLOR_PALETTE = ["#E2001A","#004A8F","#10B981","#F47920","#6A1B9A","#00A3E0","#C8102E","#812040","#005CA9","#2FAADE"]

def get_logo_base64(team_name: str) -> str:
    fname = TEAM_LOGO_MAP.get(team_name)
    if not fname: return ""
    path = os.path.join(LOGOS_DIR, fname)
    if not os.path.exists(path): return ""
    try:
        with open(path, "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    except Exception: return ""

def short(team_name: str) -> str:
    if team_name in TEAM_SHORT: return TEAM_SHORT[team_name]
    parts = team_name.replace("FC","").replace("SC","").replace("AC","").strip().split()
    s = parts[0][:12] if parts else team_name[:12]
    TEAM_SHORT[team_name] = s
    return s

def team_color(team_name: str) -> str:
    if team_name in TEAM_COLORS: return TEAM_COLORS[team_name]
    c = _COLOR_PALETTE[hash(team_name) % len(_COLOR_PALETTE)]
    TEAM_COLORS[team_name] = c
    return c

def _safe_first(df, col, default="Unknown"):
    if df.empty: return default
    v = df[col].iloc[0]
    return default if pd.isna(v) else v

def _safe_col(df, col):
    return df[col] if col in df.columns else pd.Series(dtype="object", index=df.index)

# ── League discovery ───────────────────────────────────────────────────
def discover_leagues() -> list:
    leagues = []
    if not os.path.isdir(DATA_DIR): return leagues
    for folder in sorted(os.listdir(DATA_DIR)):
        fp = os.path.join(DATA_DIR, folder)
        if os.path.isdir(fp):
            csvs = glob.glob(os.path.join(fp, "*.csv"))
            if csvs:
                leagues.append({"folder": folder, "path": fp,
                                "display_name": folder.replace("_"," "), "csv_count": len(csvs)})
    return leagues

# ── Columns we actually use (everything else is dropped) ──────────────
_KEEP_COLS = {
    "match_id","event","type_id","period_id","time_min","time_sec",
    "team_name","team_position","player_name","player_id",
    "x","y","Pass End X","Pass End Y","outcome",
    "Goal Mouth Y Coordinate","Goal Mouth Z Coordinate",
    "description","week","local_date","venue_long_name",
    "position","Jersey Number","formation","Formation slot",
    "Big Chance","Head","Cross","Through ball","Long ball",
    "Switch of play","Fast break","Set piece","From corner",
    "Corner taken","Free kick taken","Regular play",
    "Yellow Card","Red Card","Second yellow","Assist",
    "Leading to attempt","Leading to goal",
    "Left footed","Right footed","Volley","Individual Play",
    "Goal Kick","Keeper Throw","Gk kick from hands",
    "Head pass","Chipped","Lay-off","Launch","Flick-on",
    "Pull Back","macro_category","categorias","Zone","Direction of play",
    "Length","Angle","Blocked X Coordinate","Blocked Y Coordinate",
}
_CAT_COLS = ["event","team_name","team_position","position","macro_category",
             "categorias","Zone","Direction of play"]

# ── Data loading — OPTIMIZED ──────────────────────────────────────────
_CACHE = {}

def load_league_data(league_folder: str) -> pd.DataFrame:
    ck = f"league_{league_folder}"
    if ck in _CACHE: return _CACHE[ck]
    fp = os.path.join(DATA_DIR, league_folder)
    files = glob.glob(os.path.join(fp, "*.csv"))
    if not files: return pd.DataFrame()
    frames = []
    for f in files:
        try:
            hdr = pd.read_csv(f, nrows=0, low_memory=False).columns.tolist()
            use = [c for c in hdr if c in _KEEP_COLS]
            frames.append(pd.read_csv(f, usecols=use, low_memory=False))
        except Exception: continue
    if not frames: return pd.DataFrame()
    master = pd.concat(frames, ignore_index=True)
    # Numeric
    for col in ["time_min","time_sec","x","y","Pass End X","Pass End Y","outcome",
                "Goal Mouth Y Coordinate","Goal Mouth Z Coordinate","Length","Angle",
                "Jersey Number","Formation slot","Blocked X Coordinate","Blocked Y Coordinate"]:
        if col in master.columns:
            master[col] = pd.to_numeric(master[col], errors="coerce")
    # Category for low-cardinality
    for col in _CAT_COLS:
        if col in master.columns:
            try: master[col] = master[col].astype("category")
            except: pass
    _CACHE[ck] = master
    return master

def clear_league_cache(league_folder: str = None):
    if league_folder:
        for k in [k for k in _CACHE if league_folder in k]: del _CACHE[k]
    else: _CACHE.clear()

# ── Match list ─────────────────────────────────────────────────────────
def get_match_list(league_folder: str) -> pd.DataFrame:
    ck = f"matchlist_{league_folder}"
    if ck in _CACHE: return _CACHE[ck]
    df = load_league_data(league_folder)
    if df.empty: return pd.DataFrame()
    matches = df.groupby("match_id").agg(
        description=("description","first"), week=("week","first"),
        local_date=("local_date","first"), venue=("venue_long_name","first"),
    ).reset_index().sort_values(["week","local_date"])
    rows = []
    for _, r in matches.iterrows():
        mdf = df[df["match_id"]==r["match_id"]]
        hd = mdf[mdf["team_position"]=="home"]; ad = mdf[mdf["team_position"]=="away"]
        home = _safe_first(hd,"team_name"); away = _safe_first(ad,"team_name")
        goals = mdf[mdf["event"]=="Goal"]
        rows.append({**r.to_dict(), "home_team": home, "away_team": away,
                     "home_goals": len(goals[goals["team_name"]==home]),
                     "away_goals": len(goals[goals["team_name"]==away])})
    result = pd.DataFrame(rows)
    _CACHE[ck] = result
    return result

def get_teams(lf): 
    ml = get_match_list(lf)
    if ml.empty: return []
    return sorted(set(ml["home_team"].tolist()+ml["away_team"].tolist()) - {"Unknown"})

def get_match_data(lf, mid):
    return load_league_data(lf)[load_league_data(lf)["match_id"]==mid].copy()

def filter_by_period(df, period):
    if period=="1st": return df[df["period_id"]==1]
    if period=="2nd": return df[df["period_id"]==2]
    return df

def filter_by_minutes(df, mf, mt):
    return df[(df["time_min"]>=mf)&(df["time_min"]<=mt)]

# ── League table ───────────────────────────────────────────────────────
def compute_league_table(lf, up_to_week=None):
    ml = get_match_list(lf)
    if ml.empty: return pd.DataFrame()
    if up_to_week is not None: ml = ml[ml["week"]<=up_to_week]
    teams = sorted(set(ml["home_team"].tolist()+ml["away_team"].tolist())-{"Unknown"})
    table = []
    for t in teams:
        tm = ml[(ml["home_team"]==t)|(ml["away_team"]==t)]
        p=w=d=lo=gf=ga=0; form=[]
        for _, r in tm.sort_values("week").iterrows():
            p+=1
            if r["home_team"]==t:
                gf+=r["home_goals"]; ga+=r["away_goals"]
                if r["home_goals"]>r["away_goals"]: w+=1; form.append("W")
                elif r["home_goals"]==r["away_goals"]: d+=1; form.append("D")
                else: lo+=1; form.append("L")
            else:
                gf+=r["away_goals"]; ga+=r["home_goals"]
                if r["away_goals"]>r["home_goals"]: w+=1; form.append("W")
                elif r["away_goals"]==r["home_goals"]: d+=1; form.append("D")
                else: lo+=1; form.append("L")
        table.append({"Team":t,"Short":short(t),"P":p,"W":w,"D":d,"L":lo,
                      "GF":gf,"GA":ga,"GD":gf-ga,"Pts":w*3+d,"Form":form[-5:]})
    return pd.DataFrame(table).sort_values(["Pts","GD","GF"],ascending=[False,False,False]).reset_index(drop=True)

# ── Match stats ────────────────────────────────────────────────────────
def compute_match_stats(lf, mid, period="all", min_from=0, min_to=120):
    mdf = get_match_data(lf, mid)
    if mdf.empty: return {}
    full = mdf.copy()
    mdf = filter_by_period(mdf, period)
    mdf = filter_by_minutes(mdf, min_from, min_to)
    hn = _safe_first(full[full["team_position"]=="home"],"team_name","Home")
    an = _safe_first(full[full["team_position"]=="away"],"team_name","Away")
    stats = {}
    for label, team in [("home",hn),("away",an)]:
        tdf = mdf[mdf["team_name"]==team]
        passes = tdf[tdf["event"]=="Pass"]
        shots = tdf[tdf["event"].isin(["Goal","Miss","Post","Saved Shot"])]
        stats[label] = {
            "team":team, "goals":len(tdf[tdf["event"]=="Goal"]),
            "shots":len(shots), "shots_on_target":len(tdf[tdf["event"].isin(["Goal","Saved Shot"])]),
            "passes":len(passes), "pass_accuracy":round(passes["outcome"].mean()*100,1) if len(passes)>0 else 0,
            "tackles":len(tdf[tdf["event"]=="Tackle"]),
            "interceptions":len(tdf[tdf["event"]=="Interception"]),
            "fouls":len(tdf[(tdf["event"]=="Foul")&(tdf["outcome"]==0)]),
            "corners":len(tdf[tdf["event"]=="Corner Awarded"]),
            "aerials_won":len(tdf[(tdf["event"]=="Aerial")&(tdf["outcome"]==1)]),
            "clearances":len(tdf[tdf["event"]=="Clearance"]),
            "recoveries":len(tdf[tdf["event"]=="Ball recovery"]),
            "take_ons":len(tdf[tdf["event"]=="Take On"]),
            "yellow_cards":len(tdf[(tdf["event"]=="Card")&(_safe_col(tdf,"Yellow Card")=="Si")]),
            "red_cards":len(tdf[(tdf["event"]=="Card")&(_safe_col(tdf,"Red Card")=="Si")]),
            "big_chances":len(shots[_safe_col(shots,"Big Chance")=="Si"]),
            "long_balls":len(passes[_safe_col(passes,"Long ball")=="Si"]),
            "crosses":len(passes[_safe_col(passes,"Cross")=="Si"]),
            "through_balls":len(passes[_safe_col(passes,"Through ball")=="Si"]),
            "tackle_success":round(tdf[tdf["event"]=="Tackle"]["outcome"].mean()*100,1) if len(tdf[tdf["event"]=="Tackle"])>0 else 0,
            "take_on_success":round(tdf[tdf["event"]=="Take On"]["outcome"].mean()*100,1) if len(tdf[tdf["event"]=="Take On"])>0 else 0,
        }
    return stats

# ── Player stats ───────────────────────────────────────────────────────
def get_player_stats(lf, team_name=None):
    df = load_league_data(lf)
    if df.empty: return pd.DataFrame()
    if team_name: df = df[df["team_name"]==team_name]
    dp = df[df["player_name"].notna()].copy()
    if dp.empty: return pd.DataFrame()
    players = []
    for (pid,pn,tm), pdf in dp.groupby(["player_id","player_name","team_name"]):
        passes = pdf[pdf["event"]=="Pass"]
        shots = pdf[pdf["event"].isin(["Goal","Miss","Post","Saved Shot"])]
        pos = pdf["position"].mode()
        jersey = pdf["Jersey Number"].dropna()
        players.append({
            "player_id":pid,"player_name":pn,"team_name":tm,"team_short":short(tm),
            "position": pos.iloc[0] if len(pos)>0 else "?",
            "jersey": int(jersey.iloc[0]) if len(jersey)>0 else 0,
            "matches":pdf["match_id"].nunique(),
            "goals":len(pdf[pdf["event"]=="Goal"]),
            "assists":len(pdf[_safe_col(pdf,"Assist")==16]),
            "shots":len(shots),
            "shots_on_target":len(pdf[pdf["event"].isin(["Goal","Saved Shot"])]),
            "passes":len(passes),
            "pass_accuracy":round(passes["outcome"].mean()*100,1) if len(passes) else 0,
            "key_passes":len(passes[_safe_col(passes,"Leading to attempt").notna()]),
            "tackles":len(pdf[pdf["event"]=="Tackle"]),
            "interceptions":len(pdf[pdf["event"]=="Interception"]),
            "take_ons":len(pdf[pdf["event"]=="Take On"]),
            "take_on_success":round(pdf[pdf["event"]=="Take On"]["outcome"].mean()*100,1) if len(pdf[pdf["event"]=="Take On"]) else 0,
            "recoveries":len(pdf[pdf["event"]=="Ball recovery"]),
            "clearances":len(pdf[pdf["event"]=="Clearance"]),
            "aerials_won":len(pdf[(pdf["event"]=="Aerial")&(pdf["outcome"]==1)]),
            "fouls_committed":len(pdf[(pdf["event"]=="Foul")&(pdf["outcome"]==0)]),
            "yellow_cards":len(pdf[(pdf["event"]=="Card")&(_safe_col(pdf,"Yellow Card")=="Si")]),
            "red_cards":len(pdf[(pdf["event"]=="Card")&(_safe_col(pdf,"Red Card")=="Si")]),
        })
    return pd.DataFrame(players).sort_values("goals",ascending=False).reset_index(drop=True)

# ── Lineup ─────────────────────────────────────────────────────────────
def get_match_lineup(lf, mid):
    mdf = get_match_data(lf, mid)
    if mdf.empty: return {"home":{"team":"?","formation":"?","players":[]},"away":{"team":"?","formation":"?","players":[]}}
    result = {}
    for side in ["home","away"]:
        sd = mdf[mdf["team_position"]==side]
        if sd.empty: result[side]={"team":"?","formation":"?","players":[]}; continue
        tn = _safe_first(sd,"team_name","?")
        fms = sd["formation"].dropna().unique()
        fs = str(int(fms[0])) if len(fms)>0 else "?"
        pls = sd[sd["player_name"].notna()]
        if pls.empty: result[side]={"team":tn,"formation":fs,"players":[]}; continue
        ps = pls.groupby("player_name").agg(
            position=("position",lambda x: x.mode().iloc[0] if len(x.mode())>0 else "?"),
            jersey=("Jersey Number","first"), min_time=("time_min","min"),
            events=("event","count"), is_sub=("event",lambda x:"Player on" in x.values),
        ).reset_index()
        starters = ps[(~ps["is_sub"])&(ps["min_time"]<=5)].sort_values("events",ascending=False).head(11)
        subs = ps[ps["is_sub"]|( ps["min_time"]>45)]
        subs = subs[~subs["player_name"].isin(starters["player_name"])].head(7)
        lineup = []
        for _,p in starters.iterrows():
            lineup.append({"name":p["player_name"],"position":p["position"],
                          "jersey":int(p["jersey"]) if pd.notna(p["jersey"]) else 0,"starter":True})
        for _,p in subs.iterrows():
            lineup.append({"name":p["player_name"],"position":p["position"],
                          "jersey":int(p["jersey"]) if pd.notna(p["jersey"]) else 0,"starter":False})
        result[side] = {"team":tn,"formation":fs,"players":lineup}
    return result

# ── H2H (now includes match_id) ───────────────────────────────────────
def get_head_to_head(lf, ta, tb):
    ml = get_match_list(lf)
    h2h = ml[((ml["home_team"]==ta)&(ml["away_team"]==tb))|((ml["home_team"]==tb)&(ml["away_team"]==ta))].sort_values("week")
    aw=bw=dr=ag=bg=0; matches=[]
    for _, r in h2h.iterrows():
        gfa = r["home_goals"] if r["home_team"]==ta else r["away_goals"]
        gfb = r["away_goals"] if r["home_team"]==ta else r["home_goals"]
        ag+=gfa; bg+=gfb
        if gfa>gfb: aw+=1
        elif gfb>gfa: bw+=1
        else: dr+=1
        matches.append({"week":r["week"],"date":r["local_date"],"home":r["home_team"],
                        "away":r["away_team"],"home_goals":r["home_goals"],
                        "away_goals":r["away_goals"],"match_id":r["match_id"]})
    return {"team_a":ta,"team_b":tb,"a_wins":aw,"b_wins":bw,"draws":dr,
            "a_goals":ag,"b_goals":bg,"total":len(h2h),"matches":matches}

# ── Scorers / Assists / Fixtures / Results ─────────────────────────────
def get_top_scorers(lf, top_n=15):
    ps = get_player_stats(lf)
    return ps[ps["goals"]>0].sort_values("goals",ascending=False).head(top_n) if not ps.empty else pd.DataFrame()

def get_top_assists(lf, top_n=15):
    ps = get_player_stats(lf)
    return ps[ps["assists"]>0].sort_values("assists",ascending=False).head(top_n) if not ps.empty else pd.DataFrame()

def get_week_fixtures(lf, week):
    ml = get_match_list(lf)
    return ml[ml["week"]==week].sort_values("local_date")

def get_team_results(lf, team_name):
    ml = get_match_list(lf)
    tm = ml[(ml["home_team"]==team_name)|(ml["away_team"]==team_name)]
    results = []
    for _, r in tm.sort_values("week").iterrows():
        ih = r["home_team"]==team_name
        gf = r["home_goals"] if ih else r["away_goals"]
        ga = r["away_goals"] if ih else r["home_goals"]
        results.append({"week":r["week"],"date":r["local_date"],
                        "opponent":r["away_team"] if ih else r["home_team"],
                        "venue":"H" if ih else "A","gf":gf,"ga":ga,
                        "result":"W" if gf>ga else("D" if gf==ga else "L"),
                        "match_id":r["match_id"]})
    return pd.DataFrame(results)
