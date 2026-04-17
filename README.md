# ⚽ Football Analytics Pro

> Multi-league, coach-friendly match intelligence dashboard  
> Default club: **RC Lens** (Sang et Or)  
> Stack: **Dash 2.x + Plotly + Flask**

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python app.py
# → http://127.0.0.1:8050
```

---

## 📁 Multi-League Data Structure

The app **auto-discovers** league-season folders inside `data/`:

```
data/
├── France_League_1_25-26/      ← Currently loaded
│   ├── 1_Monaco_PSG_xxx.csv
│   ├── 1_Lens_Lille_xxx.csv
│   └── ...
├── Spain_La_Liga_24-25/        ← Add future leagues here
│   └── *.csv
├── England_Premier_League_25-26/
│   └── *.csv
└── Turkey_Super_Lig_25-26/
    └── *.csv
```

Each CSV should follow the standard Opta/eventing data format (250 columns).  
The league selector in the header switches between available datasets.

---

## 🎨 Design

- **Dark elite theme** with RC Lens gold (#FFD700) accents
- Lens logo in header, Lens as default club in all views
- Professional enough for any club — just change the default in `data_loader.py`
- Orbitron display font for scores, Inter for body text
- Animated cards, gold glow hover effects, responsive grid

---

## 📊 Dashboard Tabs (7)

### 1. Overview (Club Home)
- **Club header** with logo, rank, points, record
- **KPI cards** — points, wins, goals for, goal difference
- **Recent results** table with W/D/L badges
- **Points progression** line chart
- **League table** (full, with form dots)
- **Last matchweek results** + **Next matchweek fixtures**

### 2. Match Center
- **Filters:** Week, match, half (1st/2nd), minute range slider
- **Score banner** with logos
- **Match timeline** — goals, cards, substitutions
- **Mirrored stats bars** (14 metrics)
- **Possession zones** — defensive/mid/attacking thirds
- **Shot map** on half-pitch
- **xG shot quality** scatter timeline
- **Lineups & Formation** display

### 3. Standings
- Full **league table** with rank badges, form dots
- Filter by matchweek (progressive table)
- **Top 10 scorers** & **top 10 assists**

### 4. Head-to-Head
- Select any two teams
- **H2H record** — wins, draws, goals
- **Match history** table
- **Radar comparison** (normalised, 10 metrics)
- **Form charts** side by side

### 5. Player Hub
- Filter by team, position
- **Player profile card** with 6 KPIs
- **Player radar chart**
- **Player comparison radar** (overlay 2 players)
- **Player action heatmap** (KDE density on pitch)
- **Sortable statistics table** (top 50)

### 6. Pitch Maps
- **5 toggleable layers:** Heatmap, Passes, Shots, Defensive, Pass Network
- Filter by match, team, half
- All overlaid on high-fidelity Plotly pitch
- Interactive hover with player names and minutes

### 7. Season Trends
- **Multi-team points race**
- **Goals per matchweek** (grouped bars)
- **Home vs Away wins** for all teams
- **Discipline chart** — yellow/red cards stacked

---

## 🔧 Configuration

### Change Default Club
In `data_loader.py`:
```python
DEFAULT_CLUB = "Racing Club de Lens"  # Change to any team
```

### Add Team Logos
Place `128x128` PNG files in `assets/logos/` and update `TEAM_LOGO_MAP` in `data_loader.py`.

### Add New Leagues
1. Create folder: `data/Your_League_Season/`
2. Drop CSV files inside
3. Restart the app — it auto-discovers

---

## 📈 Data Coverage (Current)

| Metric | Value |
|--------|-------|
| Events | 310,226 |
| Matches | 180 |
| Matchweeks | 1–20 |
| Teams | 18 |
| Players | 508 |
| Event types | 40 |
| Columns per event | 250 |

---

## Project Structure

```
football-analytics-pro/
├── app.py                  # Main Dash app (7 tabs, all callbacks)
├── data_loader.py          # Multi-league data engine
├── requirements.txt
├── README.md
├── components/
│   ├── pitch.py            # Plotly pitch drawing
│   └── charts.py           # 15+ chart builders
├── assets/
│   ├── style.css           # Professional dark theme
│   └── logos/              # Team logos (128×128)
└── data/
    └── France_League_1_25-26/
        └── *.csv (180 files)
```
