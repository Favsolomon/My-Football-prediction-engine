
# src/data_service.py
import pandas as pd
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from cachetools.func import ttl_cache
import concurrent.futures
from datetime import datetime, timedelta
from .config import ODDS_API_KEY, LEAGUES_UNDERSTAT, LEAGUES_ODDS_API

# Shared session for connection pooling
_HTTP_SESSION = requests.Session()
_HTTP_SESSION.mount("https://", HTTPAdapter(pool_connections=32, pool_maxsize=32))
_MATCH_COLS = ['Home', 'Away', 'xG', 'xG.1', 'Score', 'DateTime']

# FixtureDownload JSON feed slugs (1 single HTTP request per full season!)
FIXTUREDOWNLOAD_SLUGS = {
    "UCL":        "champions-league",
    "EPL":        "epl",
    "La_Liga":    "la-liga",
    "Serie_A":    "serie-a",
    "Bundesliga": "bundesliga",
    "Ligue_1":    "ligue-1",
}

THESPORTSDB_API_KEY = "123"
RFPL_LEAGUE_ID = "4355"

class DataService:

    @staticmethod
    def _parse_fixturedownload_events(events):
        """Parses FixtureDownload JSON feed items into standard DataFrame + sorted team list."""
        processed_data = []
        teams = set()

        for e in events:
            try:
                home_raw = e.get('HomeTeam')
                away_raw = e.get('AwayTeam')
                date_utc = e.get('DateUtc')
                if not home_raw or not away_raw or not date_utc:
                    continue

                home_team = DataService.normalize_team_name(home_raw)
                away_team = DataService.normalize_team_name(away_raw)
                teams.add(home_team)
                teams.add(away_team)

                # "2026-12-19 12:30:00Z" -> "2026-12-19 12:30"
                date_iso = date_utc.replace('T', ' ').replace('Z', '')[:16]
                h_score = e.get('HomeTeamScore')
                a_score = e.get('AwayTeamScore')

                if h_score is not None and a_score is not None:
                    row = {
                        'Home': home_team, 'Away': away_team,
                        'xG': float(h_score), 'xG.1': float(a_score),
                        'Score': f"{int(h_score)}-{int(a_score)}",
                        'DateTime': date_iso
                    }
                else:
                    row = {
                        'Home': home_team, 'Away': away_team,
                        'xG': np.nan, 'xG.1': np.nan,
                        'Score': None, 'DateTime': date_iso
                    }
                processed_data.append(row)
            except Exception as row_err:
                print(f"[DataService] Skipping malformed event: {row_err}")
                continue

        if not processed_data:
            return pd.DataFrame(columns=_MATCH_COLS), []

        df = pd.DataFrame(processed_data)
        df['xG']   = pd.to_numeric(df['xG'],   errors='coerce')
        df['xG.1'] = pd.to_numeric(df['xG.1'], errors='coerce')
        df = df.sort_values('DateTime').reset_index(drop=True)
        return df, sorted(list(teams))

    @staticmethod
    def _fetch_thesportsdb_rfpl(season="2026"):
        """Fetches Russian Premier League matches from TheSportsDB free API."""
        season_str = f"{int(season)}-{int(season) + 1}"
        urls = [
            f"https://www.thesportsdb.com/api/v1/json/{THESPORTSDB_API_KEY}/eventsseason.php?id={RFPL_LEAGUE_ID}&s={season_str}",
            f"https://www.thesportsdb.com/api/v1/json/{THESPORTSDB_API_KEY}/eventsnextleague.php?id={RFPL_LEAGUE_ID}",
            f"https://www.thesportsdb.com/api/v1/json/{THESPORTSDB_API_KEY}/eventspastleague.php?id={RFPL_LEAGUE_ID}",
        ]
        seen_ids = set()
        processed_data = []
        teams = set()

        for url in urls:
            try:
                r = _HTTP_SESSION.get(url, timeout=8)
                if r.status_code != 200:
                    continue
                for e in (r.json().get('events') or []):
                    eid = e.get('idEvent')
                    if eid in seen_ids:
                        continue
                    seen_ids.add(eid)

                    home_raw = e.get('strHomeTeam')
                    away_raw = e.get('strAwayTeam')
                    date_ev = e.get('dateEvent')
                    time_ev = (e.get('strTime') or '00:00:00')[:5]
                    if not home_raw or not away_raw or not date_ev:
                        continue

                    home_team = DataService.normalize_team_name(home_raw)
                    away_team = DataService.normalize_team_name(away_raw)
                    teams.add(home_team)
                    teams.add(away_team)
                    date_iso = f"{date_ev} {time_ev}"

                    h_score = e.get('intHomeScore')
                    a_score = e.get('intAwayScore')
                    if h_score is not None and a_score is not None and str(h_score) != '' and str(a_score) != '':
                        row = {
                            'Home': home_team, 'Away': away_team,
                            'xG': float(h_score), 'xG.1': float(a_score),
                            'Score': f"{int(float(h_score))}-{int(float(a_score))}",
                            'DateTime': date_iso
                        }
                    else:
                        row = {
                            'Home': home_team, 'Away': away_team,
                            'xG': np.nan, 'xG.1': np.nan,
                            'Score': None, 'DateTime': date_iso
                        }
                    processed_data.append(row)
            except Exception:
                continue

        if not processed_data:
            return pd.DataFrame(columns=_MATCH_COLS), []

        df = pd.DataFrame(processed_data)
        df['xG']   = pd.to_numeric(df['xG'],   errors='coerce')
        df['xG.1'] = pd.to_numeric(df['xG.1'], errors='coerce')
        df = df.sort_values('DateTime').reset_index(drop=True)
        return df, sorted(list(teams))

    @staticmethod
    @ttl_cache(ttl=1800)
    def fetch_league_data(league_code, season="2026", past_days=120, future_days=30):
        """Fetches full-season league data in a single HTTP request from FixtureDownload (or TheSportsDB for RFPL).
        Goals scored are used as a proxy for xG (same column names, compatible with engine)."""
        if league_code == "RFPL":
            return DataService._fetch_thesportsdb_rfpl(season)

        slug = FIXTUREDOWNLOAD_SLUGS.get(league_code)
        if not slug:
            print(f"[DataService] No feed slug for league_code='{league_code}'")
            return pd.DataFrame(columns=_MATCH_COLS), []

        url = f"https://fixturedownload.com/feed/json/{slug}-{season}"
        try:
            r = _HTTP_SESSION.get(url, timeout=10)
            if r.status_code == 200:
                df, teams = DataService._parse_fixturedownload_events(r.json())
                if df.empty:
                    print(f"[DataService] WARNING: No events found for {league_code} ({season})")
                return df, teams
            print(f"[DataService] Feed HTTP {r.status_code} for {url}")
        except Exception as e:
            print(f"[DataService] Feed error for {league_code}: {e}")

        return pd.DataFrame(columns=_MATCH_COLS), []

    @staticmethod
    def normalize_team_name(name):
        """Maps diverse API names to consistent internal standards."""
        mapping = {
            # English
            "Man City": "Manchester City", "Man Utd": "Manchester United",
            "Man United": "Manchester United",
            "Wolves": "Wolverhampton Wanderers",
            "Brighton & Hove Albion": "Brighton",
            "Brighton and Hove Albion": "Brighton",
            "Newcastle United": "Newcastle United", "Newcastle": "Newcastle United",
            "West Ham United": "West Ham", "West Ham": "West Ham",
            "Leicester City": "Leicester", "Leicester": "Leicester",
            "Aston Villa": "Aston Villa", "Villa": "Aston Villa",
            "Nottingham Forest": "Nottingham Forest", "Forest": "Nottingham Forest",
            "Nott'm Forest": "Nottingham Forest",
            "Tottenham Hotspur": "Tottenham", "Tottenham": "Tottenham", "Spurs": "Tottenham",
            "Coventry City": "Coventry",
            "Bournemouth": "AFC Bournemouth",
            "Leeds": "Leeds United",
            "Hull": "Hull City",
            "Ipswich": "Ipswich Town",
            # Spanish
            "Atletico Madrid": "Atletico Madrid", "Atleti": "Atletico Madrid",
            "Real Madrid": "Real Madrid",
            # German
            "Bayern Munich": "Bayern Munich", "Bayern": "Bayern Munich",
            "Bayern München": "Bayern Munich",
            "Borussia Dortmund": "Borussia Dortmund", "Dortmund": "Borussia Dortmund",
            "Bayer Leverkusen": "Bayer Leverkusen", "Bayer": "Bayer Leverkusen",
            # Italian
            "AC Milan": "Milan", "Inter Milan": "Inter", "Inter": "Inter",
            # French
            "Paris Saint-Germain": "Paris Saint Germain",
            "Paris SG": "Paris Saint Germain",
            "PSG": "Paris Saint Germain",
            "Lille": "Lille", "Monaco": "Monaco",
            # Russian
            "Zenit St. Petersburg": "Zenit St. Petersburg",
            "St Petersburg": "Zenit St. Petersburg",
            "Krasnodar": "Krasnodar", "CSKA Moscow": "CSKA Moscow", "CSKA": "CSKA Moscow",
        }
        return mapping.get(name, name)

    @staticmethod
    @ttl_cache(ttl=1800)
    def fetch_free_ucl_fixtures(season="2026"):
        """Fetches upcoming UCL fixtures in a single request from FixtureDownload."""
        df, _ = DataService.fetch_league_data("UCL", season)
        if not df.empty:
            now_str = datetime.utcnow().strftime('%Y-%m-%d %H:%M')
            upcoming = df[df['xG'].isna() & (df['DateTime'] >= now_str)].drop_duplicates(subset=['Home', 'Away']).copy()
            if not upcoming.empty:
                return upcoming, "OK"
        return pd.DataFrame(columns=_MATCH_COLS), "NO_UPCOMING_MATCHES"

    @staticmethod
    @ttl_cache(ttl=86400)
    def fetch_team_logo(team_name):
        """Fetches team badge URL from TheSportsDB with strict timeout."""
        try:
            search_name = team_name.replace(" ", "%20")
            url = f"https://www.thesportsdb.com/api/v1/json/{THESPORTSDB_API_KEY}/searchteams.php?t={search_name}"
            r = _HTTP_SESSION.get(url, timeout=1.5)
            data = r.json()
            if data and data.get('teams'):
                return data['teams'][0]['strBadge']
        except Exception:
            pass
        return None

    @staticmethod
    @ttl_cache(ttl=900)
    def fetch_odds_batch(api_key, sport_key):
        """Fetch ALL odds for a league at once to minimise API calls and latency."""
        if not api_key or not sport_key:
            return {}

        url = (
            f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
            f"?regions=eu&markets=h2h,totals&apiKey={api_key}"
        )
        try:
            r = requests.get(url, timeout=5)
            if r.status_code != 200:
                print(f"[DataService] Odds API Error {r.status_code}: {r.text}")
                return {}

            odds_map = {}
            for match in r.json():
                h = DataService.normalize_team_name(match['home_team'])
                a = DataService.normalize_team_name(match['away_team'])

                best_h = best_d = best_a = best_o25 = best_o15 = 0

                for bookmaker in match['bookmakers']:
                    for market in bookmaker['markets']:
                        if market['key'] == 'h2h':
                            for outcome in market['outcomes']:
                                if outcome['name'] == match['home_team']:
                                    best_h = max(best_h, outcome['price'])
                                elif outcome['name'] == match['away_team']:
                                    best_a = max(best_a, outcome['price'])
                                elif outcome['name'] == 'Draw':
                                    best_d = max(best_d, outcome['price'])
                        elif market['key'] == 'totals':
                            for outcome in market['outcomes']:
                                if outcome['name'] == 'Over' and outcome['point'] == 2.5:
                                    best_o25 = max(best_o25, outcome['price'])
                                elif outcome['name'] == 'Over' and outcome['point'] == 1.5:
                                    best_o15 = max(best_o15, outcome['price'])

                odds_map[f"{h}_vs_{a}"] = {
                    'h2h':    {'home': best_h, 'away': best_a, 'draw': best_d},
                    'totals': {'over25': best_o25, 'over15': best_o15}
                }

            return odds_map
        except Exception as e:
            print(f"[DataService] Batch Odds Fetch Error: {e}")
            return {}

    @staticmethod
    def get_odds_for_fixture(odds_map, home, away):
        """Robust lookup using direct normalized keys with substring fallback."""
        if not odds_map:
            return None

        h_norm = DataService.normalize_team_name(home)
        a_norm = DataService.normalize_team_name(away)

        key = f"{h_norm}_vs_{a_norm}"
        if key in odds_map:
            return odds_map[key]

        # Fuzzy substring fallback
        for k, v in odds_map.items():
            k_home, k_away = k.split('_vs_')
            if (h_norm in k_home or k_home in h_norm) and (a_norm in k_away or k_away in a_norm):
                return v

        return None

    @staticmethod
    @ttl_cache(ttl=300)
    def fetch_live_odds(api_key, sport_key, home_team, away_team):
        """Deprecated in favour of batch fetch — kept for API compatibility."""
        return None

    @staticmethod
    @ttl_cache(ttl=3600)
    def parallel_ucl_fetch(season="2026"):
        """Builds a global team database across all 5 top domestic leagues for UCL context."""
        domestic_codes = [c for c in LEAGUES_UNDERSTAT.values() if c != "UCL"]
        master_dfs = []

        def fetch_worker(code):
            try:
                df, _ = DataService.fetch_league_data(code, season)
                return [df]
            except Exception:
                return []

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(domestic_codes)) as executor:
            results = list(executor.map(fetch_worker, domestic_codes))
            for res in results:
                if res:
                    master_dfs.extend(res)

        if not master_dfs:
            return pd.DataFrame(columns=_MATCH_COLS)
        valid = [d for d in master_dfs if not d.empty]
        return pd.concat(valid).sort_values('DateTime') if valid else pd.DataFrame(columns=_MATCH_COLS)

    @staticmethod
    @ttl_cache(ttl=1800)
    def preload_competition_context(league_name, season="2026", include_history=True):
        """Background loader: fetches match data and upcoming fixtures for a league."""
        is_ucl = league_name == "Champions League"
        league_code = LEAGUES_UNDERSTAT[league_name]
        status = "OK"

        if is_ucl:
            df = DataService.parallel_ucl_fetch(season) if include_history else pd.DataFrame(columns=_MATCH_COLS)
            upcoming, status = DataService.fetch_free_ucl_fixtures(season)
        else:
            df, _ = DataService.fetch_league_data(league_code, season)

            # Upcoming = rows where xG is NaN (not yet played)
            if not df.empty and 'xG' in df.columns:
                upcoming = df[df['xG'].isna()].copy()
            else:
                upcoming = pd.DataFrame(columns=_MATCH_COLS)

        return league_name, {"df": df, "upcoming": upcoming, "status": status}
