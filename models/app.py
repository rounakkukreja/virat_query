import pandas as pd
import joblib
import numpy as np
import os
import sys
from collections import defaultdict
from rapidfuzz import process, fuzz


np.random.seed(42)
os.environ['PYTHONHASHSEED'] = '42'


MODEL_PATH = "virat_query_refined_trained_model.pkl"
model = joblib.load(MODEL_PATH) 


def load_data():
    fantasy_data = pd.concat([
        pd.read_csv(f"Data_set/fantasy_data_{year}.csv").assign(season=year)
        for year in [2024, 2025]
    ], ignore_index=True)
    
    fantasy_data = fantasy_data.rename(columns={
        'calculated_batting_FP': 'batting_fp',
        'calculated_bowling_FP': 'bowling_fp'
    })
    batting_fp = fantasy_data['batting_fp']
    bowling_fp = fantasy_data['bowling_fp']
    total_fp = batting_fp + bowling_fp
    fantasy_data['credit'] = np.clip((total_fp / 10) + 5, 8, 10)
    return fantasy_data

fantasy_data = load_data()
venue_data = pd.read_csv("Data_set/venue_data.csv")
venue_info = pd.read_csv("Data_set/ipl_schedule_with_venues.csv")

mapped_schedule = pd.read_csv("Data_set/mapped_schedule.csv")


venue_team_map = pd.read_csv("Data_set/venue_info.csv")

def deterministic_player_matching(current_squad):
    current_squad.columns = current_squad.columns.str.strip().str.lower()
    current_squad = current_squad.rename(columns={
        'player name': 'player',
        'player type': 'player_type',
        'credits': 'credit'
    })
    
    fantasy_names = fantasy_data['fullName'].str.strip().str.lower()
    matched = []
    
    current_squad = current_squad.sort_values('player').reset_index(drop=True)
    
    for _, player in current_squad.iterrows():
        pname = player['player'].strip().lower()
        if pname in ['ruturaj gaikwad', 'glenn phillips']:
            continue
            
        match, score, _ = process.extractOne(
            pname, fantasy_names, scorer=fuzz.token_sort_ratio
        )
        if score > 85:
            matched_player = fantasy_data[fantasy_names == match].iloc[0]
            matched.append({
                'fullname': matched_player['fullName'],
                'current_team': player['team'],
                'player_type': player['player_type'],
                'credit': player['credit'],
                'batting_fp': matched_player['batting_fp'],
                'bowling_fp': matched_player['bowling_fp'],
            })
    return pd.DataFrame(matched)

def predict_points(df, venue_features):
    venue_matrix = np.tile(venue_features.values, (len(df), 1))
    X = pd.concat([
        df.select_dtypes(include=np.number).reset_index(drop=True),
        pd.DataFrame(venue_matrix, columns=venue_features.columns)
    ], axis=1)
    
    booster = model.get_booster()
    expected_features = booster.feature_names
    X = X.reindex(columns=expected_features, fill_value=0)
    return model.predict(X)

def optimized_team_selection(players, max_credits=100):
    def build_team(bowler_target):
        team = {'bowl': [], 'bat': [], 'wk': [], 'ar': []}
        credit_used = 0
        
       
        ar_candidates = players[
            (players['player_type'].str.lower() == 'ar') & 
            (players['credit'] >= 7) & 
            (players['credit'] <= 9)
        ].sort_values('predicted_fp', ascending=False)
        
        
        for _, player in ar_candidates.iterrows():
            if len(team['ar']) >= 2:
                break
            if credit_used + player['credit'] <= max_credits:
                team['ar'].append(player)
                credit_used += player['credit']
        
        
        mid_credit = players[
            (players['credit'] >= 7.5) & 
            (players['credit'] <= 9)
        ].sample(frac=1, random_state=42)

        for _, player in mid_credit.iterrows():
            role = player['player_type'].lower()
            # Skip if player is already in team
            if player.name in [p.name for p in team[role]]:
                continue
            if role == 'bowl' and len(team['bowl']) >= bowler_target:
                continue
            if credit_used + player['credit'] > max_credits:
                continue
            if role != 'bowl' and len(team[role]) >= 5:
                continue
                
            team[role].append(player)
            credit_used += player['credit']

        remaining_slots = 11 - sum(len(v) for v in team.values())
        candidates = players[
            ~players.index.isin([x.name for role in team.values() for x in role])
        ].sort_values('predicted_fp', ascending=False)

        for _, player in candidates.iterrows():
            if sum(len(v) for v in team.values()) >= 11:
                break
                
            role = player['player_type'].lower()
            new_cost = credit_used + player['credit']
            
            if new_cost > max_credits:
                continue
            if role == 'bowl' and len(team['bowl']) >= bowler_target:
                continue
            if role != 'bowl' and len(team[role]) >= 5:
                continue
                
            team[role].append(player)
            credit_used += player['credit']

        final_team = pd.DataFrame([p for role in team.values() for p in role]).head(11)
        bowler_count = len(final_team[final_team['player_type'] == 'bowl'])
        ar_count = len(final_team[final_team['player_type'].str.lower() == 'ar'])
        
        return {
            'team': final_team,
            'score': final_team['predicted_fp'].sum(),
            'valid': 3 <= bowler_count <= 4,
            'ar_count': ar_count
        }

    team_variants = []
    for bowler_target in [3, 4]:
        variant = build_team(bowler_target)
        if variant['valid']:
            team_variants.append(variant)

    if not team_variants:
        fallback = build_team(4)
        fallback['team'] = fallback['team'].iloc[:11]
        return fallback['team']

    # Prioritize teams with more all-rounders if scores are close
    if len(team_variants) > 1:
        # Find the highest score
        max_score = max(variant['score'] for variant in team_variants)
        # Consider teams within 5% of the max score
        close_variants = [v for v in team_variants if v['score'] >= max_score * 0.95]
        
        if len(close_variants) > 1:
            # If multiple teams are close in score, pick the one with more all-rounders
            best_team = max(close_variants, key=lambda x: (x['ar_count'], x['score']))
        else:
            best_team = max(team_variants, key=lambda x: x['score'])
    else:
        best_team = team_variants[0]
        
    return best_team['team'].sort_values(
        by='predicted_fp', 
        ascending=False
    ).reset_index(drop=True)

def select_captains(team_df):
    eligible_players = team_df[
        team_df['player_type'].isin(['bat', 'ar', 'wk'])
    ].copy()
    
    if len(eligible_players) < 2:
        raise ValueError("Not enough eligible candidates for captain selection")
    
    eligible_players['performance_score'] = (
        eligible_players['predicted_fp'] * 0.7 + 
        (eligible_players['credit'] / 10) * 0.3
    )
    
    best_pair = None
    max_score = -1
    
    for i in range(len(eligible_players)):
        for j in range(i+1, len(eligible_players)):
            team1 = eligible_players.iloc[i]['current_team']
            team2 = eligible_players.iloc[j]['current_team']
            
            if team1 != team2:
                combined_score = (
                    eligible_players.iloc[i]['performance_score'] + 
                    eligible_players.iloc[j]['performance_score']
                )
                
                if combined_score > max_score:
                    max_score = combined_score
                    best_pair = (i, j)
    
    if not best_pair:
        top_two = eligible_players.nlargest(2, 'performance_score')
        return top_two.iloc[0], top_two.iloc[1]
    
    captain = eligible_players.iloc[best_pair[0]]
    vice = eligible_players.iloc[best_pair[1]]
    
    if vice['performance_score'] > captain['performance_score']:
        captain, vice = vice, captain
        
    return captain, vice
    
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python app.py <match_number>")
        sys.exit(1)

    match_number = sys.argv[1]
    SQUAD_FILE = "SquadPlayerNames_IndianT20League.xlsx"

    # FIX 2: Use absolute path for squad file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    squad_path = os.path.join(current_dir, SQUAD_FILE)
    
    if not os.path.isfile(squad_path):
        print(f"Error: Squad file not found at {squad_path}")
        print("Please ensure:")
        print("1. The file exists in your current directory")
        print("2. You're using the correct Docker command:")
        print(f"docker run --rm -v $(pwd)/{SQUAD_FILE}:/app/{SQUAD_FILE} virat_query_gameathon <match_number>")
        sys.exit(1)

    try:
        try:
            # Try to load match data from Excel sheet
            squad = (
                pd.read_excel(squad_path, sheet_name=f"Match_{match_number}")
                .rename(columns={
                    'Credits': 'credit',
                    'Player Type': 'player_type',
                    'Player Name': 'player',
                    'Team': 'team',
                    'IsPlaying': 'playing_status'
                })
                .query("playing_status in ['PLAYING', 'X_FACTOR_SUBSTITUTE']")
                .pipe(lambda df: df.assign(
                    team=df['team'].str.strip().str.upper(),
                    player=df['player'].str.strip(),
                    player_type=df['player_type'].replace({'ALL': 'AR'}).str.lower()
                ))
            )
        except Exception as e:
            print(f"Sheet for Match_{match_number} not found. Generating squad from team data...")
            
            # Get match information from mapped schedule using match_id
            match_info = mapped_schedule[mapped_schedule['match_id'] == int(match_number)]
            
            if match_info.empty:
                # If not found in mapped_schedule, try the venue_info as fallback
                match_info = venue_info[venue_info['Match Number'] == int(match_number)]
                if match_info.empty:
                    raise ValueError(f"Match {match_number} not found in schedule")
            
            # FIX 3: Add team ID to short name mapping
            team_id_to_short = {
                1: "CHE",  # Chennai Super Kings
                2: "DC",   # Delhi Capitals
                3: "GT",   # Gujarat Titans
                4: "KKR",  # Kolkata Knight Riders
                5: "LSG",  # Lucknow Super Giants
                6: "MI",   # Mumbai Indians
                7: "PBKS", # Punjab Kings
                8: "RR",   # Rajasthan Royals
                9: "RCB",  # Royal Challengers Bengaluru
                10: "SRH"  # Sunrisers Hyderabad
            }
            
            # Get HomeTeamID and AwayTeamID from mapped_schedule
            if 'HomeTeamID' in match_info.columns and 'AwayTeamID' in match_info.columns:
                home_team_id = match_info.iloc[0]['HomeTeamID']
                away_team_id = match_info.iloc[0]['AwayTeamID']
                
                if pd.notna(home_team_id) and pd.notna(away_team_id):
                    home_team_short = team_id_to_short.get(int(home_team_id))
                    away_team_short = team_id_to_short.get(int(away_team_id))
                    
                    if home_team_short is not None and away_team_short is not None:
                        print(f"Using team IDs from mapped_schedule.csv: Home team: {home_team_short}, Away team: {away_team_short}")
                    else:
                        raise ValueError(f"Team short names not available for team IDs {home_team_id} and {away_team_id}")
                else:
                    # Fallback to venue-based team selection
                    venue_id = match_info.iloc[0]['VenueID'] if 'VenueID' in match_info.columns else match_info.iloc[0]['venue_id']
                    if pd.isna(venue_id):
                        raise ValueError(f"Venue ID not available for match {match_number}")
                    
                    # Get home team based on venue
                    home_team_info = venue_team_map[venue_team_map['venue_id'] == int(venue_id)]
                    if home_team_info.empty:
                        raise ValueError(f"No team found for venue ID {venue_id}")
                    
                    home_team_short = home_team_info.iloc[0]['Short_Name']
                    if pd.isna(home_team_short):
                        raise ValueError(f"Home team short name not available for venue ID {venue_id}")
                    
                    # Get all teams with valid short names for away team selection
                    all_teams = venue_team_map['Short_Name'].dropna().tolist()
                    
                    # Use match number to deterministically select an away team
                    away_team_index = (int(match_number) % len(all_teams))
                    away_team_short = all_teams[away_team_index]
                    
                    # Make sure home and away teams are different
                    if away_team_short == home_team_short:
                        away_team_index = (away_team_index + 1) % len(all_teams)
                        away_team_short = all_teams[away_team_index]
                    
                    print(f"Using venue-based team selection: Home team: {home_team_short}, Away team: {away_team_short}")
            else:
                # Fallback to venue-based team selection
                venue_id = match_info.iloc[0]['venue_id']
                if pd.isna(venue_id):
                    raise ValueError(f"Venue ID not available for match {match_number}")
                
                # Get home team based on venue
                home_team_info = venue_team_map[venue_team_map['venue_id'] == int(venue_id)]
                if home_team_info.empty:
                    raise ValueError(f"No team found for venue ID {venue_id}")
                
                home_team_short = home_team_info.iloc[0]['Short_Name']
                if pd.isna(home_team_short):
                    raise ValueError(f"Home team short name not available for venue ID {venue_id}")
                
                # Get all teams with valid short names for away team selection
                all_teams = venue_team_map['Short_Name'].dropna().tolist()
                
                # Use match number to deterministically select an away team
                away_team_index = (int(match_number) % len(all_teams))
                away_team_short = all_teams[away_team_index]
                
                # Make sure home and away teams are different
                if away_team_short == home_team_short:
                    away_team_index = (away_team_index + 1) % len(all_teams)
                    away_team_short = all_teams[away_team_index]
                
                print(f"Using venue-based team selection: Home team: {home_team_short}, Away team: {away_team_short}")
            
            # Load all squad data
            # FIX 4: Correct path for squad data
            squad_data_path = os.path.join(current_dir, "Data_set", "SquadPlayerNames_IndianT20League - SquadData_AllTeams.csv")
            all_squad_data = pd.read_csv(squad_data_path)
            
            # Filter players for the two teams
            home_players = all_squad_data[all_squad_data['Team'] == home_team_short]
            away_players = all_squad_data[all_squad_data['Team'] == away_team_short]
            
            # Combine players from both teams
            squad = pd.concat([home_players, away_players]).rename(columns={
                'Credits': 'credit',
                'Player Type': 'player_type',
                'Player Name': 'player',
                'Team': 'team'
            }).pipe(lambda df: df.assign(
                team=df['team'].str.strip().str.upper(),
                player=df['player'].str.strip(),
                player_type=df['player_type'].replace({'ALL': 'AR'}).str.lower()
            ))
            
            # Add playing_status column (assume all players are playing)
            squad['playing_status'] = 'PLAYING'
    except Exception as e:
        print(f"Error loading squad data: {str(e)}")
        sys.exit(1)

    # Get venue features
    venue_row = venue_info[venue_info['Match Number'] == int(match_number)].iloc[0]
    venue_features = venue_data[
        venue_data['Stadium'].str.strip().str.lower() == 
        venue_row['Stadium'].strip().lower()
    ].replace({
        'Yes': 1, 'No': 0, 'High': 2, 'Medium': 1, 'Low': 0,
        'Short': 0, 'Long': 2, 'Very High': 3, 'Very Low': -1
    }).select_dtypes(include=np.number).mean().to_frame().T

    players = deterministic_player_matching(squad)
    players['predicted_fp'] = predict_points(players, venue_features)

    final_team = optimized_team_selection(players)
    used_players = set(final_team['fullname'])

    backups = players[
        (~players['fullname'].isin(used_players)) &
        (players['credit'].between(7.0, 9.0))
    ].sort_values('predicted_fp', ascending=False)

    backup_roles = defaultdict(int)
    final_backups = []

    for _, player in backups.iterrows():
        if len(final_backups) >= 4:
            break
        role = player['player_type']
        if backup_roles[role] < 2:
            final_backups.append(player)
            backup_roles[role] += 1

    final_backups_df = pd.DataFrame(final_backups)

    try:
        captain, vice = select_captains(final_team)
        
        if captain['current_team'] == vice['current_team']:
            print("Warning: Captain and Vice from same team! Using fallback selection")
            vice = final_team[
                (final_team['current_team'] != captain['current_team']) &
                (final_team['player_type'].isin(['bat', 'ar', 'wk']))
            ].iloc[0]
            
        final_team.loc[final_team['fullname'] == captain['fullname'], 'role'] = 'Captain'
        final_team.loc[final_team['fullname'] == vice['fullname'], 'role'] = 'Vice Captain'

    except Exception as e:
        print(f"Captain selection failed: {str(e)}")
        final_team['role'] = 'Player'
        final_team.iloc[0, final_team.columns.get_loc('role')] = 'Captain'
        final_team.iloc[1, final_team.columns.get_loc('role')] = 'Vice Captain'

    final_team['selection'] = 'Playing XI'
    final_backups_df = pd.DataFrame(final_backups).assign(
        role='Backup',
        selection='Backup'
    )

    full_output = pd.concat([
        final_team[['fullname', 'current_team', 'player_type', 'credit', 'role', 'selection']],
        final_backups_df[['fullname', 'current_team', 'player_type', 'credit', 'role', 'selection']]
    ], ignore_index=True)

    output_path = "virat_query_output.csv"
    full_output.to_csv(output_path, index=False)

    print("\nFinal Team with Backups:")
    print(full_output)
    print(f"\nTeam saved to {output_path}")