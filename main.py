import pandas as pd
import numpy as np
import lightgbm as lgb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pickle

from sklearn.metrics import mean_absolute_error
import os
from pulp import LpMaximize, LpProblem, LpVariable

def safe_load_csv(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    return pd.read_csv(filepath)

# Ensure the models directory exists
os.makedirs("models", exist_ok=True)

# Verify column names in datasets and adjust as needed
# Example: Ensure "venue_id", "Spin_friendly", "Dew", etc., exist in the datasets

# ----------------------------
# STEP 1: DATA LOADING & MERGING
# ----------------------------/
def load_data():
    # Load player performance data
    batters = safe_load_csv(r"C:\coding\ipl_fantasy_xg_boost\Data_sets\batters25_fp.csv")
    bowlers = safe_load_csv(r"C:\coding\ipl_fantasy_xg_boost\Data_set\bowlers25_fp.csv")
    players = pd.concat([batters, bowlers])
    
    # Load venue data
    venue_info = safe_load_csv("venue.info.csv")
    venue_stats = safe_load_csv("venue_data.csv")
    venues = pd.merge(venue_info, venue_stats, on="Stadium")
    
    # Merge with player data
    df = pd.merge(players, venues, left_on="venue_id", right_on="venue_id")
    return df

# ----------------------------
# STEP 2: FEATURE ENGINEERING
# ----------------------------
def preprocess(df):
    # Batting features
    df["batting_avg"] = df["runs"] / (df["dismissal"].apply(lambda x: 1 if x != "not_out" else 0.1))
    df["boundary_percent"] = (df["fours"]*4 + df["sixes"]*6) / df["runs"].replace(0, 1)
    
    # Bowling features
    df["bowling_avg"] = df["conceded"] / df["wickets"].replace(0, 0.1)
    df["dot_percent"] = df["dots"] / df["total_balls"]
    
    # Recent form (last 3 matches)
    df["recent_form"] = df.groupby("fullName")["fp"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    
    # Venue features
    df["is_spin_friendly"] = df["Spin_friendly"].astype(int)
    df["is_dewy"] = df["Dew"].astype(int)
    
    return df

# ----------------------------
# STEP 3: MODEL TRAINING
# ----------------------------
def train_lgbm(X_train, y_train):
    model = lgb.LGBMRegressor(
        objective="regression",
        num_leaves=31,
        learning_rate=0.05,
        n_estimators=200
    )
    model.fit(X_train, y_train)
    return model

def train_nn(X_train_nn, y_train):
    model = Sequential([
        Dense(64, activation="relu", input_shape=(X_train_nn.shape[1],)),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X_train_nn, y_train, epochs=20, batch_size=32, validation_split=0.1)
    return model

# ----------------------------
# STEP 4: HYBRID PREDICTION
# ----------------------------
def hybrid_predict(lgb_model, nn_model, X_lgb, X_nn, scaler, lgb_weight=0.7):
    lgb_pred = lgb_model.predict(X_lgb)
    nn_pred = nn_model.predict(scaler.transform(X_nn)).flatten()
    return lgb_weight * lgb_pred + (1 - lgb_weight) * nn_pred

# ----------------------------
# STEP 5: TEAM OPTIMIZATION
# ----------------------------
def select_team(players, budget=100):
    values = players["predicted_fp"].tolist()
    weights = players["player_credits"].tolist()
    total_value, selected_indices = knapsack_pulp(values, weights, budget)
    return players.iloc[selected_indices]

def knapsack_pulp(values, weights, capacity):
    """
    Solves the knapsack problem using the pulp library.

    Args:
        values (list): List of item values (e.g., player scores).
        weights (list): List of item weights (e.g., player costs).
        capacity (int): Maximum capacity (e.g., budget).

    Returns:
        tuple: Total value and list of selected item indices.
    """
    n = len(values)
    # Define the problem
    prob = LpProblem("Knapsack", LpMaximize)

    # Define variables
    x = [LpVariable(f"x{i}", cat="Binary") for i in range(n)]

    # Objective function
    prob += sum(values[i] * x[i] for i in range(n))

    # Constraint: Total weight <= capacity
    prob += sum(weights[i] * x[i] for i in range(n)) <= capacity

    # Solve the problem
    prob.solve()

    # Extract the results
    selected = [i for i in range(n) if x[i].value() == 1]
    total_value = sum(values[i] for i in selected)

    return total_value, selected

# Example usage of knapsack_pulp
values = [10, 40, 30, 50]  # Example player scores
weights = [5, 8, 7, 10]    # Example player costs
capacity = 15              # Budget or capacity

total_value, selected = knapsack_pulp(values, weights, capacity)
print(f"Total Value: {total_value}, Selected Items: {selected}")

# ----------------------------
# MAIN EXECUTION
# ----------------------------
if __name__ == "__main__":
    # Load and preprocess
    df = preprocess(load_data())
    
    # Define features
    lgb_features = [
        "runs", "balls", "fours", "sixes", "strike_rate", 
        "wickets", "economyRate", "dots", "conceded",
        "batting_avg", "bowling_avg", "boundary_percent", "dot_percent"
    ]
    nn_features = [
        "venue_id", "is_spin_friendly", "is_dewy", 
        "recent_form", "batting_position"
    ]
    target = "fp"
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        df[lgb_features + nn_features], 
        df[target], 
        test_size=0.2, 
        random_state=42
    )
    
    # Scale NN features
    scaler = StandardScaler()
    X_train_nn = scaler.fit_transform(X_train[nn_features])
    
    # Train models
    lgb_model = train_lgbm(X_train[lgb_features], y_train)
    nn_model = train_nn(X_train_nn, y_train)
    
    # Save models
    lgb_model.booster_.save_model("models/lgbm_model.txt")
    nn_model.save("models/nn_model.h5")
    pickle.dump(scaler, open("models/scaler.pkl", "wb"))
    
    # Evaluate
    test_pred = hybrid_predict(
        lgb_model, nn_model, 
        X_test[lgb_features], X_test[nn_features], scaler
    )
    print(f"Hybrid MAE: {mean_absolute_error(y_test, test_pred)}")
    
    # Generate Dream11 team
    squad = pd.read_csv("squad.csv")
    df["predicted_fp"] = hybrid_predict(
        lgb_model, nn_model, 
        df[lgb_features], df[nn_features], scaler
    )
    dream11_team = select_team(
        pd.merge(df, squad, left_on="fullName", right_on="Player_Name")
    )
    print(dream11_team[["Player_Name", "predicted_fp", "Credits"]].sort_values("predicted_fp", ascending=False))