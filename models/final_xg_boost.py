import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib

df_2024 = pd.read_csv("Data_set/fantasy_data_2024.csv")
df_2025 = pd.read_csv("Data_set/fantasy_data_2025.csv")
venue_data = pd.read_csv("Data_set/venue_data.csv")

# Standardize columns across years

# Select features from 2024 & 2025
df_2024 = df_2024[['season', 'match_id', 'fullName', 'venue_id', 'calculated_batting_fp', 'calculated_bowling_fp', 'strike_rate', 'economyRate', 'runs', 'wickets']].copy()
df_2025 = df_2025[['season', 'match_id', 'fullName', 'venue_id', 'calculated_batting_fp', 'calculated_bowling_fp', 'strike_rate', 'economyRate', 'runs', 'wickets']].copy()
df_2025['Total_FP'] = df_2025['calculated_batting_fp'] + df_2025['calculated_bowling_fp']
df_2024['Total_FP'] = df_2024['calculated_batting_fp'] + df_2024['calculated_bowling_fp']

# Add a year indicator column before concatenation
df_2024['data_year'] = 2024
df_2025['data_year'] = 2025

# Concatenate all fantasy data
fantasy_data = pd.concat([df_2024, df_2025], ignore_index=True)

# Merge with venue features
venue_data.rename(columns={'Stadium_number': 'venue_id'}, inplace=True)
fantasy_data = fantasy_data.merge(venue_data, on='venue_id', how='left')

# Feature engineering
features = ['strike_rate', 'economyRate', 'runs', 'wickets', 'calculated_batting_fp', 'calculated_bowling_fp',
            'batting_friendly', 'bowling_friendly', 'Dew', 'Spin_friendly', 'Pace_friendly',
            'Straight_boundary', 'Square_boundary']

# Ensure numeric types
for col in features:
    fantasy_data[col] = pd.to_numeric(fantasy_data[col], errors='coerce')

# Fill missing values
fantasy_data['strike_rate'].fillna(100.0, inplace=True)
fantasy_data['economyRate'].fillna(7.5, inplace=True)
fantasy_data['wickets'].fillna(0, inplace=True)
fantasy_data['runs'].fillna(0, inplace=True)
fantasy_data['calculated_batting_fp'].fillna(0, inplace=True)
fantasy_data['calculated_bowling_fp'].fillna(0, inplace=True)
venue_features = ['batting_friendly', 'bowling_friendly', 'Dew', 'Spin_friendly', 'Pace_friendly',
                  'Straight_boundary', 'Square_boundary']
fantasy_data[venue_features] = fantasy_data[venue_features].fillna(0)


fantasy_data.dropna(subset=['Total_FP'], inplace=True)

weight_2025 = 3.0
weight_2024 = 1.0

print("Final shape of fantasy_data:", fantasy_data.shape)
print("Data distribution by year:")
year_counts = fantasy_data['data_year'].value_counts().sort_index()
for year, count in year_counts.items():
    print(f"  Year {year}: {count} records ({count/len(fantasy_data)*100:.1f}%)")
print(f"Weight ratio - 2025:{weight_2025} vs 2024:{weight_2024} (higher weight for 2025 data)")

X = fantasy_data[features]
y = fantasy_data['Total_FP']

sample_weights = fantasy_data['data_year'].map({2024: weight_2024, 2025: weight_2025}).values

X_train, X_test, y_train, y_test, train_weights, test_weights = train_test_split(
    X, y, sample_weights, test_size=0.2, random_state=42
)

model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=150, learning_rate=0.1, max_depth=6)
model.fit(X_train, y_train, sample_weight=train_weights)

y_pred = model.predict(X_test)
print("\nModel Evaluation:")
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
print("Updated Model")


joblib.dump(model, 'virat_query_refined_trained_model.pkl')
print("Model saved to virat_query_refined_trained_model.pkl")