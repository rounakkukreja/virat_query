
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb
from tensorflow.keras.models import Model, save_model
from tensorflow.keras.layers import Input, Dense, Embedding, Flatten, Concatenate
from tensorflow.keras.optimizers import Adam
import joblib

# Load and merge data
final_25 = pd.read_csv('Data_set/final_25.csv')
final_24 = pd.read_csv('Data_set/final_24.csv').rename(columns={'atch_id': 'match_id'})
final_23 = pd.read_csv('Data_set/final_23.csv')
df = pd.concat([final_25, final_24, final_23], ignore_index=True)

venue_info = pd.read_csv('Data_set/venue_info.csv')
venue_data = pd.read_csv('Data_set/venue_data.csv')
venue_merged = pd.merge(venue_info, venue_data, on='Stadium')
df = pd.merge(df, venue_merged, left_on=['venue_id', 'season'], right_on=['venue_id', 'Year'], how='left')

# Feature selection
categorical_cols = ['fullName', 'home_team', 'away_team', 'venue', 'batting_team', 'bowling_team', 'Stadium']
numerical_cols = ['runs', 'balls', 'fours', 'sixes', 'strike_rate', 'overs', 'total_balls',
                  'dots', 'maidens', 'conceded', 'foursConceded', 'sixesConceded', 'wickets',
                  'economyRate', 'batting_friendly', 'bowling_friendly']

# Encode categorical features
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le
joblib.dump(label_encoders, 'label_encoders.pkl')

# Define targets and features
X = df[numerical_cols + categorical_cols]
y_bowling = df['bowling_fp']
y_batting = df['batting_fp']

# Train-test split
X_train, X_test, y_bowling_train, y_bowling_test = train_test_split(X, y_bowling, test_size=0.2, random_state=42)
X_train, X_test, y_batting_train, y_batting_test = train_test_split(X, y_batting, test_size=0.2, random_state=42)

# Normalize numerical features
scaler = StandardScaler()
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
joblib.dump(scaler, 'scaler.pkl')

# Neural Network Model
def build_nn(input_numerical, categorical_cols, X):
    numerical_input = Input(shape=(input_numerical,), name='numerical_input')
    inputs = [numerical_input]
    embeddings = []
    for col in categorical_cols:
        input_dim = X[col].nunique() + 1
        embedding_dim = min(50, (input_dim // 2) + 1)
        inp = Input(shape=(1,), name=f'input_{col}')
        emb = Embedding(input_dim, embedding_dim)(inp)
        emb = Flatten()(emb)
        inputs.append(inp)
        embeddings.append(emb)
    concat = Concatenate()([numerical_input] + embeddings)
    dense = Dense(128, activation='relu')(concat)
    dense = Dense(64, activation='relu')(dense)
    output = Dense(1, activation='linear')(dense)
    model = Model(inputs=inputs, outputs=output)
    model.compile(optimizer=Adam(0.001), loss='mse')
    return model

# Prepare inputs for NN
X_train_numerical = X_train[numerical_cols].values
X_train_categorical = [X_train[col].values for col in categorical_cols]
X_test_numerical = X_test[numerical_cols].values
X_test_categorical = [X_test[col].values for col in categorical_cols]

# Train Bowling Models
nn_bowling = build_nn(len(numerical_cols), categorical_cols, X)
nn_bowling.fit([X_train_numerical] + X_train_categorical, y_bowling_train, epochs=30, batch_size=32, verbose=1)

lgbm_bowling = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.05)
lgbm_bowling.fit(X_train, y_bowling_train)

# Hybrid Predictions for Bowling
nn_preds_bowling = nn_bowling.predict([X_test_numerical] + X_test_categorical).flatten()
lgbm_preds_bowling = lgbm_bowling.predict(X_test)
hybrid_preds_bowling = (nn_preds_bowling + lgbm_preds_bowling) / 2

# Evaluate Bowling
print("Bowling Hybrid Model:")
print(f"MAE: {mean_absolute_error(y_bowling_test, hybrid_preds_bowling):.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_bowling_test, hybrid_preds_bowling)):.2f}")
print(f"R²: {r2_score(y_bowling_test, hybrid_preds_bowling):.2f}")

# Train Batting Models
nn_batting = build_nn(len(numerical_cols), categorical_cols, X)
nn_batting.fit([X_train_numerical] + X_train_categorical, y_batting_train, epochs=30, batch_size=32, verbose=1)

lgbm_batting = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.05)
lgbm_batting.fit(X_train, y_batting_train)

# Hybrid Predictions for Batting
nn_preds_batting = nn_batting.predict([X_test_numerical] + X_test_categorical).flatten()
lgbm_preds_batting = lgbm_batting.predict(X_test)
hybrid_preds_batting = (nn_preds_batting + lgbm_preds_batting) / 2

# Evaluate Batting
print("\nBatting Hybrid Model:")
print(f"MAE: {mean_absolute_error(y_batting_test, hybrid_preds_batting):.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_batting_test, hybrid_preds_batting)):.2f}")
print(f"R²: {r2_score(y_batting_test, hybrid_preds_batting):.2f}")

# Save Models
save_model(nn_bowling, 'nn_bowling.h5')
save_model(nn_batting, 'nn_batting.h5')
joblib.dump(lgbm_bowling, 'lgbm_bowling.pkl')
joblib.dump(lgbm_batting, 'lgbm_batting.pkl')