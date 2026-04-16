import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import pickle

# Load data
data = pd.read_csv("data.csv")

# Encode categorical data
le_weather = LabelEncoder()
le_event = LabelEncoder()

data["Weather"] = le_weather.fit_transform(data["Weather"])
data["Event"] = le_event.fit_transform(data["Event"])

# Features and target
X = data[["Weather", "Event"]]
y = data["Sales"]

# Train model
model = RandomForestRegressor()
model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(le_weather, open("weather.pkl", "wb"))
pickle.dump(le_event, open("event.pkl", "wb"))

print("Model trained successfully ✅")