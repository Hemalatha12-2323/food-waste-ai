import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("data.csv")

# Input (features)
X = data[['temperature', 'event']]

# Output (target)
y = data['sales']

# Train model
model = LinearRegression()
model.fit(X, y)

print("Model trained successfully ✅")
