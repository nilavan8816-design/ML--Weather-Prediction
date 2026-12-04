# Implementation of Random Forest Algorithm for Weather Prediction

## AIM:

To write a program to predict daily temperature, PM2.5 pollution level and Energy based on environmental sensor data using Random Forest Algorithm.

## Problem Statement and Dataset

The objective of this experiment is to predict temperature, PM2.5 pollution level and solar radiation-related energy measurements using environmental sensor data.

The dataset contains weather station readings such as humidity, temperature, CO2, illumination, atmospheric pressure, PM2.5, PM10, wind direction and wind speed.

**Dataset:** weather-station-eee-block_2024_07_13.csv

**Input Features:**
1. Humidity
2. CO2
3. Illumination
4. Pressure
5. PM10
6. Wind Direction
7. Wind Speed
8. Wind Direction Angle
9. Wind Speed Level

**Target Variables:**
1. Temperature (tem)
2. PM2.5 Pollution Level (pm2_5)
3. Solar Radiation-related Measurement (tsr)

Note: The given dataset does not contain a separate Energy column. The tsr column is used as a solar-radiation-related proxy.

## Equipments Required:

1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter Notebook

## Algorithm

1. Import the required Python libraries and load the weather station dataset.
2. Remove missing values and preprocess the environmental sensor data.
3. Separate the input features and target variables.
4. Split the dataset into training and testing sets.
5. Create and train the Random Forest Regressor model.
6. Predict temperature, PM2.5 and solar radiation-related values.
7. Evaluate the model using Mean Absolute Error, Mean Squared Error and R2 Score.
8. Display the prediction results and visualize the Random Forest model.

## Program:

```python
# Program to implement Random Forest Algorithm
# for Weather Prediction

# Developed by: Hema Ashvitha K
# RegisterNumber: 212224020015

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from google.colab import files
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.tree import plot_tree

# Upload the dataset
uploaded = files.upload()

# Load the dataset
data = pd.read_csv("weather-station-eee-block_2024_07_13.csv")

# Remove rows with missing sensor values
data = data.dropna(subset=[
    "hum", "tem", "co2", "illumination",
    "pressure", "pm2_5", "pm10",
    "wind_direction", "wind_direction_angle",
    "wind_speed", "wind_speed_level", "tsr"
])

# Extract time-related features
data["time"] = pd.to_datetime(data["time"])
data["hour"] = data["time"].dt.hour
data["day"] = data["time"].dt.day

# Select input features
X = data[
    ["hum", "co2", "illumination", "pressure",
     "pm10", "wind_direction", "wind_direction_angle",
     "wind_speed", "wind_speed_level", "hour", "day"]
]

# Convert categorical features into numerical values
X = pd.get_dummies(X, columns=["wind_direction"], drop_first=True)

# Select target variables
y = data[["tem", "pm2_5", "tsr"]]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Random Forest Regressor model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

# Predict weather parameters
y_pred = model.predict(X_test)

# Display predictions
results = pd.DataFrame(
    y_pred,
    columns=["Predicted Temperature",
             "Predicted PM2.5",
             "Predicted TSR"]
)

print("Random Forest Weather Prediction")
print("\nPredicted Values:")
print(results.head(10))

# Evaluate the model
print("\nModel Evaluation:")

for i, target in enumerate(y.columns):
    print("\nTarget:", target)
    print("Mean Absolute Error:",
          mean_absolute_error(y_test.iloc[:, i], y_pred[:, i]))
    print("Mean Squared Error:",
          mean_squared_error(y_test.iloc[:, i], y_pred[:, i]))
    print("R2 Score:",
          r2_score(y_test.iloc[:, i], y_pred[:, i]))

# Visualize one decision tree from the Random Forest
plt.figure(figsize=(24, 12))

plot_tree(
    model.estimators_[0],
    feature_names=X.columns,
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=8
)

plt.title("Random Forest Algorithm - Weather Prediction")
plt.show()

# Save output image
plt.figure(figsize=(24, 12))

plot_tree(
    model.estimators_[0],
    feature_names=X.columns,
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=8
)

plt.title("Random Forest Algorithm - Weather Prediction")
plt.savefig("sam.png", dpi=300, bbox_inches="tight")
plt.close()

# Download output image
files.download("sam.png")
```

## Output:
<img width="966" height="645" alt="image" src="https://github.com/user-attachments/assets/9bd539c7-c5b6-43f9-aa53-0c3fd5b5ad7a" />
<img width="5640" height="2895" alt="exp-10" src="https://github.com/user-attachments/assets/62bb2e11-4d88-487f-bb0c-0898095df354" />

## Result:

Thus the program to implement the Random Forest Algorithm for predicting temperature, PM2.5 pollution level and solar radiation-related values using environmental sensor data is written and verified using Python programming.
