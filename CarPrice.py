# -------------------------------
# Car Price Prediction using ML
# -------------------------------

# STEP 1: Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# STEP 2: Load the dataset
# Make sure car_data.csv is in the same folder
data = pd.read_csv("car_data.csv")

print("First 5 rows of dataset:")
print(data.head())


# STEP 3: Check missing values
print("\nMissing values in each column:")
print(data.isnull().sum())


# STEP 4: Remove rows with missing values
data = data.dropna()


# STEP 5: Select input features and target
# Change column names here if your dataset uses different names
X = data[['year', 'km_driven']]
y = data['price']


# STEP 6: Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# STEP 7: Create and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)


# STEP 8: Predict prices using test data
y_pred = model.predict(X_test)


# STEP 9: Evaluate the model
print("\nModel Evaluation Results:")
print("Mean Squared Error (MSE):", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))


# STEP 10: Visualize Actual vs Predicted Prices
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Price")
plt.show()
