import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score

data = {
    "area": [1000, 1200, 1500, 1800, 2000, 2200, 2500,
             2800, 3000, 3200, 1100, 1400, 1700, 2100, 2600],

    "bedrooms": [2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 2, 3, 3, 4, 4],

    "bathrooms": [1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 1, 2, 2, 3, 3],

    "house_age": [10, 8, 5, 7, 4, 3, 6, 2, 1, 3, 12, 9, 5, 4, 2],

    "location_score": [5, 6, 7, 6, 8, 8, 9, 9, 10, 9, 5, 7, 6, 8, 9],

    "price": [2000000, 2500000, 3500000, 4000000, 4500000,
              5500000, 6000000, 7000000, 8500000, 9000000,
              2200000, 3200000, 3800000, 5800000, 7500000]
}

df = pd.DataFrame(data)

print(df)

X = df.drop("price", axis=1)

y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nActual Prices:")
print(list(y_test))

print("\nPredicted Prices:")
print(predictions)

print("\nMAE:", mean_absolute_error(y_test, predictions))

print("R2 Score:", r2_score(y_test, predictions))

new_house = [[2000, 3, 2, 5, 8]]

price = model.predict(new_house)

print("\nPredicted House Price:", price[0])