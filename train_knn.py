import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
import joblib

# 1. Load merged dataset
df = pd.read_csv(r"E:\MiniProject\soil_parameters_with_coords.csv")

# 2. Features (latitude, longitude)
X = df[["latitude", "longitude"]]

# 3. Targets (soil parameters)
y = df[["pH", "OC (%)", "N (kg/ha)", "P (kg/ha)", "K (kg/ha)"]]

# 4. Train KNN model
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X, y)

# 5. Save trained model
joblib.dump(knn, r"E:\MiniProject\backend\soil_knn.pkl")

print("✅ KNN model trained and saved as soil_knn.pkl")
