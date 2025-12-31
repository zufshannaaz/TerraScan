import geopandas as gpd
import pandas as pd
import joblib

# Load GeoJSON and Excel
geo = gpd.read_file(r"E:\MiniProject\SoilGeojson.geojson")
df = pd.read_excel(r"E:\MiniProject\Karnataka_soil_processed_final.xlsx")

# Standardize column names
df.rename(columns={"Taluk/Block": "KGISTalukN", "District": "KGISDistri"}, inplace=True)

# Normalize taluk names for matching
df["KGISTalukN"] = df["KGISTalukN"].astype(str).str.strip().str.lower()
geo["KGISTalukN"] = geo["KGISTalukN"].astype(str).str.strip().str.lower()

# Merge ONLY on taluk names
merged = geo.merge(df, on="KGISTalukN", how="left")

# Build lookup dictionary
param_lookup = {}
for _, row in merged.iterrows():
    for col in df.columns:
        if col.startswith("Soil_") and row[col] == 1:
            soil_type = col.replace("Soil_", "").replace("_", " ").strip()
            param_lookup[soil_type] = {
                "pH": row.get("pH"),
                "organic_carbon": row.get("OC (%)"),
                "nitrogen": row.get("N (kg/ha)"),
                "phosphorus": row.get("P (kg/ha)"),
                "potassium": row.get("K (kg/ha)"),
            }

# Save dictionary
joblib.dump(param_lookup, r"E:\MiniProject\backend\soil_param_model.pkl")

print("✅ soil_param_model.pkl rebuilt successfully")
print("Sample keys:", list(param_lookup.keys())[:10])
