import geopandas as gpd
import pandas as pd
import os

print("Current working directory:", os.getcwd())

# 1. Load soil parameters Excel file
soil_df = pd.read_excel(r"E:\MiniProject\Karnataka_soil_processed_final.xlsx")

# 2. Load GeoJSON polygons
geo_df = gpd.read_file(r"E:\MiniProject\SoilGeojson.geojson")

# 3. Reproject polygons to WGS84 (EPSG:4326 → lat/lon)
geo_df = geo_df.to_crs(epsg=4326)

# 4. Compute centroid for each polygon
geo_df["centroid"] = geo_df.geometry.centroid
geo_df["latitude"] = geo_df.centroid.y
geo_df["longitude"] = geo_df.centroid.x

# 5. Debug: show columns
print("Soil Excel columns:", soil_df.columns)
print("GeoJSON columns:", geo_df.columns)

# 6. Merge soil parameters with coordinates using taluk name
# ⚠️ Adjust 'Taluk' if your Excel column name differs
merged_df = soil_df.merge(
    geo_df[["KGISTalukN", "latitude", "longitude"]],
    left_on="Taluk/Block",   # <-- change this if your Excel column is different
    right_on="KGISTalukN",
    how="left"
)

print("Merged rows:", len(merged_df))

# 7. Save final dataset as CSV
merged_df.to_csv(r"E:\MiniProject\soil_parameters_with_coords.csv", index=False)

print("✅ Merged dataset saved as soil_parameters_with_coords.csv")
