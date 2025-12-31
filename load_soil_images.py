import psycopg2
import pandas as pd

# Load CSV
df = pd.read_csv("soil_images.csv")

# Connect to PostgreSQL
conn = psycopg2.connect(
    host="localhost",           # or your DB host
    database="terrascan",    # replace with your database name
    user="postgres",       # replace with your username
    password="Mysql123@"    # replace with your password
)
cursor = conn.cursor()

# Insert rows
for _, row in df.iterrows():
    taluk_id = int(row["taluk_id"])
    image_path = row["image_path"]
    soil_type = row["soil_type"]

    cursor.execute("""
        INSERT INTO soil_images (taluk_id, image_path, soil_type)
        VALUES (%s, %s, %s)
    """, (taluk_id, image_path, soil_type))

# Finalize
conn.commit()
cursor.close()
conn.close()

print("✅ All rows inserted successfully.")
