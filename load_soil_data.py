import pandas as pd
import psycopg2

# Connect to PostgreSQL
conn = psycopg2.connect(
    dbname="terrascan",
    user="postgres",
    password="Mysql123@",  # Replace with your actual password
    host="localhost",
    port="5432"
)
cursor = conn.cursor()

# Load image metadata CSV
df = pd.read_csv("soil_images.csv")

# Insert each image record
for _, row in df.iterrows():
    # Get taluk_id from taluk_name
    cursor.execute("SELECT taluk_id FROM taluks WHERE taluk_name = %s", (row["taluk_name"],))
    result = cursor.fetchone()
    if result:
        taluk_id = result[0]
        cursor.execute("""
            INSERT INTO soil_images (image_path, soil_type, taluk_id)
            VALUES (%s, %s, %s)
        """, (row["image_path"], row["soil_type"], taluk_id))
    else:
        print(f"Taluk '{row['taluk_name']}' not found. Skipping image: {row['image_path']}")

conn.commit()
cursor.close()
conn.close()
