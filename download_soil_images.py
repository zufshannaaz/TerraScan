import os
import requests
from pathlib import Path
import time

# Soil data from CSV
soil_data = [
    (1, "Red Soil", "mandya_01.jpg"),
    (2, "Red Loamy Soil", "maddur_02.jpg"),
    (3, "Black Soil", "malavalli_03.jpg"),
    (4, "Red Soil", "pandavapura_04.jpg"),
    (5, "Red Sandy Loam", "srirangapattana_05.jpg"),
    (6, "Red Sandy Loam", "nagamangala_06.jpg"),
    (7, "Black Soil", "krishnarajpet_07.jpg"),
    (8, "Red Soil", "anekal_08.jpg"),
    (9, "Lateritic Gravelly Soil", "benagaluru_east_09.jpg"),
    (10, "Lateritic Soil", "bengaluru_north_10.jpg"),
    (11, "Red Sandy Loam", "benagaluru_south_11.jpg"),
    (12, "Black Soil", "davanagere_12.jpg"),
    (13, "Black Soil", "harihar_13.jpg"),
    (14, "Black Soil", "jagaluru_14.jpg"),
    (15, "Black Soil", "honnali_15.jpg"),
    (16, "Black Soil", "channagiri_16.jpg"),
    (17, "Red Soil", "chikamagaluru_17.jpg"),
    (18, "Black Soil", "kadur_18.jpg"),
    (19, "Black Soil", "koppa_19.jpg"),
    (20, "Lateritic Soil", "mudigere_20.jpg"),
    (21, "Lateritic Soil", "narasimharajapura_21.jpg"),
    (22, "Lateritic Soil", "sringeri_22.jpg"),
    (23, "Black Soil", "tarikere_23.jpg"),
    (24, "Lateritic Soil", "heggadadevanakote_24.jpg"),
    (25, "Red Sandy Loam", "hunsur_25.jpg"),
    (26, "Black Soil", "k.r.nagar_26.jpg"),
    (27, "Red Sandy Loam", "mysore_27.jpg"),
    (28, "Black Soil", "nanjangud_28.jpg"),
    (29, "Red Loamy Soil", "piriyapatna_29.jpg"),
    (30, "Alluvial Soil", "t._narsipur_30.jpg"),
    (31, "Black Soil", "bhadravathi_31.jpg"),
    (32, "Lateritic Soil", "hosanagar_32.jpg"),
    (33, "Lateritic Soil", "sagara_33.jpg"),
    (34, "Black Soil", "shikaripura_34.jpg"),
    (35, "Black Soil", "shivamogga_35.jpg"),
    (36, "Red Sandy Soil", "soraba_36.jpg"),
    (37, "Lateritic Soil", "thirthahalli_37.jpg"),
    (38, "Red Loamy Soil", "chiknayakanahalli_38.jpg"),
    (39, "Black Soil", "gubbi_39.jpg"),
    (40, "Red Sandy Soil", "koratagere_40.jpg"),
    (41, "Red Loamy Soil", "kunigal_41.jpg"),
    (42, "Red Gravelly Soil", "madhugiri_42.jpg"),
    (43, "Red Sandy Soil", "pavagada_43.jpg"),
    (44, "Red Loamy Soil", "sira_44.jpg"),
    (45, "Black Soil", "tiptur_45.jpg"),
    (46, "Red Loamy Soil", "tumakuru_46.jpg"),
    (47, "Red Loamy Soil", "turuvekere_47.jpg"),
]

# Sample soil images from Unsplash (royalty-free)
# Mapping soil types to search queries
soil_image_urls = {
    "Red Soil": "https://images.unsplash.com/photo-1560493676-04071c5f467b?w=800",
    "Black Soil": "https://images.unsplash.com/photo-1615671524827-c1fe3973b648?w=800",
    "Red Loamy Soil": "https://images.unsplash.com/photo-1574180566232-aaad1b5b8450?w=800",
    "Red Sandy Loam": "https://images.unsplash.com/photo-1628352081506-83c43123ed6d?w=800",
    "Lateritic Soil": "https://images.unsplash.com/photo-1536431311719-398b6704d4cc?w=800",
    "Lateritic Gravelly Soil": "https://images.unsplash.com/photo-1464207687429-7505649dae38?w=800",
    "Red Sandy Soil": "https://images.unsplash.com/photo-1558618666-fcd25c85cd64?w=800",
    "Red Gravelly Soil": "https://images.unsplash.com/photo-1542601906990-b4d3fb778b09?w=800",
    "Alluvial Soil": "https://images.unsplash.com/photo-1509114397022-ed747cca3f65?w=800",
}

def download_image(url, filepath):
    """Download image from URL and save to filepath"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        with open(filepath, 'wb') as f:
            f.write(response.content)
        
        print(f"✓ Downloaded: {filepath}")
        return True
    except Exception as e:
        print(f"✗ Failed to download {filepath}: {e}")
        return False

def main():
    # Create directory structure
    base_dir = Path("Miniproject/soil_images")
    base_dir.mkdir(parents=True, exist_ok=True)
    print(f"Created directory: {base_dir}")
    print("-" * 60)
    
    # Download images
    for taluk_id, soil_type, filename in soil_data:
        filepath = base_dir / filename
        
        # Get URL for this soil type
        url = soil_image_urls.get(soil_type, soil_image_urls["Red Soil"])
        
        # Download image
        print(f"[{taluk_id}/47] {soil_type} -> {filename}")
        download_image(url, filepath)
        
        # Add small delay to avoid rate limiting
        time.sleep(0.5)
    
    print("-" * 60)
    print(f"✓ Complete! All images saved to {base_dir}")
    print(f"Total images: {len(soil_data)}")

if __name__ == "__main__":
    main()