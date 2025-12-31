from tensorflow.keras.models import load_model

model = load_model(r"D:\Mini Project\TerraScan\backend\soil_cnn_model.h5")
model.summary()
