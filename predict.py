import pandas as pd
import joblib
import tensorflow as tf
import os
from tensorflow.keras.saving import register_keras_serializable
import platform
import subprocess

# -----------------------------
# 1️⃣ Define FuzzyLayer (must match training)
# -----------------------------
@register_keras_serializable()
class FuzzyLayer(tf.keras.layers.Layer):
    def __init__(self, units):
        super(FuzzyLayer, self).__init__()
        self.units = units

    def build(self, input_shape):
        self.centers = self.add_weight(
            name="centers",
            shape=(input_shape[-1], self.units),
            initializer="random_normal",
            trainable=True
        )
        self.sigmas = self.add_weight(
            name="sigmas",
            shape=(input_shape[-1], self.units),
            initializer="ones",
            trainable=True
        )

    def call(self, inputs):
        expanded_inputs = tf.expand_dims(inputs, -1)
        diff = expanded_inputs - self.centers
        gaussian = tf.exp(-tf.square(diff) / (2 * tf.square(self.sigmas) + 1e-8))
        return tf.reduce_mean(gaussian, axis=1)

# -----------------------------
# 2️⃣ Load model and scaler
# -----------------------------
model = tf.keras.models.load_model(
    "neurofuzzy_model_high_accuracy_fixed.keras",
    custom_objects={"FuzzyLayer": FuzzyLayer}
)
scaler = joblib.load("neurofuzzy_scaler.pkl")

# -----------------------------
# 3️⃣ Load CSV
# -----------------------------
csv_file = "MODEL_DATASET.csv"
data = pd.read_csv(csv_file)
feature_cols = [col for col in data.columns if col not in ["Outbreak_Risk", "Potability"]]

print(f"CSV loaded with {len(data)} rows and {len(feature_cols)} features.")

# -----------------------------
# 4️⃣ Open CSV in Excel automatically
# -----------------------------
print("\nOpening CSV in Excel. Please check and select the row you want to predict...")
if platform.system() == "Windows":
    os.startfile(csv_file)
elif platform.system() == "Darwin":  # MacOS
    subprocess.call(["open", csv_file])
else:  # Linux
    subprocess.call(["xdg-open", csv_file])

# -----------------------------
# 5️⃣ Ask user for selected row number
# -----------------------------
row_num = int(input(f"\nAfter checking Excel, enter the row number to predict (0 to {len(data)-1}): "))
if row_num < 0 or row_num >= len(data):
    raise ValueError("Row number out of range!")

row_data = data[feature_cols].iloc[[row_num]]
print("\nSelected Row Data (features):")
print(row_data)

# -----------------------------
# 6️⃣ Scale and predict
# -----------------------------
row_scaled = scaler.transform(row_data)
pred_probs = model.predict(row_scaled)
pred_class = pred_probs.argmax(axis=1)[0]

label_map = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}
print(f"\n✅ Predicted Waterborne Disease Risk for selected row: {label_map[pred_class]}")