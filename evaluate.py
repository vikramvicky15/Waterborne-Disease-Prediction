import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.preprocessing import label_binarize
import joblib

# ----------------------------------------------------
# CREATE GRAPHS FOLDER
# ----------------------------------------------------
os.makedirs("graphs", exist_ok=True)

# ----------------------------------------------------
# LOAD SCALER
# ----------------------------------------------------
scaler = joblib.load("neurofuzzy_scaler.pkl")

# ----------------------------------------------------
# CUSTOM FUZZY LAYER
# ----------------------------------------------------
class FuzzyLayer(tf.keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super(FuzzyLayer, self).__init__(**kwargs)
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
        return tf.reshape(gaussian, (-1, inputs.shape[1] * self.units))

    def get_config(self):
        config = super(FuzzyLayer, self).get_config()
        config.update({"units": self.units})
        return config

# ----------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------
model = tf.keras.models.load_model(
    "neurofuzzy_model_high_accuracy_fixed.keras",
    custom_objects={"FuzzyLayer": FuzzyLayer},
    compile=False
)

# ----------------------------------------------------
# LOAD DATASET
# ----------------------------------------------------
df = pd.read_csv("MODEL_DATASET.csv")

X = df.drop(["Outbreak_Risk", "Potability"], axis=1)
y = df["Outbreak_Risk"]

# Scale
X_scaled = scaler.transform(X)

# ----------------------------------------------------
# PREDICTIONS
# ----------------------------------------------------
y_pred_prob = model.predict(X_scaled)
y_pred = np.argmax(y_pred_prob, axis=1)

# ----------------------------------------------------
# 1. CONFUSION MATRIX
# ----------------------------------------------------
cm = confusion_matrix(y, y_pred)

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.savefig("graphs/confusion_matrix.png")
plt.close()

# ----------------------------------------------------
# 2. ROC CURVE (Multi-class)
# ----------------------------------------------------
y_bin = label_binarize(y, classes=[0, 1, 2])
n_classes = y_bin.shape[1]

plt.figure()

for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_bin[:, i], y_pred_prob[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"Class {i} (AUC = {roc_auc:.2f})")

plt.plot([0, 1], [0, 1], linestyle="--")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()

plt.savefig("graphs/roc_curve.png")
plt.close()

# ----------------------------------------------------
# 3. PRECISION-RECALL CURVE
# ----------------------------------------------------
plt.figure()

for i in range(n_classes):
    precision, recall, _ = precision_recall_curve(y_bin[:, i], y_pred_prob[:, i])
    plt.plot(recall, precision, label=f"Class {i}")

plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()

plt.savefig("graphs/precision_recall_curve.png")
plt.close()

print("✅ All graphs saved in 'graphs/' folder!")