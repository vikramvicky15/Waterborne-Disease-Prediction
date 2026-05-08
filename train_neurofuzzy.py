# =====================================
# train_neurofuzzy_high_accuracy_fixed.py
# Neuro-Fuzzy Prediction for Waterborne Diseases
# =====================================

import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import joblib

from tensorflow.keras.layers import Layer, Dense, Dropout, Input, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# =====================================
# 1️⃣ LOAD DATA
# =====================================

data = pd.read_csv("MODEL_DATASET.csv")
print("Dataset Shape:", data.shape)

# =====================================
# 2️⃣ FEATURES & TARGET
# =====================================

X = data.drop(["Outbreak_Risk", "Potability"], axis=1)
y = data["Outbreak_Risk"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# =====================================
# 3️⃣ TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =====================================
# 4️⃣ SCALING
# =====================================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "neurofuzzy_scaler.pkl")
print("✅ Scaler Saved")

# =====================================
# 5️⃣ ENHANCED FUZZY LAYER
# =====================================

class FuzzyLayer(Layer):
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
        expanded_inputs = tf.expand_dims(inputs, -1)  # (batch, features, 1)
        diff = expanded_inputs - self.centers
        gaussian = tf.exp(-tf.square(diff) / (2 * tf.square(self.sigmas) + 1e-8))
        return tf.reshape(gaussian, (-1, inputs.shape[1] * self.units))

# =====================================
# 6️⃣ BUILD IMPROVED MODEL
# =====================================

inputs = Input(shape=(X_train.shape[1],))
fuzzy = FuzzyLayer(units=32)(inputs)

dense1 = Dense(256, activation="relu")(fuzzy)
bn1 = BatchNormalization()(dense1)
drop1 = Dropout(0.4)(bn1)

dense2 = Dense(128, activation="relu")(drop1)
bn2 = BatchNormalization()(dense2)
drop2 = Dropout(0.3)(bn2)

dense3 = Dense(64, activation="relu")(drop2)
drop3 = Dropout(0.2)(dense3)

outputs = Dense(len(np.unique(y)), activation="softmax")(drop3)

model = Model(inputs=inputs, outputs=outputs)

# =====================================
# 7️⃣ COMPILE WITH FIXED LEARNING RATE
# =====================================

optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

model.compile(
    optimizer=optimizer,
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# 8️⃣ CLASS WEIGHTS
# =====================================

classes = np.unique(y_train)
class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weights = dict(zip(classes, class_weights))
print("Class Weights:", class_weights)

# =====================================
# 9️⃣ TRAINING WITH EARLY STOP & LR REDUCE
# =====================================

early_stop = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6)

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=60,
    batch_size=32,
    class_weight=class_weights,
    callbacks=[early_stop, reduce_lr]
)

# =====================================
# 🔟 EVALUATION
# =====================================

loss, accuracy = model.evaluate(X_test, y_test)
print("\n✅ Test Accuracy:", accuracy)

y_pred = np.argmax(model.predict(X_test), axis=1)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# =====================================
# 1️⃣1️⃣ SAVE MODEL
# =====================================

model.save("neurofuzzy_model_high_accuracy_fixed.keras")
print("✅ Final Neuro-Fuzzy Model Saved!")

# =====================================
# 1️⃣2️⃣ TRAINING GRAPHS
# =====================================

plt.figure()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Model Accuracy")
plt.ylabel("Accuracy")
plt.xlabel("Epoch")
plt.legend(["Train", "Validation"])
plt.show()

plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Model Loss")
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.legend(["Train", "Validation"])
plt.show()