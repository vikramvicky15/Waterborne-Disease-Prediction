import pandas as pd

# Load your original dataset
df = pd.read_csv("MODEL_DATASET.csv")

# Remove target columns
test_df = df.drop(["Outbreak_Risk", "Potability"], axis=1)



# Save as test.csv
test_df.to_csv("test.csv", index=False)

print("✅ test.csv created successfully!")