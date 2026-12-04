
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report

# 1. Load prediction results
df = pd.read_csv("outputs/deberta_v3_base_fold0/dev_pred_std.csv")

# 2. Check columns
print("Columns:", df.columns.tolist())

# Update these names to match your CSV
y_true = df["label"]
y_pred = df["prediction"]

# 3. Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.show()

# 4. Classification Report
print("\nClassification Report:")
print(classification_report(y_true, y_pred))

# 5. Find incorrect predictions
errors = df[y_true != y_pred]

print(f"\nTotal predictions: {len(df)}")
print(f"Incorrect predictions: {len(errors)}")

errors.to_csv("outputs/error_cases.csv", index=False)

print("\nError analysis completed!")

