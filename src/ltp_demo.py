import numpy as np
import pandas as pd

# Simulated LTP data (% baseline)
# Each row represents one mouse, not one time point.
data = {
    "mouse_id": ["M1", "M2", "M3", "M4", "M5", "M6"],
    "group": ["Control"] * 3 + ["Treatment"] * 3,
    "ltp_120min": [145, 152, 148, 168, 175, 171]
}

df = pd.DataFrame(data)

print("=== LTP Dataset ===")
print(df)

print("\n=== Group Summary ===")
summary = df.groupby("group")["ltp_120min"].agg(
    ["mean", "std", "count"]
)

print(summary.round(2))

control = df[df["group"] == "Control"]["ltp_120min"]
treatment = df[df["group"] == "Treatment"]["ltp_120min"]

difference = np.mean(treatment) - np.mean(control)

print(f"\nMean difference: {difference:.2f} percentage points")
