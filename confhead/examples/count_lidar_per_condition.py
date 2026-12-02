# task1_count_lidar_pixels.py
import pandas as pd

df = pd.read_csv("confhead/results/flip_baseline_v2/flip_baseline.csv")

# Group by condition
summary = df.groupby("condition").agg(
    n_images=("key", "count"),
    total_labeled_cells=("n_labeled", "sum"),
    total_wrong_cells=("n_wrong", "sum"),
).reset_index()

summary["avg_labeled_per_image"] = (
    summary["total_labeled_cells"] / summary["n_images"]
).round(1)

# Add totals row
totals = summary.sum(numeric_only=True)
totals["condition"] = "TOTAL"
totals["avg_labeled_per_image"] = round(
    totals["total_labeled_cells"] / totals["n_images"], 1
)
summary = pd.concat([summary, totals.to_frame().T], ignore_index=True)

print(summary.to_string(index=False))
summary.to_csv("confhead/results/lidar_pixels_per_condition.csv", index=False)
print("\nSaved to confhead/results/lidar_pixels_per_condition.csv")