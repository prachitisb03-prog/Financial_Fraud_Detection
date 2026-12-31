import pandas as pd
import matplotlib.pyplot as plt

# Load comparison results
df = pd.read_csv("fair_model_comparison_results.csv")

# Select evaluation metrics
metrics = df.iloc[:3]

# Plot comparison
metrics.plot(
    x="Metric",
    y=["Model A", "Model B"],
    kind="bar",
    figsize=(9, 6)
)

plt.title("Fair Model A vs Model B Comparison")
plt.ylabel("Score")
plt.xlabel("Evaluation Metric")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("fair_model_comparison_chart.png", dpi=150)
print("Comparison chart saved successfully!")
plt.show()