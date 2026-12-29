import pandas as pd
import matplotlib.pyplot as plt

# Model performance metrics
metrics = ["Precision", "Recall", "F1 Score"]

baseline = [0.99, 0.58, 0.73]
model_b = [0.91, 0.60, 0.72]

# Create comparison chart
x = range(len(metrics))

plt.figure(figsize=(8, 5))

plt.bar(x, baseline, width=0.35, label="Baseline Model")
plt.bar([i + 0.35 for i in x], model_b, width=0.35,
        label="Model B - Graph Features")

plt.xticks([i + 0.175 for i in x], metrics)

plt.ylabel("Score")
plt.title("Baseline vs Graph-Based Model B")
plt.ylim(0, 1)

plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig("model_comparison_chart.png", dpi=300)

plt.show()

print("Comparison chart saved successfully!")