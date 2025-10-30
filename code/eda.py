import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

os.makedirs("../results", exist_ok=True)

df = pd.read_csv("../data/uber_trip_data.csv")

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

sns.histplot(df['fare_amount'], kde=True)
plt.title("Fare Distribution")
plt.savefig("../results/fare_histogram.png")
plt.clf()

sns.scatterplot(x="trip_distance", y="fare_amount", data=df)
plt.title("Trip Distance vs Fare Amount")
plt.savefig("../results/distance_vs_fare.png")
plt.clf()

sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("../results/correlation_heatmap.png")
plt.clf()

print("\n✅ EDA Graphs saved in 'results/' folder")
