import pandas as pd

df = pd.read_csv("final_dataset.csv")
arid = {"Burkina Faso", "Chad", "Mali", "Niger", "Senegal", "Sudan"}
highland = {"Ethiopia", "Kenya", "Tanzania", "Uganda"}

df["regime"] = df["country"].apply(
    lambda c: "Arid / Sahelian" if c in arid else ("Transitional / Highland" if c in highland else "Tropical / Humid")
)

summary = df.groupby("regime")[["temperature", "precipitation", "humidity", "incidence"]].agg(["mean", "std"]).round(1)
print(summary)