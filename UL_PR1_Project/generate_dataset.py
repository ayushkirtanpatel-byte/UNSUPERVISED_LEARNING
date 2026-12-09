import numpy as np, pandas as pd

rng = np.random.default_rng(42)

# (size, income mean, income sd, spend mean, spend sd, age mean, age sd)
segments = [
    (81, 55, 7.5, 50, 8.0, 43, 12),   # average income, average spend
    (23, 25, 8.0, 20, 9.0, 45, 12),   # low income, low spend
    (22, 25, 8.0, 79, 9.0, 25, 5),    # low income, high spend
    (35, 88, 12.0, 17, 9.0, 41, 10),  # high income, low spend
    (39, 87, 12.0, 82, 8.0, 32, 6),   # high income, high spend
]
rows = []
for n, im, isd, sm, ssd, am, asd in segments:
    inc = np.clip(rng.normal(im, isd, n).round(), 15, 137)
    spd = np.clip(rng.normal(sm, ssd, n).round(), 1, 99)
    age = np.clip(rng.normal(am, asd, n).round(), 18, 70)
    rows.append(pd.DataFrame({"Age": age, "Annual Income (k$)": inc, "Spending Score (1-100)": spd}))
df = pd.concat(rows, ignore_index=True)

# pin the documented ranges (age 18-70, income 15-137, score 1-99)
df.loc[df["Age"].idxmin(), "Age"] = 18
df.loc[df["Age"].idxmax(), "Age"] = 70
df.loc[df["Annual Income (k$)"].idxmin(), "Annual Income (k$)"] = 15
df.loc[df["Annual Income (k$)"].idxmax(), "Annual Income (k$)"] = 137

df["Gender"] = np.where(rng.random(len(df)) < 0.56, "Female", "Male")
df = df.sample(frac=1, random_state=7).reset_index(drop=True)
df.insert(0, "CustomerID", np.arange(1, len(df) + 1))
df = df[["CustomerID", "Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"]].astype(
    {"Age": int, "Annual Income (k$)": int, "Spending Score (1-100)": int})
df.to_csv("Mall_Customers.csv", index=False)
print(df.shape, df.isna().sum().sum(), df.duplicated().sum())
print(df.describe().round(1))
print(df.Gender.value_counts())
