import pandas as pd

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Shape:", df.shape)
print("\nInfo:")
print(df.info())

print("\nChurn distribution:")
print(df["Churn"].value_counts())