import pandas as pd

df = pd.read_csv("questions.csv")

print(df.head(5))

print(f"\nsum of recorde {len(df)}")

duplicate_counts = df['is_duplicate'].value_counts()
print(f"is_duplicate = 1: {duplicate_counts.get(1, 0)}")
print(f"is not_duplicate = 0: {duplicate_counts.get(0, 0)}")

