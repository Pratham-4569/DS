import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("Academic_Performance.csv")

df.loc[0,'Math_Score'] = 90
df.loc[1,'Math_Score'] = 40
print(df.head())

print("\n Missing Values : ")
print(df.isnull().sum())

df['Math_Score'] = df['Math_Score'].fillna(df['Math_Score'].mean())
df['Reading_Score'] = df['Reading_Score'].fillna(df['Reading_Score'].mean())
df['Writing_Score'] = df['Writing_Score'].fillna(df['Writing_Score'].mean())

print("\n After Filling Missing Values : ")
print(df.isnull().sum())

df_before = df.copy()
Q1 = df['Math_Score'].quantile(0.25)
Q3 = df['Math_Score'].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df_after = df[(df['Math_Score'] >= lower) & (df['Math_Score'] <= upper)]

print("\n After Removing Outliers : ")
print(df_after)

fig, axes = plt.subplots(1, 2, figsize = (10,5))
axes[0].boxplot(df_before['Math_Score'])
axes[0].set_title("Before Removing Outliers : ")

axes[1].boxplot(df_after['Math_Score'])
axes[1].set_title("After Removing Outliers : ")

plt.show()

df = df_after.copy()
df['Duration'] = 2026 - df['Club_Join_Date']
print(df)

fig, axes = plt.subplots(1, 2, figsize = (10,5))
axes[0].hist(df['Placement_Score'])
axes[0].set_title("Before Log Transformation : ")

df['Log_Placement_Score'] = np.log10(df['Placement_Score'])

axes[1].hist(df['Log_Placement_Score'])
axes[1].set_title("After Log Transformatiom : ")

plt.show()
