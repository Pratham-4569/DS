# Import required libraries 
import pandas as pd 
import numpy as np 

df = pd.read_csv("Iris.csv") 
print("First 5 Rows:") 
print(df.head()) 

grouped = df.groupby('Species')['SepalLengthCm'] 

print("\nMean:") 
print(grouped.mean()) 

print("\nMedian:") 
print(grouped.median()) 

print("\nMinimum:") 
print(grouped.min()) 

print("\nMaximum:") 
print(grouped.max()) 

print("\nStandard Deviation:") 
print(grouped.std()) 

print("\nList of SepalLengthCm for each Species:") 
for name, group in df.groupby('Species'): 
    print(name, ":", list(group['SepalLengthCm'])) 

print("\nStatistics for Iris-setosa:") 
print(df[df['Species'] == 'Iris-setosa'].describe()) 

print("\nStatistics for Iris-versicolor:") 
print(df[df['Species'] == 'Iris-versicolor'].describe()) 

print("\nStatistics for Iris-virginica:") 
print(df[df['Species'] == 'Iris-virginica'].describe()) 