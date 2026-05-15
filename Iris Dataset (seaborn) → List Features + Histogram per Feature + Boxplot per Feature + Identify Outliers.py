# Import required libraries 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 

df = sns.load_dataset('iris') 
print("First 5 Rows:") 
print(df.head()) 

print("\nFeatures and Data Types:") 
print(df.dtypes) 

df.hist(figsize=(10,8)) 
plt.suptitle("Histogram of Iris Dataset Features") 
plt.show() 

plt.figure(figsize=(10,6)) 
sns.boxplot(data=df) 
plt.title("Boxplot of Iris Dataset Features") 
plt.show() 

print("\nInference:") 
print("1. Sepal length and petal length are numeric features.") 
print("2. Species is nominal categorical feature.") 
print("3. Petal width has some outliers.") 
print("4. Setosa species has smaller petal values than others.") 