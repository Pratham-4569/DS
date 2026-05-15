
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 

df = sns.load_dataset('titanic') 
print("First 5 Rows:") 
print(df.head()) 


sns.countplot(x='sex', data=df) 
plt.title("Count of Male and Female Passengers") 
plt.show() 

sns.barplot(x='sex', y='age', data=df) 
plt.title("Average Age of Male and Female") 
plt.show() 

sns.boxplot(x='sex', y='age', data=df) 
plt.title("Age Distribution by Gender") 
plt.show() 

corr = df.corr(numeric_only=True) 
sns.heatmap(corr, annot=True) 
plt.title("Correlation Heatmap") 
plt.show() 

sns.histplot(df['fare'], bins=10, kde=False) 
plt.title("Distribution of Fare") 
plt.xlabel("Fare") 
plt.ylabel("Count") 
plt.show() 
 