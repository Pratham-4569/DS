# Import required libraries 
import seaborn as sns 
import matplotlib.pyplot as plt 

df = sns.load_dataset('titanic') 
print("First 5 Rows:") 
print(df.head()) 

sns.boxplot(x='sex', y='age', hue='survived', data=df) 
plt.title("Age Distribution by Gender with Survival Status") 
plt.xlabel("Gender") 
plt.ylabel("Age") 
plt.show() 