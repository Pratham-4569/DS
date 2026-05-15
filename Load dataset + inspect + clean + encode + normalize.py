# Import required libraries 
import pandas as pd 
from sklearn.preprocessing import MinMaxScaler, LabelEncoder 
 
df = pd.read_csv("Iris.csv") 

print("first 5 rows : ") 
print(df.head()) 

print("\nMissing Values:") 
print(df.isnull().sum()) 

print("\nstatisics:") 
print(df.describe()) 

print("\n Dimension of Dataset: ") 
print(df.shape) 

print("\n Type of Data : ") 
print(df.dtypes) 

df['PetalLengthCm'] = df['PetalLengthCm'].astype(int) 
print("\n After Data Formatting : ") 
print(df.dtypes) 

scaler = MinMaxScaler() 
df[['SepalLengthCm']] = scaler.fit_transform(df[['SepalLengthCm']]) 
print("\n After Normalization : ") 
print(df[['SepalLengthCm']].head()) 

encoder = LabelEncoder() 
df['Species'] = encoder.fit_transform(df['Species']) 
print("\n After Label Encoding : ") 
print(df['Species'].head()) 