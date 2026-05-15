# Import required libraries 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.datasets import fetch_openml 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression 
from sklearn.metrics import mean_squared_error, r2_score 
# Load Boston Housing Dataset 
boston = fetch_openml(name='boston', version=1, as_frame=True) 

df = boston.frame 
print("First 5 Rows:") 
print(df.head()) 

print("\nMissing Values:") 
print(df.isnull().sum()) 

x = df.drop('MEDV', axis=1) 
y = df['MEDV'] 

xtrain, xtest, ytrain, ytest = train_test_split( 
x, y, test_size=0.2, random_state=0 
) 

model = LinearRegression() 
model.fit(xtrain, ytrain) 

ytrain_pred = model.predict(xtrain) 
ytest_pred = model.predict(xtest) 

print("\nTraining MSE:") 
print(mean_squared_error(ytrain, ytrain_pred)) 
print("\nTesting MSE:") 
print(mean_squared_error(ytest, ytest_pred)) 
print("\nR2 Score:") 
print(r2_score(ytest, ytest_pred)) 

plt.scatter(ytest, ytest_pred) 
plt.xlabel("True Values") 
plt.ylabel("Predicted Values") 
plt.title("True Value vs Predicted Value") 
plt.show()