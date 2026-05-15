# Import required libraries 
import pandas as pd 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import LabelEncoder 
from sklearn.naive_bayes import GaussianNB 
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score 

df = pd.read_csv("Iris.csv") 
print("First 5 Rows:") 
print(df.head()) 

x = df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']] 
y = df['Species'] 

le = LabelEncoder() 
y = le.fit_transform(y) 

xtrain, xtest, ytrain, ytest = train_test_split( 
x, y, test_size=0.25, random_state=0 
) 

model = GaussianNB() 
model.fit(xtrain, ytrain) 

y_pred = model.predict(xtest) 
 
cm = confusion_matrix(ytest, y_pred) 
print("\nConfusion Matrix:") 
print(cm) 

accuracy = accuracy_score(ytest, y_pred) 
error_rate = 1 - accuracy 
precision = precision_score(ytest, y_pred, average='micro') 
recall = recall_score(ytest, y_pred, average='micro') 
print("\nAccuracy:", accuracy) 
print("Error Rate:", error_rate) 
print("Precision:", precision) 
print("Recall:", recall)