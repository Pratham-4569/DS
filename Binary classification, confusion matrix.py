# Import required libraries 
import pandas as pd 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score 
 
df = pd.read_csv("Social_Network_Ads.csv") 
print("First 5 Rows:") 
print(df.head()) 

x = df[['Age', 'EstimatedSalary']] 
y = df['Purchased'] 

xtrain, xtest, ytrain, ytest = train_test_split( 
x, y, test_size=0.25, random_state=0 
) 

sc = StandardScaler() 
xtrain = sc.fit_transform(xtrain) 
xtest = sc.transform(xtest) 

model = LogisticRegression() 
model.fit(xtrain, ytrain) 
 
y_pred = model.predict(xtest) 

cm = confusion_matrix(ytest, y_pred) 
print("\nConfusion Matrix:") 
print(cm) 

TN = cm[0][0] 
FP = cm[0][1] 
FN = cm[1][0] 
TP = cm[1][1] 
print("\nTrue Positive:", TP) 
print("False Positive:", FP) 
print("True Negative:", TN) 
print("False Negative:", FN) 

accuracy = accuracy_score(ytest, y_pred) 
error_rate = 1 - accuracy 
precision = precision_score(ytest, y_pred) 
recall = recall_score(ytest, y_pred) 
print("\nAccuracy:", accuracy) 
print("Error Rate:", error_rate) 
print("Precision:", precision) 
print("Recall:", recall) 