import numpy as np
import pandas as pd
import tensorflow as tf
import keras
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler , StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

scalar1 = MinMaxScaler()
scalar2 = StandardScaler()

df = pd.read_csv('bank_churn.csv')

df.drop(columns=['RowNumber' , 'CustomerId' , 'Surname'] , inplace=True)

col_to_scale = ['CreditScore' , 'Balance' , 'EstimatedSalary']
df[col_to_scale] = scalar1.fit_transform(df[col_to_scale])

df['Age'] = scalar2.fit_transform(df[['Age']])
df['Tenure'] = df['Tenure']/10

df['Gender'] = df['Gender'].map({'Female': 1, 'Male': 0})
data = pd.get_dummies(data=df , columns=['Geography'])

x = data.drop(columns=['Exited'])
y = data['Exited']
x_train , x_test , y_train , y_test = train_test_split(x,y, test_size=0.2 , random_state=42)

model = keras.Sequential([
    keras.layers.Dense(9 , input_shape = (12,) , activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

model.fit(x_train , y_train , epochs=100)

pred = model.predict(x_test)

y_pred = []
for i in pred:
    if i>=0.5:
        y_pred.append('Exited')
    else:
        y_pred.append('Not Exited')

y_new = []
for j in y_test:
    if j == 1:
        y_new.append('Exited')
    else:
        if j == 0:
            y_new.append('Not Exited')

print(y_new[90:100])
print(y_pred[90:100])