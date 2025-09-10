import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from sklearn.model_selection import train_test_split

df = pd.read_csv("insurance_data.csv")

x_train , x_test , y_train , y_test = train_test_split(df[['age' , 'affordability']] , df.have_insurance , test_size=0.2 , random_state=42)

x_train_scaled = x_train.copy() 
x_train_scaled['age'] = x_train_scaled['age']/100

x_test_scaled = x_test.copy() 
x_test_scaled['age'] = x_test_scaled['age']/100

model = keras.Sequential([
    keras.layers.Dense(1 , input_shape=(2,) , activation='sigmoid' , kernel_initializer='ones' , bias_initializer='zeros')
])
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.fit(x_train_scaled , y_train , epochs=2)

model.evaluate(x_test_scaled , y_test)