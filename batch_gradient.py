import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from sklearn import preprocessing

df = pd.read_csv('house_prices.csv')

sx = preprocessing.MinMaxScaler()
sy = preprocessing.MinMaxScaler()
x_scaled = sx.fit_transform(df[['area' , 'bedrooms']])
y_scaled = sy.fit_transform(df[['price']])

def batch_gradient_descent(x , y , epoch , learnign_rate=0.01):
    total_features = x.shape[1]

    w = np.ones(total_features)
    b = 0
    total_smaple = x.shape[0]

    cost_list = []
    epoch_list = []

    for i in range(epoch):
        y_predicted = np.dot(w , x.T) + b

        w_grad = -(2/total_smaple) * (x.T.dot(y - y_predicted))
        b_grad = -(2/total_smaple) * np.sum(y - y_predicted)

        w = w - learnign_rate * w_grad
        b = b - learnign_rate * b_grad

        cost = np.mean(np.square(y - y_predicted))

        if i%10==0:
            cost_list.append(cost)
            epoch_list.append(i)

    return w , b , cost , cost_list , epoch_list

w , b , cost , cost_list , epoch_list = batch_gradient_descent(x_scaled , y_scaled.ravel() , 1000)

def predict(area , bedroom , w , b):
    x_scaled = sx.transform(pd.DataFrame([[area, bedroom]], columns=['area', 'bedrooms']))[0]

    prediction = w[0] * x_scaled[0] + w[1] * x_scaled[1] + b

    return sy.inverse_transform([[prediction]])[0][0]

price = predict(2770 , 3 , w , b)
print(price)