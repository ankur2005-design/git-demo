import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
import keras
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

(x_train , y_train) , (x_test , y_test) = keras.datasets.mnist.load_data()

x_train_flattened = x_train.reshape(len(x_train) , 28*28)
x_test_flattened =x_test.reshape(len(x_test) , 28*28)

