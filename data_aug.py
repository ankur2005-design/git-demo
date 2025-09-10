import matplotlib.pyplot as plt
import numpy as np
import cv2
import os
import PIL
import tensorflow as tf
import pathlib
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from sklearn.model_selection import train_test_split as tts


dataset_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
data = tf.keras.utils.get_file('flower_photos' , origin=dataset_url , cache_dir='.' , untar=True)

data = pathlib.Path(data)
count = len(list(data.glob("*/*.jpg")))

roses = list(data.glob('roses\*.jpg'))

flower_img_dict = {
    'roses': list(data.glob('roses/*')),
    'daisy': list(data.glob('daisy/*')),
    'dandelion': list(data.glob('dandelion/*')),
    'sunflowers': list(data.glob('sunflowers/*')),
    'tulips': list(data.glob('tulips/*')),
}
flowers_labels_dict = {
    'roses': 0,
    'daisy': 1,
    'dandelion': 2,
    'sunflowers': 3,
    'tulips': 4
}
x , y = [] , []
for flower , img in flower_img_dict.items():
    for image in img:
        img = cv2.imread(str(image))
        resize = cv2.resize(img , (180,180))
        x.append(resize)
        y.append(flowers_labels_dict[flower]) 

x = np.array(x)
y = np.array(y)

x_train , x_test , y_train , y_test = tts(x , y , test_size=0.2 , random_state=42)
x_train_scaled = x_train/255
x_test_scaled = x_test/255

data_augmentation = keras.Sequential([
    layers.experimental.preprocessing.RandomFlip("horizontal", input_shape=(180, 180, 3)),
    layers.experimental.preprocessing.RandomRotation(0.1),
    layers.experimental.preprocessing.RandomZoom(0.1)
])

model = Sequential([
  #augmentation
  data_augmentation,

  #convolution
  layers.Conv2D(16, 3, padding='same', activation='relu'),
  layers.MaxPooling2D(),
  layers.Conv2D(32, 3, padding='same', activation='relu'),
  layers.MaxPooling2D(),
  layers.Conv2D(64, 3, padding='same', activation='relu'),
  layers.MaxPooling2D(),

  #regularization
  layers.Dropout(0.2),

  #neural network
  layers.Flatten(),
  layers.Dense(128, activation='relu'),
  layers.Dense(5)
])

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)
              
model.fit(x_train_scaled, y_train, epochs=5)

prediction = model.predict(x_test_scaled)

pred = np.argmax(prediction[1])

for name , value in flowers_labels_dict.items():
    if value == pred:
        print(name)

for name_1 , val in flowers_labels_dict.items():
   if val == y_test[1]:
       print(name_1)