import numpy as np
import cv2
import PIL.Image as Image
import os
import pathlib
import matplotlib.pylab as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
import tensorflow_hub as hub
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential

IMAGE_SHAPE = (224, 224)

dataset_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
data = tf.keras.utils.get_file('flower_photos' , origin=dataset_url , cache_dir='.' , untar=True)

data = pathlib.Path(data)
img_list = list(data.glob('*/*.jpg'))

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
    'tulips': 4,
}

x , y = [] , []
for flower , img in flower_img_dict.items():
    for images in img:
        image = cv2.imread(str(images))
        resize = cv2.resize(image , IMAGE_SHAPE)
        x.append(resize)
        y.append(flowers_labels_dict[flower])

x = np.array(x)
y = np.array(y)

x_train , x_test , y_train , y_test = train_test_split(x , y , test_size=0.2 , random_state=42)

x_train = x_train/255
x_test = x_test/255
plt.imshow(x_test[1])
plt.show()

feature_extractor_model = "https://tfhub.dev/google/tf2-preview/mobilenet_v2/feature_vector/4"

new_model_without_top_layer = hub.KerasLayer(
    feature_extractor_model , input_shape = (224 , 224 , 3) , trainable=False
)

model = tf.keras.Sequential([
    new_model_without_top_layer,
    tf.keras.layers.Dense(5)
])
model.compile(
    optimizer="adam",
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)
model.fit(x_train , y_train , epochs=1)

pred = model.predict(x_test[1][np.newaxis,...])

print(y_test[1])
print(np.argmax(pred))