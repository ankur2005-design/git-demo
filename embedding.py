import numpy as np
from tensorflow.keras.preprocessing.text import one_hot
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Embedding

reviews = ['nice food',
        'amazing restaurant',
        'too good',
        'just loved it!',
        'will go again',
        'horrible food',
        'never go there',
        'poor service',
        'poor quality',
        'needs improvement']

sentiment = np.array([1,1,1,1,1,0,0,0,0,0])

vocab_size = 30
encoded_review = [one_hot(d , vocab_size) for d in reviews]

max_length = 3
padrev = pad_sequences(encoded_review , maxlen = max_length , padding = 'post')

embedded_vector_size = 4
model = Sequential()
model.add(Embedding(vocab_size , embedded_vector_size , input_length = max_length , name = 'embedding'))
model.add(Flatten())
model.add(Dense(1 , activation = 'sigmoid'))

model.compile(
    optimizer = 'adam',
    loss = 'binary_crossentropy',
    metrics = ['accuracy']
)
x = padrev
y = sentiment

model.fit(x , y , epochs=50 , verbose=0)

loss , accuarcy = model.evaluate(x , y)
print(accuarcy)
weights = model.get_layer("embedding").get_weights()[0]
print(weights[11])