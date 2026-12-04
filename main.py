from keras.models import Sequential
from keras.layers import Dense, Conv2D, Flatten, MaxPooling2D, Dropout, Activation
import matplotlib.pyplot as plt
from keras.datasets import mnist
from keras.utils import to_categorical
import cv2
import unpack_traindir as train
import unpack_testdir as test
# Convolutional Neural Network
from keras.utils import plot_model

model = Sequential()
model.add(Conv2D(32,(3,3),input_shape=(240,320,3)))
model.add(Activation("relu"))
model.add(MaxPooling2D())

model.add(Conv2D(32,(3,3)))
model.add(Activation("relu"))
model.add(MaxPooling2D())

model.add(Conv2D(64,(3,3)))
model.add(Activation("relu"))
model.add(MaxPooling2D())

model.add(Flatten())
model.add(Dense(1024))
model.add(Activation("relu"))
model.add(Dropout(0.8))
model.add(Dense(4)) # output
model.add(Activation("softmax"))
model.compile(optimizer='rmsprop', loss='categorical_crossentropy', metrics=['accuracy'])
history = model.fit(train.cell_images, train.cell_types,validation_data=(test.cell_images, test.cell_types), epochs=10)

print(history.history.keys())
# summarize history for accuracy
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('model accuracy')
plt.ylabel('accuracy')
plt.xlabel('epoch')
plt.legend(['train', 'test'], loc='upper left')
plt.show()
