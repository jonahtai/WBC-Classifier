test_dir = 'dataset2-master/dataset2-master/images/TEST'
import cv2
import matplotlib.pyplot as plt
import os
import numpy as np
from keras.utils import to_categorical
cell_types = []
cell_image_paths = []
cell_images = []
for i in os.listdir(test_dir):
    for image_filename in os.listdir(test_dir + '/' + i):
        cell_types.append(i) # type of cell
        cell_image_paths.append(test_dir + '/' + i + '/' + image_filename) # path to image of cell
# cell types to integers
# EOSINOPHIL -> 0
# LYMPHOCYTE -> 1
# MONOCYTE -> 2
# NEUTROPHIL -> 3
for i in range(len(cell_types)):
    if cell_types[i] == 'EOSINOPHIL':
        cell_types[i] = 0
    if cell_types[i] == 'LYMPHOCYTE':
        cell_types[i] = 1
    if cell_types[i] == 'MONOCYTE':
        cell_types[i] = 2
    if cell_types[i] == 'NEUTROPHIL':
        cell_types[i] = 3
cell_types = to_categorical(cell_types)
# unpacking image and saving it to a list
for i in range (len(cell_image_paths)):
    read_image = cv2.imread(cell_image_paths[i], 1)
    cell_images.append(read_image)
cell_images = np.array(cell_images)
cell_images = cell_images.reshape(2487, 240,320,3)
plt.imshow(cell_images[1])
print(cell_image_paths[1])
print(cell_images.shape)
print(cell_types[1])
print(len(cell_images))