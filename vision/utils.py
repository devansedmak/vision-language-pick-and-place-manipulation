from PIL import Image
import numpy as np

def save_image(rgb_array, path):
    img = Image.fromarray(np.uint8(rgb_array))
    img.save(path)