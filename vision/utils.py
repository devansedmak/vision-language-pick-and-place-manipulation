from PIL import Image
import numpy as np
import config 

def save_image(rgb_array, path):
    img = Image.fromarray(np.uint8(rgb_array))
    img.save(path)

def pixel_to_world(cx, cy, image_size=224, workspace_size=0.575):
    """
    Convert pixel (cx, cy) to world coordinates (x, y) assuming top-down view.
    
    Args:
        cx, cy: Center pixel coordinates from ViLD
        image_size: Width and height of the image in pixels (assumes square)
        workspace_size: Physical size (width/height in meters) the image represents

    Returns:
        (x, y) in world coordinates in meters
    """
    scale = workspace_size / image_size
    offset = image_size / 2

    x = (cx - offset) * scale  # adjust x
    y = -(cy - offset) * scale # adjust y and invert
    
    return x, y