from PIL import Image
import numpy as np
import math
import config

def save_image(rgb_array, path):
    img = Image.fromarray(np.uint8(rgb_array))
    img.save(path)

# workspace_size = 2 * CAMERA_HEIGHT * tan(CAMERA_FOV/2)
_WORKSPACE_SIZE = 2 * config.CAMERA_HEIGHT * math.tan(math.radians(config.CAMERA_FOV / 2))

def pixel_to_world(cx, cy, image_size=224, workspace_size=_WORKSPACE_SIZE):
    """
    Convert pixel (cx, cy) to world (x, y) for a top-down camera.
    workspace_size = 2 * CAMERA_HEIGHT * tan(CAMERA_FOV / 2)
    """
    scale = workspace_size / image_size
    offset = image_size / 2
    x = (cx - offset) * scale
    y = -(cy - offset) * scale
    return x, y