from detector import Detector
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../vision")))
from utils import pixel_to_world

detector = Detector()

image_path = "scene.png"
queries = ["blue block", "red block", "green block"]
print("Running GroundingDINO")
detections = detector.infer(image_path, queries)
print(detections)

image = Image.open(image_path).convert("RGB")
draw = ImageDraw.Draw(image)

for i, det in enumerate(detections, start=1):
    phrase = det['phrase']
    cx, cy = det['center']
    radius = 2
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill='white')
    draw.text((cx + 5, cy - 10), str(i), fill='black')
    print(f"Detection {i}: {phrase} at center ({cx}, {cy})")
    pick_x, pick_y = pixel_to_world(cx, cy)
    print(f"Pick position: {pick_x}, {pick_y}")

plt.imshow(image)
plt.axis('off')
plt.title("GroundingDINO Detections")
plt.show()
