from simulation.simulator import connect_gui, load_plane, step_simulation
from simulation.robot import load_franka
from simulation.objects import spawn_cube, generate_grid_positions, spawn_bowl, spawn_ball
from vision.camera import capture_topdown_image
from vision.utils import save_image
from simulation.robot import FrankaPickPlace
import pybullet as p
from model.vild import ViLDDetector
from PIL import Image, ImageDraw
from vision.utils import pixel_to_world
import config
from inference import extract_queries_from_instruction
from bert.utils import apply_relation_offset
import random
import numpy as np
import math

def truncate(number, digits=2):
    multiplier = 10 ** digits
    return math.trunc(number * multiplier) / multiplier

def main():
    connect_gui()
    load_plane()
    
    robot_id = load_franka(base_position=config.BASE_POSITION)
    pick_place = FrankaPickPlace(robot_id)

    grid_positions = generate_grid_positions()
    objects = []

    colors = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    shuffled_positions = random.sample(grid_positions, len(grid_positions))  # Shuffle all positions
    shuffled_positions = [(0, 0), (0.1, 0), (0, 0.1), (-0.1, 0.1)]
    for i in range(min(3, len(shuffled_positions))):  # Don't exceed available positions
        pos = shuffled_positions[i]
        col = colors[i % len(colors)]
        obj_id = spawn_cube(position=pos, color=col)
        objects.append(obj_id)
    
    # Add a bowl and a ball  
    #bowl_id = spawn_bowl()  # Yellow bowl
    ball_id = spawn_ball(position=shuffled_positions[3], color=(0.5, 0, 0.5))  # Purple ball
    
    #objects.append(bowl_id)
    #objects.append(ball_id)

    step_simulation(2.0)  # Let objects settle

    # Take image
    img = capture_topdown_image()
    save_image(img, "scene.png")

    detector = ViLDDetector()

    image_path = "scene.png"
    #queries = ["blue block", "red block"]
    
    #instruction = "Take the red block and place it on top of the blue block"
    #instruction = "Place the purple ball on top of the green cube"

    instruction = input("Enter your instruction: ")
    obj, rel, tgt = extract_queries_from_instruction(instruction)
    print("Object:", obj)
    print("Relation:", rel)
    print("Target:", tgt)
    queries = [obj, tgt]
    
    print(f"Running GroundingDINO")
    #detections = detector.infer(image_path, queries)

    #queries = ["blue block", "red block"]
    detections = []

    for query in queries:
        result = detector.infer(image_path, [query])  # Send single query
        if len(result) == 0:
            print(f"[WARNING] No detection found for query: {query}")
            detections.append(None)
        else:
            print(f"[INFO] Detection for '{query}' -> {result[0]}")
            detections.append(result[0])  # Only take the first detection

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    # Ensure detections match the original query order
    for det, query in zip(detections, queries):
        phrase = det['phrase']
        cx, cy = det['center']

        radius = 2
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill='white')
        draw.text((cx + 5, cy - 10), phrase, fill='black')
        print(f"Detection: {phrase} at center ({truncate(cx)}, {truncate(cy)})")
        
        pick_x, pick_y = pixel_to_world(cx, cy)
        #print(f"Query: {query} -> Pick position: {pick_x}, {pick_y}")

    image.show()
    pick_x, pick_y = pixel_to_world(*detections[0]['center'])  #* for unpacking
    print(f"Pick position: {truncate(pick_x)}, {truncate(pick_y)}")
    place_x, place_y = pixel_to_world(*detections[1]['center'])  #* for unpacking
    print(f"Place position: {truncate(place_x)}, {truncate(place_y)}")

    # Add z height on table surface (e.g., 0.02m)
    pick_pos = [pick_x, pick_y, 0]
    place_pos = [place_x, place_y, 0]
    place_pos = apply_relation_offset(place_pos, rel)
    input("Press Enter to continue...")

    pick_place.pick_and_place(pick_pos, place_pos)
    # Close sim
    input("Press Enter to close...")
    p.disconnect()

if __name__ == "__main__":
    main()
