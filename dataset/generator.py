import os
import json
import pybullet as p
import random
from simulation.simulator import connect_gui, load_plane, step_simulation
from simulation.robot import load_franka
from simulation.objects import generate_grid_positions, spawn_cube
from vision.camera import capture_topdown_image
from vision.utils import save_image
from dataset.instructions import COLORS, GRID_NAMES, generate_instruction

OUTPUT_DIR = "data/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate_sample(index: int):
    p.resetSimulation()
    load_plane()
    load_franka(base_position=(0.7, 0.7, 0))

    positions = generate_grid_positions()
    random.shuffle(positions)

    used_positions = positions[:3]
    color_names = list(COLORS.keys())
    random.shuffle(color_names)

    object_data = []  # List of dicts with color and position

    for i in range(3):
        color_name = color_names[i]
        color_rgb = COLORS[color_name]
        pos = used_positions[i]
        spawn_cube(position=pos, color=color_rgb)
        object_data.append({
            "color": color_name,
            "position": pos
        })

    step_simulation(1.0)

    # Select random object as pick target
    pick_obj = random.choice(object_data)
    pick_pos = pick_obj["position"]
    pick_color = pick_obj["color"]

    # Select random place cell
    place_name, place_pos = random.choice(GRID_NAMES)

    # Create instruction
    instruction = generate_instruction(pick_color, pick_pos, place_name, place_pos)

    # Save image
    img = capture_topdown_image()
    img_filename = f"scene_{index:03d}.png"
    save_image(img, os.path.join(OUTPUT_DIR, img_filename))

    # Save annotation
    metadata = {
        "instruction": instruction,
        "pick": list(pick_pos),
        "place": list(place_pos)
    }

    json_filename = f"scene_{index:03d}.json"
    with open(os.path.join(OUTPUT_DIR, json_filename), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved {img_filename} and {json_filename}")
