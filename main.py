import os
import sys
import contextlib
import warnings
import random
import math

import numpy as np
warnings.filterwarnings("ignore")


@contextlib.contextmanager
def suppress_output():
    """Redirect C-level and Python-level stdout/stderr to /dev/null."""
    sys.stdout.flush()
    sys.stderr.flush()
    devnull_fd   = os.open(os.devnull, os.O_WRONLY)
    saved_out_fd = os.dup(1)
    saved_err_fd = os.dup(2)
    saved_py_out = sys.stdout
    saved_py_err = sys.stderr
    null_file = open(os.devnull, 'w')
    try:
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        sys.stdout = null_file
        sys.stderr = null_file
        yield
    finally:
        null_file.flush()
        os.dup2(saved_out_fd, 1)
        os.dup2(saved_err_fd, 2)
        os.close(saved_out_fd)
        os.close(saved_err_fd)
        os.close(devnull_fd)
        null_file.close()
        sys.stdout = saved_py_out
        sys.stderr = saved_py_err


# Suppress C-level output from pybullet at import time
with suppress_output():
    import pybullet as p
    from simulation.simulator import connect_gui, load_plane, step_simulation
    from simulation.robot import load_franka, FrankaPickPlace
    from simulation.objects import spawn_cube, generate_grid_positions, spawn_ball
    from vision.camera import capture_topdown_image
    from vision.utils import save_image, pixel_to_world
    from model.detector import Detector

from PIL import Image, ImageDraw
import config
from bert.utils import apply_relation_offset


def _trunc(n, d=2):
    m = 10 ** d
    return math.trunc(n * m) / m


def main():
    # Print before any loading so the user sees it immediately
    print("Setting up simulation...", flush=True)

    with suppress_output():
        # Import BERT here so it loads silently after the print above
        from inference import extract_queries_from_instruction

        connect_gui()
        load_plane()
        robot_id   = load_franka(base_position=config.BASE_POSITION)
        pick_place = FrankaPickPlace(robot_id)

        shuffled = random.sample(generate_grid_positions(), 9)
        colors   = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        for i in range(3):
            spawn_cube(position=shuffled[i], color=colors[i])
        spawn_ball(position=shuffled[3], color=(0.5, 0, 0.5))

        step_simulation(2.0)
        img = capture_topdown_image()
        save_image(img, "scene.png")

        detector = Detector()

    try:
        instruction = input("Enter your instruction: ")
        obj, rel, tgt = extract_queries_from_instruction(instruction)
        print("Object:", obj)
        print("Relation:", rel)
        print("Target:", tgt)

        if not obj or not tgt:
            print("[ERROR] Could not extract object or target from the instruction.")
            return

        print("Running GroundingDINO")
        detections = []
        for query in [obj, tgt]:
            result = detector.infer("scene.png", [query])
            if not result:
                print(f"[WARNING] No detection found for: {query}")
                detections.append(None)
            else:
                print(f"[INFO] Detection for '{query}' -> {result[0]}")
                detections.append(result[0])

        if detections[0] is None or detections[1] is None:
            print("[ERROR] Detection failed for one or more objects. Aborting.")
            return

        image = Image.open("scene.png").convert("RGB")
        draw  = ImageDraw.Draw(image)
        for det in detections:
            cx, cy = det['center']
            r = 2
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill='white')
            draw.text((cx + 5, cy - 10), det['phrase'], fill='black')
            print(f"Detection: {det['phrase']} at center ({_trunc(cx)}, {_trunc(cy)})")
        image.show()

        pick_x,  pick_y  = pixel_to_world(*detections[0]['center'])
        place_x, place_y = pixel_to_world(*detections[1]['center'])
        print(f"Pick position: {_trunc(pick_x)}, {_trunc(pick_y)}")
        print(f"Place position: {_trunc(place_x)}, {_trunc(place_y)}")

        Z_PICK    = config.TABLE_HEIGHT
        pick_pos  = [pick_x, pick_y, Z_PICK]
        place_pos = np.array([place_x, place_y, Z_PICK])

        if not rel:
            print("[WARNING] No relation extracted, placing at detected target position.")
        else:
            try:
                place_pos = apply_relation_offset(place_pos, rel)
            except ValueError:
                print(f"[WARNING] Unknown relation '{rel}', placing at detected target position.")

        input("Press Enter to continue...")
        pick_place.pick_and_place(pick_pos, place_pos)
        input("Press Enter to close...")

    finally:
        with suppress_output():
            p.disconnect()

    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        os._exit(0)
