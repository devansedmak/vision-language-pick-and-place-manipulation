from simulation.simulator import connect_gui, load_plane, step_simulation
from simulation.robot import load_franka
from simulation.objects import spawn_cube, generate_grid_positions
from vision.camera import capture_topdown_image
from vision.utils import save_image

def main():
    connect_gui()
    load_plane()
    load_franka(base_position=(0.7, 0.7, 0))

    grid_positions = generate_grid_positions()
    objects = []

    # Place random colored cubes
    import random
    colors = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    for i in range(3):
        pos = random.choice(grid_positions)
        col = colors[i % len(colors)]
        obj_id = spawn_cube(position=pos, color=col)
        objects.append(obj_id)

    step_simulation(2.0)  # Let objects settle

    # Take image
    img = capture_topdown_image()
    save_image(img, "scene.png")

    from dataset.generator import generate_sample
#
 #   NUM_SAMPLES = 100  # Change as needed

  #  for i in range(NUM_SAMPLES):
   #     generate_sample(i)

    input("Press Enter to close...")
    # Close sim
    import pybullet as p
    p.disconnect()

if __name__ == "__main__":
    main()
