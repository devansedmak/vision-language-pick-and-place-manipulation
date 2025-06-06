import pybullet as p
import random
import config

def generate_grid_positions():
    rows, cols = config.GRID_SIZE
    cell = config.GRID_CELL_SIZE
    positions = []
    for i in range(rows):
        for j in range(cols):
            x = (i - (rows - 1) / 2) * cell
            y = (j - (cols - 1) / 2) * cell
            positions.append((x, y))
    return positions

def spawn_cube(name="cube", position=(0, 0), color=(1, 0, 0)):
    size = config.OBJECT_SIZE
    half_extents = [size / 2] * 3
    col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color + (1,))
    z = config.TABLE_HEIGHT + size / 2
    body_id = p.createMultiBody(baseMass=0.1, baseCollisionShapeIndex=col_id, baseVisualShapeIndex=vis_id, basePosition=[*position, z])
    return body_id
