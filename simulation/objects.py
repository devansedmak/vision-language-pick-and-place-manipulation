import pybullet as p
import random
import config
import numpy as np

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

def spawn_bowl(position=(0, 0, 0), scale=1.0):
    """Spawn bowl from URDF file"""
    bowl_path = "bowl/bowl.urdf"
    bowl_id = p.loadURDF(
        fileName=bowl_path,
        basePosition=position,
        globalScaling=scale,
        useFixedBase=False
    )
    p.changeDynamics(bowl_id, -1, lateralFriction=0.8, mass=0.5)
    return bowl_id

def spawn_ball(name="ball", position=(0, 0), color=(0.5, 0, 0.5)):  # purple by default
    radius = config.OBJECT_SIZE / 2
    
    col_id = p.createCollisionShape(p.GEOM_SPHERE, radius=radius)
    vis_id = p.createVisualShape(p.GEOM_SPHERE, radius=radius, 
                               rgbaColor=color + (1,))
    
    z = config.TABLE_HEIGHT + radius
    body_id = p.createMultiBody(baseMass=0.1, 
                              baseCollisionShapeIndex=col_id, 
                              baseVisualShapeIndex=vis_id, 
                              basePosition=[*position, z])
    return body_id
