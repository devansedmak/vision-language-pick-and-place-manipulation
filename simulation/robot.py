import pybullet as p
import pybullet_data

def load_franka(base_position=(0, 0, 0)):
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    robot_id = p.loadURDF("franka_panda/panda.urdf", basePosition=base_position, useFixedBase=True)
    return robot_id