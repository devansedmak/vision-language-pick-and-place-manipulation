import pybullet as p
import pybullet_data
import time

def connect_gui():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetDebugVisualizerCamera(cameraDistance=0.5, cameraYaw=0, cameraPitch=-89.99, cameraTargetPosition=[0, 0, 0])
    p.setGravity(0, 0, -9.8)
    p.setRealTimeSimulation(0)

def load_plane():
    plane_id = p.loadURDF("plane.urdf")
    p.changeVisualShape(plane_id, -1, textureUniqueId=-1)
    return plane_id

def step_simulation(duration=1.0, hz=240):
    steps = int(duration * hz)
    for _ in range(steps):
        p.stepSimulation()
        time.sleep(1 / hz)
