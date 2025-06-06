import pybullet as p
import pybullet_data
import time

def connect_gui():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetDebugVisualizerCamera(cameraDistance=1.2, cameraYaw=90, cameraPitch=-89.99, cameraTargetPosition=[0, 0, 0])
    p.setGravity(0, 0, -9.8)

def load_plane():
    return p.loadURDF("plane.urdf")

def step_simulation(duration=1.0, hz=240):
    steps = int(duration * hz)
    for _ in range(steps):
        p.stepSimulation()
        time.sleep(1 / hz)
