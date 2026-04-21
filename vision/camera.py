import pybullet as p
import numpy as np
import config

def capture_topdown_image():
    res_x, res_y = config.CAMERA_RES
    cam_eye = [0, 0, config.CAMERA_HEIGHT]
    cam_target = [0, 0, 0]
    cam_up = [0, 1, 0]

    view_matrix = p.computeViewMatrix(cameraEyePosition=cam_eye, cameraTargetPosition=cam_target, cameraUpVector=cam_up)
    proj_matrix = p.computeProjectionMatrixFOV(fov=config.CAMERA_FOV, aspect=res_x/res_y, nearVal=0.1, farVal=3.1)

    width, height, rgb, _, _ = p.getCameraImage(width=res_x, height=res_y, viewMatrix=view_matrix, projectionMatrix=proj_matrix)
    return np.reshape(rgb, (height, width, 4))[:, :, :3]  # Drop alpha
