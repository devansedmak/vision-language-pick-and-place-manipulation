import pybullet as p
import pybullet_data
import time
import numpy as np

def load_franka(base_position=(0, 0, 0)):
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    robot_id = p.loadURDF("franka_panda/panda.urdf", basePosition=base_position, useFixedBase=True)
    return robot_id

class FrankaPickPlace:
    def __init__(self, robot_id, ee_index=11, gripper_joints=[9, 10], time_step=1./240.):
        self.robot_id = robot_id
        self.ee_index = ee_index
        self.gripper_joints = gripper_joints
        self.time_step = time_step
        self.joint_indices = [i for i in range(p.getNumJoints(robot_id))
                              if p.getJointInfo(robot_id, i)[2] != p.JOINT_FIXED]

    def set_gripper(self, open=True, force=250, duration=0.5):
        pos = 0.08 if open else 0.00
        for joint in self.gripper_joints:
            p.setJointMotorControl2(self.robot_id, joint, p.POSITION_CONTROL,
                                    targetPosition=pos, force=force)
        steps = int(duration / self.time_step)
        for _ in range(steps):
            p.stepSimulation()
            time.sleep(self.time_step)

    def calculate_ik(self, target_pos, target_orn=None, max_iter=150):
        if target_orn is None:
            target_orn = p.getQuaternionFromEuler([-np.pi, 0, np.pi / 2])
        return p.calculateInverseKinematics(
            self.robot_id,
            self.ee_index,
            target_pos,
            target_orn,
            lowerLimits=[-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
            upperLimits=[2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
            jointRanges=[5.8, 3.6, 5.8, 3.0, 5.8, 3.7, 5.8],
            restPoses=[0.0, -0.5, 0.0, -1.8, 0.0, 2.0, 0.8],
            maxNumIterations=max_iter,
            residualThreshold=1e-5
        )

    def move_to_pose(self, target_pos, target_orn=None, steps=150, height_check=True):
        if height_check and target_pos[2] < 0.1:
            approach_height = 0.15
            above_target = [target_pos[0], target_pos[1], target_pos[2] + approach_height]
            self.move_to_pose(above_target, target_orn, steps, height_check=False)

        joint_poses = self.calculate_ik(target_pos, target_orn)
        current_positions = [p.getJointState(self.robot_id, i)[0] for i in self.joint_indices]

        for step in range(steps):
            alpha = step / steps
            interp = [(1 - alpha) * c + alpha * t for c, t in zip(current_positions, joint_poses)]
            for i, jidx in enumerate(self.joint_indices):
                p.setJointMotorControl2(
                    self.robot_id, jidx, p.POSITION_CONTROL,
                    targetPosition=interp[i], force=300, positionGain=0.5
                )
            p.stepSimulation()
            time.sleep(self.time_step * 1.2)

    def pick_and_place(self, pick_pos, place_pos, grasp_height=0.02, approach_height=0.15):
        self.move_to_pose([pick_pos[0], pick_pos[1], pick_pos[2] + approach_height])
        self.set_gripper(open=True)
        self.move_to_pose([pick_pos[0], pick_pos[1], pick_pos[2] + grasp_height])
        self.set_gripper(open=False, duration=0.8)
        time.sleep(0.2)
        self.move_to_pose([pick_pos[0], pick_pos[1], pick_pos[2] + approach_height])
        self.move_to_pose([place_pos[0], place_pos[1], place_pos[2] + approach_height])
        self.move_to_pose([place_pos[0], place_pos[1], place_pos[2] + grasp_height])
        self.set_gripper(open=True)
        time.sleep(0.3)
        self.move_to_pose([place_pos[0], place_pos[1], place_pos[2] + approach_height])
