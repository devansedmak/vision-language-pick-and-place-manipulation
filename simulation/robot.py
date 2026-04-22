import pybullet as p
import pybullet_data
import time
import numpy as np

ARM_JOINTS   = list(range(7))  # panda_joint1–7 (revolute)
FINGER_JOINTS = [9, 10]        # panda_finger_joint1–2 (prismatic)
EE_LINK       = 11             # panda_grasping_frame (between fingertips)

_LOWER  = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
_UPPER  = [ 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973]
_RANGES = [5.8, 3.6, 5.8, 3.0, 5.8, 3.7, 5.8]
_REST   = [0.0, -0.5, 0.0, -1.8, 0.0, 2.0, 0.8]


def load_franka(base_position=(0, 0, 0)):
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    return p.loadURDF("franka_panda/panda.urdf", basePosition=base_position, useFixedBase=True)


class FrankaPickPlace:
    def __init__(self, robot_id, time_step=1.0 / 240.0):
        self.robot_id = robot_id
        self.dt = time_step
        # Seed arm joints to rest pose — IK solver uses current state as starting point;
        # from all-zero it finds joint4 > 0 which violates the URDF limit (upper=0).
        for j, q in zip(ARM_JOINTS, _REST):
            p.resetJointState(robot_id, j, q)
            p.setJointMotorControl2(robot_id, j, p.POSITION_CONTROL,
                                    targetPosition=q, force=500)

    def _ik(self, target_pos, target_orn=None):
        if target_orn is None:
            target_orn = p.getQuaternionFromEuler([-np.pi, 0, np.pi / 2])
        all_joints = p.calculateInverseKinematics(
            self.robot_id, EE_LINK, target_pos, target_orn,
            lowerLimits=_LOWER, upperLimits=_UPPER,
            jointRanges=_RANGES, restPoses=_REST,
            maxNumIterations=200, residualThreshold=1e-5,
        )
        return all_joints[:7]  # only arm joints — fingers excluded

    def _move(self, target_pos, target_orn=None, steps=240):
        arm_targets = self._ik(target_pos, target_orn)
        current = [p.getJointState(self.robot_id, j)[0] for j in ARM_JOINTS]
        for step in range(steps):
            alpha = (step + 1) / steps
            for i, jidx in enumerate(ARM_JOINTS):
                q = (1.0 - alpha) * current[i] + alpha * arm_targets[i]
                p.setJointMotorControl2(
                    self.robot_id, jidx, p.POSITION_CONTROL,
                    targetPosition=q, force=500,
                    positionGain=0.3, velocityGain=1.0,
                )
            p.stepSimulation()
            time.sleep(self.dt)

    def set_gripper(self, open=True, force=150, duration=0.5):
        pos = 0.04 if open else 0.0
        steps = int(duration / self.dt)
        for _ in range(steps):
            for j in FINGER_JOINTS:
                p.setJointMotorControl2(
                    self.robot_id, j, p.POSITION_CONTROL,
                    targetPosition=pos, force=force,
                )
            p.stepSimulation()
            time.sleep(self.dt)

    def pick_and_place(self, pick_pos, place_pos, grasp_height=0.02, approach_height=0.15):
        px, py, pz = pick_pos[0], pick_pos[1], pick_pos[2]
        lx, ly, lz = place_pos[0], place_pos[1], place_pos[2]

        self._move([px, py, pz + approach_height])
        self.set_gripper(open=True)
        self._move([px, py, pz + grasp_height])
        self.set_gripper(open=False, duration=0.8)
        time.sleep(0.2)
        self._move([px, py, pz + approach_height])
        self._move([lx, ly, lz + approach_height])
        self._move([lx, ly, lz + grasp_height])
        self.set_gripper(open=True)
        time.sleep(0.3)
        self._move([lx, ly, lz + approach_height])
