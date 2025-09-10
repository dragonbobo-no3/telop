from dataclasses import dataclass, field
from omegaconf import DictConfig
# from utils.space_utils import pose_7d_to_4x4matrix
from loguru import logger
import transforms3d as t3d
import numpy as np
import os.path as osp
import json
from scipy.spatial.transform import Rotation as R

@dataclass
class RealWorldTransforms:
    option: DictConfig = field(default=None)
    external_camera_to_left_robot_base_transform: np.ndarray = field(default=np.eye(4))
    external_camera_to_right_robot_base_transform: np.ndarray = field(default=np.eye(4))
    world_to_external_camera_transform: np.ndarray = field(default=np.eye(4))
    external_camera_to_world_transform: np.ndarray = field(default=np.eye(4))
    left_wrist_camera_to_left_robot_tcp_transform: np.ndarray = field(default=np.eye(4))
    right_wrist_camera_to_right_robot_tcp_transform: np.ndarray = field(default=np.eye(4))
    world_to_left_robot_base_transform: np.ndarray = field(default=np.eye(4))
    world_to_right_robot_base_transform: np.ndarray = field(default=np.eye(4))
    left_robot_base_to_world_transform: np.ndarray = field(default=np.eye(4))
    right_robot_base_to_world_transform: np.ndarray = field(default=np.eye(4))
    left_robot_base_pos_in_world: np.ndarray = field(default=np.array([0.0, 0.0, 0.0]))
    right_robot_base_pos_in_world: np.ndarray = field(default=np.array([0.0, 0.0, 0.0]))
    unity_to_world_fit_matrix: np.ndarray = field(default=np.array(
        [[0., 0., 1.],
         [-1, 0., 0.],
         [0., -1, 0.]]))
    unity_to_world_transform: np.ndarray = field(default=np.array(
        [[0., 0., 1., 0.],
         [-1, 0., 0., 0.],
         [0., 1, 0., 0.],
         [0., 0., 0., 1.]]))

    def __post_init__(self):
        # 始终初始化 unity_fit_mat_left 和 unity_fit_mat_right
        self.calibration_path = "config"
        with open(osp.join(self.calibration_path, 'world_to_left_robot_base_transform.json'), 'r') as f:
            self.world_to_left_robot_base_transform = np.array(json.load(f))
        with open(osp.join(self.calibration_path, 'world_to_right_robot_base_transform.json'), 'r') as f:
            self.world_to_right_robot_base_transform = np.array(json.load(f))

        self.left_robot_base_to_world_transform = np.linalg.inv(self.world_to_left_robot_base_transform)
        self.right_robot_base_to_world_transform = np.linalg.inv(self.world_to_right_robot_base_transform)

        self.left_robot_base_pos_in_world = (self.left_robot_base_to_world_transform @ np.array([[0., 0., 0., 1.]]).T)[:3, 0]
        self.right_robot_base_pos_in_world = (self.right_robot_base_to_world_transform @ np.array([[0., 0., 0., 1.]]).T)[:3, 0]

        # TODO: optimize name and code here
        # self.unity_to_world_fit_matrix = t3d.euler.axangle2mat([0, 1, 0], np.pi / 2)
        # self.unity_to_world_fit_matrix = self.unity_to_world_fit_matrix @ t3d.euler.axangle2mat([0, 0, 1], -np.pi / 2)
        self.unity_fit_mat_left = np.linalg.inv(self.left_robot_base_to_world_transform[:3, :3]) @ self.unity_to_world_fit_matrix
        self.unity_fit_mat_right = np.linalg.inv(self.right_robot_base_to_world_transform[:3, :3]) @ self.unity_to_world_fit_matrix
        

    def unity2robot_frame(self, pos_quat: np.ndarray, left: bool) -> np.ndarray:
        """
        坐标单位改为毫米，欧拉角为毫度，roll加180度后限制在-180到180度
        :param pos_quat: (x, y, z, qw, qx, qy, qz)
        :param left: 是否左手
        :return: (x, y, z, roll, pitch, yaw) 其中x,y,z为毫米，roll,pitch,yaw为毫度
        """
        unity_x, unity_y, unity_z = pos_quat[:3]
        x_new = unity_z
        y_new = unity_x
        z_new = unity_y
        pos_vec = np.array([x_new, y_new, z_new]) * 1000  # 米转毫米
        quat = pos_quat[3:]
        r = R.from_quat(quat)
        euler_deg = r.as_euler('xyz', degrees=True)
        # roll加180度，限制在-180到180度
        roll_deg = euler_deg[0] + 180.0
        roll_deg = (roll_deg + 180) % 360 - 180
        roll_mdeg = roll_deg * 1000  # 毫度
        pitch_mdeg = euler_deg[1] * 1000
        yaw_mdeg = euler_deg[2] * 1000
        target = np.array(pos_vec.tolist() + [roll_mdeg, pitch_mdeg, yaw_mdeg])
        return target

    def robot_frame2unity(self, pos_quat: np.ndarray, left: bool) -> np.ndarray:
        """
        Convert robot base frame (left or right) to Z-up right-hand frame, then convert it to Unity frame
        :param pos_quat: (x, y, z, qw, qx, qy, qz)
        :param left: whether it is left robot
        :return: target: (x, y, z, qw, qx, qy, qz)
        """
        pose_in_robot_frame = pose_7d_to_4x4matrix(pos_quat)
        if left:
            pose_in_world_frame = self.left_robot_base_to_world_transform @ pose_in_robot_frame
        else:
            pose_in_world_frame = self.right_robot_base_to_world_transform @ pose_in_robot_frame
        pose_in_unity_frame = np.linalg.inv(self.unity_to_world_transform) @ pose_in_world_frame
        target_pos_vec = pose_in_unity_frame[:3, 3]

        # TODO: figure out why we need another way to calculate rotation
        rot_mat = pose_in_world_frame[:3, :3]
        target_rot_mat = np.linalg.inv(self.unity_to_world_fit_matrix) @ rot_mat
        target_rot_quat = t3d.quaternions.mat2quat(target_rot_mat)
        target_rot_quat *= np.array([1, -1, 1, -1])
        target = np.array(target_pos_vec.tolist() + target_rot_quat.tolist())
        return target

