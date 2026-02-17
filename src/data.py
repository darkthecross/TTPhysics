import numpy as np
import quaternion
from dataclasses import dataclass

@dataclass
class BallX:
    pos: np.ndarray # 3d position
    vel: np.ndarray # 3d velocity
    quaternion: quaternion.quaternion # Direction of angular velocity
    omega: np.ndarray # Angular velocity

@dataclass
class PaddleX:
    pos: np.ndarray # 3d position
    vel: np.ndarray # 3d velocity
    quaternion: quaternion.quaternion # Rotation of paddle. Original orientation is looking along the y axis.

