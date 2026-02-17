import numpy as np
import constants
import data

class PhysicsCore:
    def __init__(self):
        pass

    def __e(self, v_norm, v_tan) -> float:
        """
        Calculate the coefficient of elasticity.
        Args:
            v_norm: Normal component of relative velocity
            v_tan: Tangential component of relative velocity (velocity of the bottom of the ball)
        Returns:
            Coefficient of elasticity
        """
        z0 = 0.76532
        a = -0.00637
        b = 0.0073
        c = -5.7e-4
        d = 2.79e-4
        f = -8.74e-4
        return z0 + a * v_norm + b * v_tan + c * v_norm**2 + d * v_tan**2 + f * v_norm * v_tan

    def Strike(self, paddle_x: data.PaddleX, ball_x: data.BallX) -> data.BallX:
        """
        Simulate the strike of a paddle on a ball.
        Physics model: double string physics. Ref: https://www.bilibili.com/video/BV1gf421S7A8
        Step 1: Calculate the relative velocity of the ball with respect to the paddle.
        Step 2: Calculate the component of the angular velocity of the ball that is parallel to the paddle.
        Step 3: Split the relative velocity into 2 components:
            v_norm: The normal component of the relative velocity
            v_tan_b: The tangential component of the relative velocity.
        Step 4: Take the relative angular velocity of the ball into account, calculate v_tan, which is defined as the velocity of the bottom of the ball. Note, also record the direction of v_tan.
        Step 5: Full friction model or double string model - 
            If full friction model, the tangential impact equals to -83% * 0.8 * mass * v_tan. 
            If double string model, the tangential impact equals to 2.73 * mass * v_norm.
            The actual tangintial impact is the lesser of the two - this also decides if the ball has relative spin on the paddle or not.
        Step 6: Calculate the new v_norm - use the coefficient of elasticity to calculate the new v_norm.
        Step 7: Calculate the new v_tan and omega - use the tangential impact. 
        Step 8: Use the new v_tan and new omega to calculate the new direction of rotation. Note that the direction depends on the incoming v_tan direction, negate if necessary.
        Step 9: Reconstruct the new absolute velocity and rotation axis of the ball.

        Args:
            paddle_x: PaddleX object representing the paddle state before the strike
            ball_x: BallX object representing the ball state before the strike
        Returns:
            BallX object representing the ball state after the strike
        """
        # Step 1: Calculate relative velocity
        v_rel = ball_x.vel - paddle_x.vel
        
        # Get paddle normal (assuming paddle looks along y axis in local space)
        n_local = np.array([0, 1, 0])
        n = quaternion.rotate_vectors(paddle_x.quaternion, n_local)
        
        # Step 2: Extract angular velocity from quaternion and omega
        # ball_x.quaternion represents the rotation axis (unit vector in its vec part)
        # ball_x.omega represents the magnitude (using norm)
        axis_old = ball_x.quaternion.vec
        if np.linalg.norm(axis_old) > 1e-6:
            axis_old = axis_old / np.linalg.norm(axis_old)
        else:
            axis_old = np.array([0.0, 0.0, 0.0])
            
        omega_mag_old = np.linalg.norm(ball_x.omega)
        omega_vec_old = omega_mag_old * axis_old
        
        # Project rotation onto the direction perpendicular to the paddle (sidespin)
        omega_perp = np.dot(omega_vec_old, n) * n
        omega_para = omega_vec_old - omega_perp
        
        # Step 3 & 4: Split relative velocity and calculate contact velocity
        v_norm_val = np.dot(v_rel, n)
        v_rel_norm = v_norm_val * n
        v_rel_tan = v_rel - v_rel_norm
        
        # Contact point velocity: v_contact = v_rel + omega x (-R * n)
        r_vec = -constants.BALL_RADIUS * n
        v_contact = v_rel + np.cross(omega_vec_old, r_vec)
        
        v_tan_vec = v_contact - np.dot(v_contact, n) * n
        v_tan_mag = np.linalg.norm(v_tan_vec)
        
        if v_tan_mag > 1e-6:
            v_tan_dir = v_tan_vec / v_tan_mag
        else:
            v_tan_dir = np.zeros(3)
            
        # Step 5: Friction models
        v_norm_abs = abs(v_norm_val)
        p_full_friction = 0.83 * 0.8 * constants.BALL_MASS * v_tan_mag
        p_double_string = 2.73 * constants.BALL_MASS * v_norm_abs
        
        p_tan = min(p_full_friction, p_double_string)
        
        # Step 6: New normal velocity
        # v_norm_new = -e * v_norm
        e = self.__e(v_norm_abs, v_tan_mag)
        v_norm_new_mag = e * v_norm_abs
        v_rel_norm_new = v_norm_new_mag * n
        
        # Step 7 & 8: New tangential velocity and omega
        I = (2/3) * constants.BALL_MASS * constants.BALL_RADIUS**2
        delta_v_rel_tan = -(p_tan / constants.BALL_MASS) * v_tan_dir
        
        # Impact torque changes only the tangential component of angular velocity
        # delta_omega is parallel to the paddle and perpendicular to the impulse direction (v_tan_dir)
        delta_omega = np.cross(r_vec, -p_tan * v_tan_dir) / I
        
        v_rel_tan_new = v_rel_tan + delta_v_rel_tan
        omega_para_new = omega_para + delta_omega
        
        # Reconstruct total angular velocity (Sidespin is conserved)
        omega_vec_new = omega_para_new + omega_perp
        omega_mag_new = np.linalg.norm(omega_vec_new)
        
        if omega_mag_new > 1e-6:
            axis_new = omega_vec_new / omega_mag_new
        else:
            axis_new = np.array([0.0, 0.0, 0.0])
            
        # Step 9: Reconstruct absolute velocity and rotation axis
        v_abs_new = v_rel_norm_new + v_rel_tan_new + paddle_x.vel
        
        return data.BallX(
            pos=ball_x.pos,
            vel=v_abs_new,
            quaternion=quaternion.quaternion(0, *axis_new),
            omega=np.array([omega_mag_new, 0, 0])
        )
