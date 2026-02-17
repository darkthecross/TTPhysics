import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import numpy as np
import quaternion
import imgui
from imgui.integrations.pygame import PygameRenderer
import sys
import os

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import data
import constants
from physics_core import PhysicsCore

class TTExperiment:
    def __init__(self):
        pygame.init()
        self.display = (1280, 720)
        pygame.display.set_mode(self.display, DOUBLEBUF | OPENGL)
        pygame.display.set_caption("TTPhysics Experiment")
        
        imgui.create_context()
        self.renderer = PygameRenderer()
        
        self.physics = PhysicsCore()
        
        # Initial parameters for control panel
        self.init_pos = np.array([0.0, -1.0, 1.0])
        self.init_vel = np.array([0.0, 5.0, 0.5])
        self.init_omega_mag = 50.0 # rad/s
        self.init_axis = np.array([1.0, 0.0, 0.0]) # Direction of rotation
        
        self.paddle_pos = np.array([0.0, 0.5, 1.0])
        self.paddle_vel = np.array([0.0, -2.0, 0.0])
        self.paddle_quat_values = np.array([1.0, 0.0, 0.0, 0.0]) # w, x, y, z
        
        self.auto_reset = True
        self.running = True
        self.clock = pygame.time.Clock()
        
        self.reset_simulation()
        self.setup_gl()

    def reset_simulation(self):
        # Normalize axis
        axis = self.init_axis.copy()
        if np.linalg.norm(axis) > 1e-6:
            axis /= np.linalg.norm(axis)
            
        self.ball = data.BallX(
            pos=self.init_pos.copy(),
            vel=self.init_vel.copy(),
            quaternion=quaternion.quaternion(0, *axis),
            omega=np.array([self.init_omega_mag, 0, 0])
        )
        
        # Internal orientation for visualization
        self.ball_orientation = quaternion.one
        
        p_quat = quaternion.quaternion(*self.paddle_quat_values)
        if np.linalg.norm(quaternion.as_float_array(p_quat)) > 1e-6:
            p_quat = p_quat / np.linalg.norm(quaternion.as_float_array(p_quat))
        else:
            p_quat = quaternion.one
            
        self.paddle = data.PaddleX(
            pos=self.paddle_pos.copy(),
            vel=self.paddle_vel.copy(),
            quaternion=p_quat
        )
        self.time_elapsed = 0.0
        self.struck = False

    def setup_gl(self):
        glEnable(GL_DEPTH_TEST)
        glMatrixMode(GL_PROJECTION)
        gluPerspective(45, (self.display[0] / self.display[1]), 0.1, 50.0)
        glMatrixMode(GL_MODELVIEW)
        gluLookAt(2, -4, 2, 0, 0, 0, 0, 0, 1)

    def draw_ball(self):
        glPushMatrix()
        glTranslatef(*self.ball.pos)
        
        # Apply orientation for visualization
        rot_mat = quaternion.as_rotation_matrix(self.ball_orientation)
        glMultMatrixf(np.array([
            [rot_mat[0,0], rot_mat[1,0], rot_mat[2,0], 0],
            [rot_mat[0,1], rot_mat[1,1], rot_mat[2,1], 0],
            [rot_mat[0,2], rot_mat[1,2], rot_mat[2,2], 0],
            [0, 0, 0, 1]
        ], dtype=np.float32))
        
        quad = gluNewQuadric()
        glColor3f(1.0, 0.5, 0.0) # Orange ball
        gluSphere(quad, constants.BALL_RADIUS, 20, 20)
        
        # Draw stripes to show rotation
        glColor3f(1.0, 1.0, 1.0)
        glBegin(GL_LINES)
        for i in range(8):
            angle = i * np.pi / 4
            x = np.cos(angle) * constants.BALL_RADIUS
            y = np.sin(angle) * constants.BALL_RADIUS
            glVertex3f(x, y, -constants.BALL_RADIUS)
            glVertex3f(x, y, constants.BALL_RADIUS)
        glEnd()
        glPopMatrix()

    def draw_paddle(self):
        glPushMatrix()
        glTranslatef(*self.paddle.pos)
        
        rot_mat = quaternion.as_rotation_matrix(self.paddle.quaternion)
        glMultMatrixf(np.array([
            [rot_mat[0,0], rot_mat[1,0], rot_mat[2,0], 0],
            [rot_mat[0,1], rot_mat[1,1], rot_mat[2,1], 0],
            [rot_mat[0,2], rot_mat[1,2], rot_mat[2,2], 0],
            [0, 0, 0, 1]
        ], dtype=np.float32))
        
        glColor3f(0.8, 0.1, 0.1)
        r = 0.1
        h = 0.01
        # Draw a disk for the paddle
        quad = gluNewQuadric()
        glPushMatrix()
        glRotatef(90, 1, 0, 0) # Rotate to face forward
        glTranslatef(0, 0, -h/2)
        gluCylinder(quad, r, r, h, 20, 1)
        # Caps
        gluDisk(quad, 0, r, 20, 1)
        glTranslatef(0, 0, h)
        gluDisk(quad, 0, r, 20, 1)
        glPopMatrix()
        glPopMatrix()

    def update_physics(self, dt):
        if self.struck and self.auto_reset and self.time_elapsed > 1.5:
            self.reset_simulation()
            return
            
        # Gravity
        g = np.array([0, 0, -9.8])
        self.ball.vel += g * dt
        self.ball.pos += self.ball.vel * dt
        
        # Update orientation based on axis and magnitude
        omega_mag = np.linalg.norm(self.ball.omega)
        axis = self.ball.quaternion.vec
        if np.linalg.norm(axis) > 1e-6:
            axis /= np.linalg.norm(axis)
            angle = omega_mag * dt
            dq = quaternion.from_rotation_vector(axis * angle)
            self.ball_orientation = dq * self.ball_orientation
            
        # Collision detection (proximity)
        dist = np.linalg.norm(self.ball.pos - self.paddle.pos)
        if dist < (constants.BALL_RADIUS + 0.05) and not self.struck:
            # Check if ball is moving towards paddle?
            v_rel = self.ball.vel - self.paddle.vel
            n_local = np.array([0, 1, 0])
            n = quaternion.rotate_vectors(self.paddle.quaternion, n_local)
            if np.dot(v_rel, n) < 0: # Approaching face
                self.ball = self.physics.Strike(self.paddle, self.ball)
                self.struck = True
            
        self.time_elapsed += dt
        
        # Out of bounds reset
        if np.linalg.norm(self.ball.pos) > 10.0 or self.ball.pos[2] < -1.0:
            self.reset_simulation()

    def render_ui(self):
        imgui.new_frame()
        imgui.begin("Control Panel")
        
        _, self.init_pos = imgui.drag_float3("Initial Pos", *self.init_pos, 0.01)
        _, self.init_vel = imgui.drag_float3("Initial Vel", *self.init_vel, 0.1)
        _, self.init_omega_mag = imgui.drag_float("Initial Omega Mag", self.init_omega_mag, 1.0)
        _, self.init_axis = imgui.drag_float3("Initial Axis", *self.init_axis, 0.1)
        
        imgui.separator()
        _, self.paddle_pos = imgui.drag_float3("Paddle Pos", *self.paddle_pos, 0.01)
        _, self.paddle_vel = imgui.drag_float3("Paddle Vel", *self.paddle_vel, 0.1)
        _, self.paddle_quat_values = imgui.drag_float4("Paddle Quat (wxyz)", *self.paddle_quat_values, 0.01)
        
        if imgui.button("Reset Simulation"):
            self.reset_simulation()
            
        _, self.auto_reset = imgui.checkbox("Auto Reset/Repeat", self.auto_reset)

        imgui.end()
        imgui.render()
        self.renderer.render(imgui.get_draw_data())

    def run(self):
        while self.running:
            dt = self.clock.tick(60) / 1000.0
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                self.renderer.process_event(event)

            self.update_physics(dt)
            
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glLoadIdentity()
            gluLookAt(2, -4, 2, 0, 0, 0, 0, 0, 1)
            
            self.draw_ball()
            self.draw_paddle()
            
            self.render_ui()
            
            pygame.display.flip()

        pygame.quit()

if __name__ == "__main__":
    exp = TTExperiment()
    exp.run()
