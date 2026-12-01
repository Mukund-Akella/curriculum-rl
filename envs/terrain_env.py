"""
MuJoCo terrain environment for wheeled robot locomotion.
Defines a four-wheeled robot on a procedurally generated heightfield terrain.
Difficulty level controls terrain roughness from flat (1) to highly uneven (5).
"""

import mujoco
import numpy as np
import gymnasium as gym
import scipy.ndimage

TERRAIN_GRID_SIZE = 100
TERRAIN_HALF_EXTENT = 5     # terrain spans -5..5 meters in x and y
TERRAIN_ELEVATION_Z = 0.15  # max terrain height in meters, reached at MAX_TERRAIN_DIFFICULTY
TERRAIN_BASE_Z = 0.1
MAX_TERRAIN_DIFFICULTY = 5
# Smoothing per difficulty level, 1 to 5. Lower sigma = sharper bumps.
# Spaced so slopes grow steadily from level to level.
TERRAIN_SMOOTHING_SIGMA = (4, 2.5, 1.8, 1.3, 1)
TERMINATION_UPRIGHT_THRESHOLD = 0.0  # cos(tilt): 0.0 is 90 degrees of tilt
MAX_VELOCITY_REWARD = 0.7
TIP_PENALTY = 100  # one-off, about a third of the ~340 reward a full episode can earn

# Physics steps per policy action, so the policy acts at 50 Hz. With PPO's discount
# of 0.99 it looks ~100 actions ahead: 2 seconds, or ~1.5m at top speed, which covers
# the terrain sensors. Acting every physics step would limit it to 0.2 seconds.
FRAME_SKIP = 10

# In policy actions, so 4 seconds. A robot that stays upright would otherwise never end
# its episode. At top speed (~0.75 m/s) this also ends the episode before the robot can
# reach the terrain edge.
# test_random_torque_stays_grounded guards the speed this relies on.
MAX_EPISODE_STEPS = 200

# Torque is kept low because the wheels are near-massless: at gear=10 noisy actions
# launch the robot off the terrain. Damping limits top speed to ~0.75 m/s at full throttle.
WHEEL_MOTOR_GEAR = 1
WHEEL_JOINT_DAMPING = 0.04

# Body-origin height above the terrain to spawn at. The wheels reach 0.05m below
# the chassis origin (0.02m body offset + 0.03m wheel radius), so this needs to
# clear that plus a small margin or the robot spawns embedded in the terrain and
# gets violently pushed out by contact resolution on the first step.
ROBOT_SPAWN_CLEARANCE = 0.06

# Half-width of the square around the spawn point that the robot can touch. The
# longest reach is the chassis and wheels at 0.1m from the origin along y.
ROBOT_FOOTPRINT_HALF_EXTENT = 0.11

# Terrain sensing: heights sampled ahead of the robot in its own frame.
# Lateral offsets line up with the wheel tracks and the chassis center.
SENSOR_FORWARD_OFFSETS = (0.1, 0.2, 0.3, 0.4, 0.5)
SENSOR_LATERAL_OFFSETS = (-0.07, 0.0, 0.07)
NUM_TERRAIN_SENSORS = len(SENSOR_FORWARD_OFFSETS) * len(SENSOR_LATERAL_OFFSETS)

# Elevation color scale: low -> mid -> high, used to texture the terrain
# so relative height is readable at a glance in the viewer.
ELEVATION_COLOR_STOPS = np.array([
    [30, 100, 30],    # low: dark green
    [200, 200, 40],   # mid: yellow
    [180, 30, 30],    # high: red
])


class TerrainEnv(gym.Env):
    """
    A four-wheeled robot environment with procedurally generated terrain.
    The robot drives along +y and receives reward for moving forward and staying upright.
    Terrain difficulty increases from 1 (flat) to 5 (rough and uneven).
    """

    def __init__(self, difficulty=1):
        super().__init__()
        self.difficulty = difficulty
        self._step_count = 0

        xml = f"""
        <mujoco model="terrain_world">
            <asset>
                <hfield name="terrain" nrow="{TERRAIN_GRID_SIZE}" ncol="{TERRAIN_GRID_SIZE}" size="{TERRAIN_HALF_EXTENT} {TERRAIN_HALF_EXTENT} {TERRAIN_ELEVATION_Z} {TERRAIN_BASE_Z}"/>
                <texture name="height_tex" type="2d" builtin="flat" rgb1="0 0 0" width="{TERRAIN_GRID_SIZE}" height="{TERRAIN_GRID_SIZE}"/>
                <material name="terrain_mat" texture="height_tex" texuniform="true" texrepeat="1 1" shininess="0.1" specular="0.1"/>
            </asset>
            <worldbody>
                <light diffuse="1 1 1" pos="0 0 10" dir="0 0 -1" castshadow="false"/>
                <light diffuse=".5 .5 .5" pos="10 10 5" dir="-1 -1 -1" castshadow="false"/>
                <light diffuse=".5 .5 .5" pos="-10 10 5" dir="1 -1 -1" castshadow="false"/>
                <geom name="floor" type="hfield" hfield="terrain" pos="0 0 0" rgba="1 1 1 1" material="terrain_mat"/>
                <body name="robot" pos="0 0 0.07">
                    <freejoint/>
                    <geom name="robot_geom" type="box" size=".06 .1 .02" rgba="1 0 0 1"/>
                    <inertial pos="0 0 0" mass=".5" diaginertia=".1 .1 .1"/>
                    <body name="front_left_wheel" pos="-.07 .07 -.02">
                        <joint name="front_left_joint" type="hinge" axis="-1 0 0" damping="{WHEEL_JOINT_DAMPING}"/>
                        <geom name="fl_wheel" type="cylinder" size=".03 .01" zaxis="1 0 0" rgba="0 0 0 1"/>
                    </body>
                    <body name="front_right_wheel" pos=".07 .07 -.02">
                        <joint name="front_right_joint" type="hinge" axis="-1 0 0" damping="{WHEEL_JOINT_DAMPING}"/>
                        <geom name="fr_wheel" type="cylinder" size=".03 .01" zaxis="1 0 0" rgba="0 0 0 1"/>
                    </body>
                    <body name="rear_left_wheel" pos="-.07 -.07 -.02">
                        <joint name="rear_left_joint" type="hinge" axis="-1 0 0" damping="{WHEEL_JOINT_DAMPING}"/>
                        <geom name="rl_wheel" type="cylinder" size=".03 .01" zaxis="1 0 0" rgba="0 0 0 1"/>
                    </body>
                    <body name="rear_right_wheel" pos=".07 -.07 -.02">
                        <joint name="rear_right_joint" type="hinge" axis="-1 0 0" damping="{WHEEL_JOINT_DAMPING}"/>
                        <geom name="rr_wheel" type="cylinder" size=".03 .01" zaxis="1 0 0" rgba="0 0 0 1"/>
                    </body>
                </body>
            </worldbody>
            <actuator>
                <motor joint="front_left_joint" gear="{WHEEL_MOTOR_GEAR}"/>
                <motor joint="front_right_joint" gear="{WHEEL_MOTOR_GEAR}"/>
                <motor joint="rear_left_joint" gear="{WHEEL_MOTOR_GEAR}"/>
                <motor joint="rear_right_joint" gear="{WHEEL_MOTOR_GEAR}"/>
            </actuator>
        </mujoco>
        """

        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self.observation_space = gym.spaces.Box(
            low=np.concatenate(([0, -np.inf, -np.inf, -1, -1, -1, -1], np.full(NUM_TERRAIN_SENSORS, -np.inf))),
            high=np.concatenate(([np.inf, np.inf, np.inf, 1, 1, 1, 1], np.full(NUM_TERRAIN_SENSORS, np.inf))),
            shape=(7 + NUM_TERRAIN_SENSORS,),
            dtype=np.float32
        )

        self.action_space = gym.spaces.Box(
            low=np.array([-1, -1, -1, -1]),
            high=np.array([1, 1, 1, 1]),
            shape=(4,),
            dtype=np.float32
        )

        self._tex_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TEXTURE, "height_tex")
        self._generate_terrain(self.difficulty)

    def reset(self, seed=None, options=None):
        """Reset the simulation and regenerate terrain."""
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._generate_terrain(self.difficulty)
        self._place_robot()
        self._step_count = 0
        return self._get_obs(), {}

    def set_difficulty(self, difficulty):
        """
        Switch to a new difficulty between episodes.
        Vectorized envs auto-reset before callbacks run, so the robot is already
        placed on the old terrain and has to be placed again on the new one.
        """
        self._generate_terrain(difficulty)
        self._place_robot()

    def step(self, action):
        """
        Apply action and advance simulation by FRAME_SKIP physics steps.
        Returns obs, reward, terminated, truncated, info.
        """
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data, nstep=FRAME_SKIP)
        obs = self._get_obs()
        reward = self._compute_reward()
        terminated = self._is_terminated()
        if terminated:
            reward -= TIP_PENALTY
        self._step_count += 1
        truncated = self._step_count >= MAX_EPISODE_STEPS
        info = {"distance": float(self.data.qpos[1])}
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        """
        Return 22-dimensional observation:
        [z, vx, vy, qw, qx, qy, qz, 15 terrain heights ahead]
        """
        return np.concatenate((
            np.array([self.data.qpos[2], self.data.qvel[0], self.data.qvel[1]]),
            self.data.qpos[3:7],
            self._terrain_ahead()
        )).astype(np.float32)

    def _terrain_ahead(self):
        """
        Terrain height relative to the chassis at each sensor point.
        Points rotate with the robot, so they follow its heading.
        """
        x, y, z = self.data.qpos[:3]
        qw, qx, qy, qz = self.data.qpos[3:7]
        forward = (2 * (qx * qy - qw * qz), 1 - 2 * (qx ** 2 + qz ** 2))
        right = (1 - 2 * (qy ** 2 + qz ** 2), 2 * (qx * qy + qw * qz))
        return np.array([
            self._terrain_height_at(
                x + f * forward[0] + s * right[0],
                y + f * forward[1] + s * right[1]) - z
            for f in SENSOR_FORWARD_OFFSETS
            for s in SENSOR_LATERAL_OFFSETS
        ])

    def _compute_reward(self):
        """
        Velocity reward (forward speed clipped at 0.7) plus
        stability reward (cosine of tilt, 1.0 when upright).
        Max reward per step: 1.7
        """
        velocity_reward = np.clip(self.data.qvel[1], 0, MAX_VELOCITY_REWARD)
        stability_reward = self._upright()
        return velocity_reward + stability_reward

    def _upright(self):
        """
        Cosine of the chassis tilt from vertical: the z component of its up axis.
        1.0 when upright, 0.0 on its side, -1.0 upside down. Unlike quaternion w
        this ignores yaw, so turning is not treated as tipping over.
        """
        qx, qy = self.data.qpos[4:6]
        return 1 - 2 * (qx ** 2 + qy ** 2)

    def _is_terminated(self):
        """
        End episode when the chassis has tilted 90 degrees or more.
        """
        return bool(self._upright() <= TERMINATION_UPRIGHT_THRESHOLD)

    def _generate_terrain(self, difficulty):
        """
        Generate heightfield terrain at given difficulty.
        Higher difficulty = taller terrain + less smoothing = sharper bumps.
        difficulty 1: sigma=4 (smooth), 0.03m tall
        difficulty 5: sigma=1 (rough), 0.15m tall
        """
        self.difficulty = difficulty
        noise = np.random.rand(TERRAIN_GRID_SIZE, TERRAIN_GRID_SIZE)
        sigma = TERRAIN_SMOOTHING_SIGMA[difficulty - 1]
        smoothed = scipy.ndimage.gaussian_filter(noise, sigma=sigma)
        normalized = (smoothed - np.min(smoothed)) / (np.max(smoothed) - np.min(smoothed))
        # Scale after normalizing, since normalizing would cancel out any scaling before it.
        heights = normalized * difficulty / MAX_TERRAIN_DIFFICULTY
        self._update_elevation_texture(heights)
        self._height_grid = heights
        self.model.hfield_data = heights.flatten().astype(np.float64)

    def _place_robot(self):
        """Rest the robot just above the highest terrain under its footprint."""
        offsets = np.linspace(-ROBOT_FOOTPRINT_HALF_EXTENT, ROBOT_FOOTPRINT_HALF_EXTENT, 5)
        highest = max(self._terrain_height_at(x, y) for x in offsets for y in offsets)
        self.data.qpos[2] = highest + ROBOT_SPAWN_CLEARANCE
        mujoco.mj_forward(self.model, self.data)

    def _terrain_height_at(self, x, y):
        """World-space terrain height in meters at (x, y), via nearest grid cell."""
        col = int(round((x + TERRAIN_HALF_EXTENT) / (2 * TERRAIN_HALF_EXTENT) * (TERRAIN_GRID_SIZE - 1)))
        row = int(round((y + TERRAIN_HALF_EXTENT) / (2 * TERRAIN_HALF_EXTENT) * (TERRAIN_GRID_SIZE - 1)))
        col = int(np.clip(col, 0, TERRAIN_GRID_SIZE - 1))
        row = int(np.clip(row, 0, TERRAIN_GRID_SIZE - 1))
        return self._height_grid[row, col] * TERRAIN_ELEVATION_Z

    def _update_elevation_texture(self, normalized):
        """
        Color the terrain texture by elevation (dark green -> yellow -> red,
        low to high) so relative height is visible at a glance in the viewer.
        """
        low, mid, high = ELEVATION_COLOR_STOPS
        t = np.clip(normalized * 2, 0, 1)[..., None]
        lower_half = low * (1 - t) + mid * t
        t2 = np.clip(normalized * 2 - 1, 0, 1)[..., None]
        upper_half = mid * (1 - t2) + high * t2
        colors = np.where(normalized[..., None] < 0.5, lower_half, upper_half)

        adr = self.model.tex_adr[self._tex_id]
        w = self.model.tex_width[self._tex_id]
        h = self.model.tex_height[self._tex_id]
        n = self.model.tex_nchannel[self._tex_id]
        self.model.tex_data[adr:adr + w * h * n] = colors.astype(np.uint8).flatten()

    def plot_terrain_3d(self, path="terrain_3d.png", vertical_exaggeration=3, elev=45, azim=-60):
        """
        Render the current terrain as a shaded 3D surface plot and save it to `path`.

        The live MuJoCo terrain is only TERRAIN_ELEVATION_Z (0.15m) tall relative to a
        10x10m map, so hill shapes barely read from a normal viewing distance. This
        plots the same height data with the z-axis independently auto-scaled (matplotlib's
        default 3D behavior) plus an extra multiplier, so the hills are clearly visible,
        using the same green->yellow->red elevation coloring as the in-sim heatmap.

        Args:
            path: file path to save the PNG to
            vertical_exaggeration: extra multiplier applied to the height data on top
                of matplotlib's default axis auto-scaling, for more/less dramatic relief
            elev, azim: matplotlib 3D camera elevation/azimuth in degrees
        """
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap

        cmap = LinearSegmentedColormap.from_list("elevation", ELEVATION_COLOR_STOPS / 255)

        axis = np.linspace(-TERRAIN_HALF_EXTENT, TERRAIN_HALF_EXTENT, TERRAIN_GRID_SIZE)
        x, y = np.meshgrid(axis, axis)
        z = self._height_grid * TERRAIN_ELEVATION_Z * vertical_exaggeration

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(x, y, z, cmap=cmap, rstride=1, cstride=1,
                         linewidth=0, antialiased=True)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_zlabel(f"height (m x{vertical_exaggeration})")
        ax.set_title(f"Terrain — difficulty {self.difficulty} (z exaggerated {vertical_exaggeration}x)")
        ax.view_init(elev=elev, azim=azim)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path