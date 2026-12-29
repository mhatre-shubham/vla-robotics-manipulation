
import numpy as np

from robosuite.environments.manipulation.lift import Lift
from robosuite.utils.mjcf_utils import new_geom

class PandaLiftTray(Lift):
    """
    Lift environment with a thick blue tray.

    Cube:
        - X/Y position randomized by the original Lift environment.
        - Initial orientation fixed to 0 degrees.

    Tray:
        - Fixed position by default.
        - Can be randomized using randomize_tray=True.
    """

    # ---------------- Tray geometry (metres) ----------------
    TRAY_INNER_HALF = 0.065
    TRAY_WALL_THICKNESS = 0.012
    TRAY_FLOOR_ABOVE = 0.012
    TRAY_EMBED = 0.004
    TRAY_WALL_HEIGHT = 0.045

    def __init__(
        self,
        tray_xy=(0.0, -0.20),
        randomize_tray=False,
        tray_x_range=(-0.10, 0.10),
        tray_y_range=(-0.25, 0.20),
        min_cube_tray_dist=0.20,
        **kwargs,
    ):

        # Set before super().__init__ because initialization resets the environment.
        self.tray_xy = np.asarray(tray_xy, dtype=float)

        self.randomize_tray = randomize_tray
        self.tray_x_range = tray_x_range
        self.tray_y_range = tray_y_range
        self.min_cube_tray_dist = min_cube_tray_dist

        self._tray_parts = []

        super().__init__(**kwargs)

    # Model
    def _load_model(self):

        # Load original Panda, table, cube and cameras.
        super()._load_model()

        self._tray_parts = []

        table_top_z = self.table_offset[2]

        tray_x, tray_y = self.tray_xy

        inner_half = self.TRAY_INNER_HALF
        wall_t = self.TRAY_WALL_THICKNESS
        outer_half = inner_half + wall_t

        # Vertical layout
        base_z = table_top_z - self.TRAY_EMBED

        floor_top_z = table_top_z + self.TRAY_FLOOR_ABOVE
        wall_top_z = floor_top_z + self.TRAY_WALL_HEIGHT

        floor_height = floor_top_z - base_z
        floor_center_z = base_z + floor_height / 2

        wall_total_height = wall_top_z - base_z
        wall_center_z = base_z + wall_total_height / 2

        def add_tray_part(name, size, pos):

            collision_geom = new_geom(
                name=name + "_collision",
                type="box",
                size=size,
                pos=pos,
                group=0,
                rgba=[0.15, 0.35, 0.85, 1.0],
                contype=1,
                conaffinity=1,
                friction=[1.0, 0.005, 0.0001],
            )

            visual_geom = new_geom(
                name=name + "_visual",
                type="box",
                size=size,
                pos=pos,
                group=1,
                rgba=[0.15, 0.35, 0.85, 1.0],
                contype=0,
                conaffinity=0,
            )

            self.model.worldbody.append(collision_geom)
            self.model.worldbody.append(visual_geom)

            self._tray_parts.append(
                (
                    name,
                    np.array([
                        pos[0] - tray_x,
                        pos[1] - tray_y,
                        pos[2],
                    ]),
                )
            )

        # Tray floor
        add_tray_part(
            "tray_floor",
            [outer_half, outer_half, floor_height / 2],
            [tray_x, tray_y, floor_center_z],
        )

        # Left and right walls
        for sign in [-1, 1]:

            add_tray_part(
                f"tray_x_wall_{sign}",
                [wall_t / 2, outer_half, wall_total_height / 2],
                [
                    tray_x + sign * (inner_half + wall_t / 2),
                    tray_y,
                    wall_center_z,
                ],
            )

        # Front and back walls
        for sign in [-1, 1]:

            add_tray_part(
                f"tray_y_wall_{sign}",
                [inner_half, wall_t / 2, wall_total_height / 2],
                [
                    tray_x,
                    tray_y + sign * (inner_half + wall_t / 2),
                    wall_center_z,
                ],
            )

        print("Custom tray added to Lift environment.")
        print("Initial tray position:", self.tray_xy)

        print(
            f"Table top z = {table_top_z:.4f}, "
            f"tray floor top z = {floor_top_z:.4f}, "
            f"rim z = {wall_top_z:.4f}"
        )

    # Reset
    def _reset_internal(self):

        # Original Lift reset:
        # Randomizes cube position using the placement initializer.
        super()._reset_internal()

        # Fix cube initial orientation to 0 degrees
        cube_joint = self.cube.joints[0]

        # Free-joint qpos:
        # [x, y, z, qw, qx, qy, qz]
        cube_qpos = self.sim.data.get_joint_qpos(cube_joint).copy()

        # Identity quaternion = 0-degree roll, pitch and yaw.
        # Preserve randomized cube position.
        cube_qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

        self.sim.data.set_joint_qpos(cube_joint, cube_qpos)

        self.sim.forward()

        # Randonize tray position if enabled
        if self.randomize_tray:

            cube_xy = np.array(self.sim.data.get_joint_qpos(cube_joint)[:2])
            self.tray_xy = self._sample_tray_xy(cube_xy)

        self._move_tray()

    # Tray randomization
    def _sample_tray_xy(self, cube_xy, max_tries=200):

        best = None
        best_dist = -1.0

        for _ in range(max_tries):
            candidate = np.array([
                np.random.uniform(*self.tray_x_range),
                np.random.uniform(*self.tray_y_range),
            ])

            dist = np.linalg.norm(candidate - cube_xy)

            if dist >= self.min_cube_tray_dist:
                return candidate

            if dist > best_dist:
                best = candidate
                best_dist = dist

        print(
            f"[PandaLiftTray] warning: "
            f"min distance not met, using {best_dist:.3f} m"
        )

        return best

    # Move tray
    def _move_tray(self):

        for name, offset in self._tray_parts:
            for suffix in ("_collision", "_visual"):
                geom_id = self.sim.model.geom_name2id(name + suffix)

                self.sim.model.geom_pos[geom_id] = [
                    self.tray_xy[0] + offset[0],
                    self.tray_xy[1] + offset[1],
                    offset[2],
                ]

        self.sim.forward()
