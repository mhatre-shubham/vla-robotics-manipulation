
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import robosuite as suite

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from robosuite.controllers import load_controller_config
from robosuite.utils import transform_utils as T
from robosuite.utils.placement_samplers import UniformRandomSampler

from environments.panda_lift_tray import PandaLiftTray


# Dataset configuration
REPO_ID = "local/panda_lift_tray"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "datasets" / "panda_lift_tray"

NUM_EPISODES = 50
TASK = "Pick up the cube from the table and place it inside the blue tray."
SAVE_ALL_EPISODES = True

IMAGE_SIZE = 256
FPS = 20
MAX_STEPS = 500
ACTION_NOISE = 0.03

# Object randomization
CUBE_X_RANGE = (-0.12, 0.12)
CUBE_Y_RANGE = (-0.15, 0.20)
CUBE_YAW_RANGE = (-0.3, 0.3)

TRAY_X_RANGE = (-0.10, 0.10)
TRAY_Y_RANGE = (-0.25, 0.20)

MIN_CUBE_TRAY_DIST = 0.20

PLACE_CLEARANCE = 0.003
MAX_RELEASE_GAP = 0.02

# Visualization
SHOW_CAMERAS = True
SHOW_3D = True
PREVIEW_SCALE = 2
SLOW_DOWN = 0.0

# Dataset features
FEATURES = {
    "observation.images.image": {
        "dtype": "video",
        "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.images.image2": {
        "dtype": "video",
        "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (8,),
        "names": ["x", "y", "z", "ax", "ay", "az", "g1", "g2"],
    },
    "action": {
        "dtype": "float32",
        "shape": (7,),
        "names": ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"],
    },
}


def open_or_create_dataset():
    root = DATASET_ROOT

    print("\n====================================")
    print("Opening LeRobot dataset")
    print("====================================")
    print("Location:", root)

    if root.exists():
        info_file = root / "meta" / "info.json"

        if not info_file.is_file():
            raise RuntimeError(
                f"Dataset folder exists but has no valid info.json:\n"
                f"{root}\n"
                "Inspect or back up this folder before continuing."
            )

        print("Existing dataset detected. Resuming...")

        dataset = LeRobotDataset.resume(
            repo_id=REPO_ID,
            root=root,
            image_writer_processes=0,
            image_writer_threads=4,
        )

        if dataset.meta.fps != FPS:
            dataset.finalize()
            raise RuntimeError(
                f"FPS mismatch: existing={dataset.meta.fps}, requested={FPS}"
            )

        for key, expected in FEATURES.items():
            actual = dataset.features.get(key)

            if actual is None:
                dataset.finalize()
                raise RuntimeError(f"Missing feature: {key}")

            actual_shape = tuple(actual.get("shape", ()))
            expected_shape = tuple(expected["shape"])

            if actual_shape != expected_shape:
                dataset.finalize()
                raise RuntimeError(
                    f"Feature shape mismatch for {key}: "
                    f"existing={actual_shape}, requested={expected_shape}"
                )

            if actual.get("dtype") != expected["dtype"]:
                dataset.finalize()
                raise RuntimeError(
                    f"Feature dtype mismatch for {key}: "
                    f"existing={actual.get('dtype')}, requested={expected['dtype']}"
                )

        print("Existing dataset verified.")
        print("Existing episodes:", dataset.meta.total_episodes)
        print("Existing frames:", dataset.meta.total_frames)

        return dataset

    print("No existing dataset found. Creating a new dataset.")

    root.parent.mkdir(parents=True, exist_ok=True)

    dataset = LeRobotDataset.create(
        repo_id=REPO_ID,
        fps=FPS,
        root=root,
        robot_type="panda",
        features=FEATURES,
        use_videos=True,
        image_writer_processes=0,
        image_writer_threads=4,
    )

    print("New dataset created.")

    return dataset


# Image processing

def process_image(img):
    img = np.asarray(img)
    img = cv2.rotate(img, cv2.ROTATE_180)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)

    return img.astype(np.uint8)


# Robot state
def get_state(obs):
    pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)

    aa = T.quat2axisangle(
        np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
    ).astype(np.float32)

    grip = np.asarray(
        obs["robot0_gripper_qpos"],
        dtype=np.float32,
    ).flatten()

    state = np.concatenate([pos, aa, grip])

    if state.shape != (8,):
        raise ValueError(f"Expected 8D state, got {state.shape}")

    return state.astype(np.float32)


# Camera preview

def show_preview(obs, action, phase, saved, attempt, step):
    left = process_image(obs["agentview_image"])
    right = process_image(obs["robot0_eye_in_hand_image"])

    both = np.hstack([left, right])

    both = cv2.resize(
        both,
        None,
        fx=PREVIEW_SCALE,
        fy=PREVIEW_SCALE,
        interpolation=cv2.INTER_NEAREST,
    )

    both = cv2.cvtColor(both, cv2.COLOR_RGB2BGR)

    grip = "CLOSE" if action[-1] > 0 else "OPEN"

    lines = [
        f"Saved: {saved}/{NUM_EPISODES}",
        f"Attempt: {attempt} Step: {step}",
        f"Phase: {phase} Gripper: {grip}",
        f"Action: {np.round(action, 2)}",
    ]

    for i, line in enumerate(lines):
        cv2.putText(
            both,
            line,
            (8, 22 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.imshow("Panda demonstration collection | q = quit", both)

    return (cv2.waitKey(1) & 0xFF) == ord("q")


# Scripted expert
class ScriptedExpert:
    OPEN = -1.0
    CLOSE = 1.0

    def __init__(self, cube_pos, tray_xy, tray_floor_top, cube_half):
        self.tray = np.asarray(tray_xy, dtype=np.float64)
        self.floor_top = tray_floor_top
        self.cube_half = cube_half

        hover_z = max(cube_pos[2], tray_floor_top) + 0.15
        place_cube_z = tray_floor_top + cube_half + PLACE_CLEARANCE
        slow_start_z = place_cube_z + 0.04

        self.phases = [
            ("above_cube", np.array([*cube_pos[:2], cube_pos[2] + 0.10]), self.OPEN, 0.01, 0, "eef", 1.0),
            ("descend", np.array([*cube_pos[:2], cube_pos[2]]), self.OPEN, 0.008, 0, "eef", 0.6),
            ("grasp", None, self.CLOSE, None, 15, "eef", 1.0),
            ("lift", np.array([*cube_pos[:2], hover_z]), self.CLOSE, 0.015, 0, "eef", 1.0),
            ("to_tray", np.array([*self.tray, hover_z]), self.CLOSE, 0.012, 0, "eef", 1.0),
            ("lower_fast", np.array([*self.tray, slow_start_z]), self.CLOSE, 0.012, 0, "cube", 0.8),
            ("lower_slow", np.array([*self.tray, place_cube_z]), self.CLOSE, 0.004, 0, "cube", 0.25),
            ("settle", None, self.CLOSE, None, 8, "eef", 1.0),
            ("release", None, self.OPEN, None, 20, "eef", 1.0),
            ("retreat", np.array([*self.tray, hover_z]), self.OPEN, 0.02, 0, "eef", 1.0),
        ]

        self.i = 0
        self.counter = 0
        self.phase_steps = 0
        self.release_gap = None

    @property
    def done(self):
        return self.i >= len(self.phases)

    @property
    def phase_name(self):
        return "done" if self.done else self.phases[self.i][0]

    @property
    def gentle_phase(self):
        return self.phase_name in ("lower_slow", "settle", "release")

    def act(self, eef_pos, cube_pos, gain=10.0, max_phase_steps=150):
        action = np.zeros(7, dtype=np.float32)

        if self.done:
            action[-1] = self.OPEN
            return action

        name, target, grip, tol, hold, track, speed = self.phases[self.i]

        self.phase_steps += 1

        if name == "release" and self.counter == 0 and self.release_gap is None:
            self.release_gap = cube_pos[2] - self.cube_half - self.floor_top

        if target is not None:
            pos = cube_pos if track == "cube" else eef_pos
            error = target - pos

            action[:3] = np.clip(gain * error, -speed, speed)
            reached = np.linalg.norm(error) < tol
        else:
            self.counter += 1
            reached = self.counter >= hold

        action[-1] = grip

        if reached or self.phase_steps > max_phase_steps:
            self.i += 1
            self.counter = 0
            self.phase_steps = 0

        return action


# Environment
def create_environment():
    placement_initializer = UniformRandomSampler(
        name="ObjectSampler",
        x_range=CUBE_X_RANGE,
        y_range=CUBE_Y_RANGE,
        rotation=CUBE_YAW_RANGE,
        rotation_axis="z",
        ensure_object_boundary_in_range=False,
        ensure_valid_placement=True,
        reference_pos=np.array((0.0, 0.0, 0.8)),
        z_offset=0.01,
    )

    env = suite.make(
        env_name="PandaLiftTray",
        robots="Panda",
        controller_configs=load_controller_config(default_controller="OSC_POSE"),
        has_renderer=SHOW_3D,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=IMAGE_SIZE,
        camera_widths=IMAGE_SIZE,
        camera_depths=False,
        control_freq=FPS,
        horizon=MAX_STEPS,
        ignore_done=True,
        placement_initializer=placement_initializer,
        randomize_tray=True,
        tray_x_range=TRAY_X_RANGE,
        tray_y_range=TRAY_Y_RANGE,
        min_cube_tray_dist=MIN_CUBE_TRAY_DIST,
    )

    return env


# Success check
def check_cube_in_tray(cube_pos, tray_xy, tray_floor_top, cube_half):
    return (
        abs(cube_pos[0] - tray_xy[0]) < 0.04
        and abs(cube_pos[1] - tray_xy[1]) < 0.04
        and cube_pos[2] < tray_floor_top + cube_half + 0.015
    )


# Dataset collection
def main():
    dataset = None
    env = None

    saved_this_run = 0
    attempts = 0
    quit_requested = False

    try:
        dataset = open_or_create_dataset()
        saved = int(dataset.meta.total_episodes)

        print("\n====================================")
        print("Dataset status")
        print("====================================")
        print("Existing episodes:", saved)
        print("Target episodes:", NUM_EPISODES)
        print("Remaining episodes:", max(0, NUM_EPISODES - saved))

        if saved >= NUM_EPISODES:
            print("Target already reached. Nothing to collect.")
            return

        env = create_environment()
        obs = env.reset()
        env.sim.forward()

        gid = env.sim.model.geom_name2id("tray_floor_collision")

        tray_floor_top = (
            env.sim.data.geom_xpos[gid][2]
            + env.sim.model.geom_size[gid][2]
        )

        cube_half = float(env.cube.size[2])

        print("\nTray floor top:", tray_floor_top)
        print("Cube half size:", cube_half)

        while saved < NUM_EPISODES and not quit_requested:
            attempts += 1
            obs = env.reset()

            if SHOW_3D:
                env.render()

            # Allow the scene to settle

            for _ in range(10):
                obs, *_ = env.step(
                    np.array([0, 0, 0, 0, 0, 0, -1.0], dtype=np.float32)
                )

                if SHOW_3D:
                    env.render()

            tray_xy = env.tray_xy.copy()
            cube_start = obs["cube_pos"].copy()

            cube_tray_dist = float(
                np.linalg.norm(cube_start[:2] - tray_xy)
            )

            expert = ScriptedExpert(
                cube_start,
                tray_xy,
                tray_floor_top,
                cube_half,
            )

            success = False

            # Collect one episode
            for t in range(MAX_STEPS):
                action = expert.act(
                    obs["robot0_eef_pos"],
                    obs["cube_pos"],
                )

                if not expert.gentle_phase:
                    action[:3] += np.random.randn(3) * ACTION_NOISE

                action = np.clip(action, -1, 1).astype(np.float32)

                if SHOW_CAMERAS:
                    if show_preview(obs, action, expert.phase_name, saved, attempts, t):
                        quit_requested = True
                        break

                state = get_state(obs)

                image1 = process_image(obs["agentview_image"])
                image2 = process_image(obs["robot0_eye_in_hand_image"])

                dataset.add_frame({
                    "observation.images.image": image1,
                    "observation.images.image2": image2,
                    "observation.state": state,
                    "action": action,
                    "task": TASK,
                })

                obs, reward, done, info = env.step(action)

                if SHOW_3D:
                    env.render()

                if SLOW_DOWN > 0:
                    time.sleep(SLOW_DOWN)

                if expert.done:
                    success = check_cube_in_tray(
                        obs["cube_pos"],
                        tray_xy,
                        tray_floor_top,
                        cube_half,
                    )
                    break

            if quit_requested:
                dataset.clear_episode_buffer()
                print("Quit requested. Incomplete episode discarded.")
                break

            gap = expert.release_gap
            gentle = gap is not None and gap <= MAX_RELEASE_GAP
            checks_ok = success and gentle

            gap_str = f"{gap * 100:.1f} cm" if gap is not None else "n/a"

            info_str = (
                f"cube=({cube_start[0]:.2f},{cube_start[1]:.2f}) "
                f"tray=({tray_xy[0]:.2f},{tray_xy[1]:.2f}) "
                f"distance={cube_tray_dist:.2f} "
                f"release_gap={gap_str}"
            )

            if checks_ok or SAVE_ALL_EPISODES:
                dataset.save_episode()

                saved += 1
                saved_this_run += 1

                flag = "SUCCESS" if checks_ok else "SAVED - CHECKS FAILED"

                print(
                    f"\n[{flag}] Episode {saved}/{NUM_EPISODES} "
                    f"({t + 1} frames, attempt {attempts})"
                )
                print(info_str)
            else:
                dataset.clear_episode_buffer()
                print(f"\n[SKIPPED] Attempt {attempts}: quality checks failed.")
                print(info_str)

        print("\nCollection loop finished.")

    except KeyboardInterrupt:
        print("\nKeyboard interrupt received.")

        if dataset is not None and dataset.has_pending_frames():
            dataset.clear_episode_buffer()

    finally:
        if dataset is not None:
            print("\nFinalizing LeRobot dataset...")
            dataset.finalize()

            print("Finalization complete.")
            print("Total saved episodes:", dataset.meta.total_episodes)
            print("Total saved frames:", dataset.meta.total_frames)

        if env is not None:
            env.close()

        cv2.destroyAllWindows()

        print("\n====================================")
        print("Collection finished")
        print("====================================")
        print("New episodes this run:", saved_this_run)
        print("Dataset location:", DATASET_ROOT)


if __name__ == "__main__":
    main()
