import sys
import time
from pathlib import Path

import numpy as np
import cv2
import torch
import robosuite as suite

from robosuite.controllers import load_controller_config
from robosuite.utils import transform_utils as T
from robosuite.utils.placement_samplers import UniformRandomSampler

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import PolicyProcessorPipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from environments.panda_lift_tray import PandaLiftTray

RUN_DIR = PROJECT_ROOT / "outputs" / "smolvla_panda_tray_50"
CHECKPOINT = "010000"
MODEL_DIR = RUN_DIR / "checkpoints" / CHECKPOINT / "pretrained_model"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TASK = "Pick up the cube from the table and place it inside the blue tray."

IMAGE_SIZE = 256
CONTROL_FREQ = 20
MAX_STEPS = 500
NUM_EPISODES = 1
EXECUTE_ACTIONS = True

N_ACTION_STEPS = 50
VERBOSE = False
SUCCESS_HOLD_STEPS = 150 # cube must rest in the tray this many steps

# Same randomization as data collection
CUBE_X_RANGE = (-0.12, 0.12)
CUBE_Y_RANGE = (-0.15, 0.20)
CUBE_YAW = 0.0
TRAY_X_RANGE = (-0.10, 0.10)
TRAY_Y_RANGE = (-0.25, 0.20)
MIN_CUBE_TRAY_DIST = 0.20

# Training dataset action convention: -1 = OPEN gripper, +1 = CLOSE gripper

# Video recording
SAVE_VIDEO = True

VIDEO_DIR = PROJECT_ROOT / "videos"
VIDEO_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_FPS = CONTROL_FREQ
VIDEO_PATH = VIDEO_DIR / f"smolvla_{CHECKPOINT}_panda_tray.mp4"

video_writer = None

def start_video_recording(env):
    global video_writer

    obs = env._get_observations(force_update=True)
    frame = obs["agentview_image"]
    frame = cv2.rotate(frame, cv2.ROTATE_180)
    height, width = frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(
        str(VIDEO_PATH),
        fourcc,
        VIDEO_FPS,
        (width, height)
    )

    if not video_writer.isOpened():
        raise RuntimeError("Could not initialize video writer")

def record_video(obs):
    global video_writer

    if not SAVE_VIDEO or video_writer is None:
        return

    frame = np.asarray(obs["agentview_image"])
    frame = cv2.rotate(frame, cv2.ROTATE_180)
    frame = cv2.cvtColor(
        frame,
        cv2.COLOR_RGB2BGR
    )

    video_writer.write(frame)


def stop_video_recording():
    global video_writer

    if video_writer is not None:
        video_writer.release()
        video_writer = None
        print(f"Video saved: {VIDEO_PATH}")

# Image processing
def process_image(image):
    image = np.asarray(image)
    image = cv2.rotate(image, cv2.ROTATE_180)
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = torch.from_numpy(image.copy()).permute(2, 0, 1)
    return image.float() / 255.0


def show_camera_views(obs):
    agentview = cv2.rotate(["agentview_image"], cv2.ROTATE_180)
    wrist_view = cv2.rotate(obs["robot0_eye_in_hand_image"], cv2.ROTATE_180)
    both = np.hstack([cv2.resize(agentview, (384, 384)), cv2.resize(wrist_view, (384, 384))])
    cv2.imshow("Policy view | left: agentview, right: wrist", cv2.cvtColor(both, cv2.COLOR_RGB2BGR))
    return cv2.waitKey(1) & 0xFF == ord("q")


# Robot State Extraction
def get_robot_state(obs):
    eef_position = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
    eef_quaternion = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
    eef_axis_angle = T.quat2axisangle(eef_quaternion).astype(np.float32)
    gripper_position = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).flatten()
    state = np.concatenate([eef_position, eef_axis_angle, gripper_position])
    return state.astype(np.float32)                    # 3 + 3 + 2 = 8


# Prepare observation for SmolVLA
def prepare_observation(obs):
    return {
        # names match the renamed training features (agentview -> camera1, wrist -> camera2)
        "observation.images.camera1": process_image(obs["agentview_image"]).unsqueeze(0),
        "observation.images.camera2": process_image(obs["robot0_eye_in_hand_image"]).unsqueeze(0),
        "observation.state": torch.from_numpy(get_robot_state(obs)).unsqueeze(0),
        "task": [TASK],
    }


def move_to_device(data):
    if isinstance(data, torch.Tensor):
        return data.to(DEVICE)
    if isinstance(data, dict):
        return {k: move_to_device(v) for k, v in data.items()}
    if isinstance(data, list):
        return [move_to_device(v) for v in data]
    if isinstance(data, tuple):
        return tuple(move_to_device(v) for v in data)
    return data

# Load fine-tuned SmolVLA model and processors
def locate_processor(filename):
    candidates = [MODEL_DIR / filename, MODEL_DIR.parent / filename, RUN_DIR / filename]
    for path in candidates:
        if path.is_file():
            return path
    matches = list(RUN_DIR.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Cannot find {filename} inside {RUN_DIR}")
    matches.sort(key=lambda p: (len(p.relative_to(RUN_DIR).parts), str(p)))
    return matches[0]


def load_processors():
    print("\nLoading fine-tuned processors...")
    pre_file = locate_processor("policy_preprocessor.json")
    post_file = locate_processor("policy_postprocessor.json")
    print("Preprocessor:", pre_file)
    print("Postprocessor:", post_file)
    preprocessor = PolicyProcessorPipeline.from_pretrained(
        str(pre_file.parent), config_filename=pre_file.name)
    postprocessor = PolicyProcessorPipeline.from_pretrained(
        str(post_file.parent), config_filename=post_file.name)
    return preprocessor, postprocessor


def load_model():
    print("\nLoading fine-tuned SmolVLA...")
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_DIR}")

    policy = SmolVLAPolicy.from_pretrained(str(MODEL_DIR)).to(DEVICE)
    policy.eval()

    # Execute only N_ACTION_STEPS of the predicted chunk before predicting again.
    # Must be set BEFORE policy.reset(), which rebuilds the action queue.
    policy.config.n_action_steps = N_ACTION_STEPS
    print("chunk_size:", policy.config.chunk_size, " n_action_steps:", policy.config.n_action_steps)

    policy.reset()
    print("Input features:", list(policy.config.input_features.keys()))
    return policy

_printed_image_range = False

def predict_action(policy, preprocessor, postprocessor, observation, step):
    global _printed_image_range

    model_input = move_to_device(preprocessor(observation))

    if not _printed_image_range:
        for k, v in model_input.items():
            if "image" in k and isinstance(v, torch.Tensor):
                print(f"[check] {k}: dtype={v.dtype} min={float(v.min()):.2f} max={float(v.max()):.2f}")
        _printed_image_range = True

    t0 = time.time()
    with torch.inference_mode():
        normalized_action = policy.select_action(model_input)
    dt = time.time() - t0
    if dt > 0.05:
        print(f"step {step:3d}: new chunk predicted ({dt:.2f}s)")

    processed = postprocessor({"action": normalized_action})
    action = processed["action"]
    if isinstance(action, torch.Tensor):
        action = action.detach().cpu().numpy()
    action = np.asarray(action, dtype=np.float32)

    if action.size % 7 != 0:
        raise ValueError(f"Unexpected action shape: {action.shape}")
    action = action.reshape(-1, 7)[0]

    if not np.all(np.isfinite(action)):
        raise ValueError(f"Invalid action predicted: {action}")
    return action


def action_to_osc(action):
    action = np.asarray(action, dtype=np.float32).flatten()
    if action.shape != (7,):
        raise ValueError(f"Expected 7D action, got {action.shape}")
    return np.clip(action, -1.0, 1.0)

# Create Robosuite PandaLiftTray environment
def create_environment():
    print("\nCreating PandaLiftTray environment...")

    placement_initializer = UniformRandomSampler(
        name="ObjectSampler",
        x_range=CUBE_X_RANGE,
        y_range=CUBE_Y_RANGE,
        rotation=CUBE_YAW,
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
        has_renderer=True,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand", "frontview"],
        camera_heights=IMAGE_SIZE,
        camera_widths=IMAGE_SIZE,
        camera_depths=False,
        control_freq=CONTROL_FREQ,
        horizon=MAX_STEPS,
        ignore_done=True,
        reward_shaping=True,
        placement_initializer=placement_initializer,
        randomize_tray=True,
        tray_x_range=TRAY_X_RANGE,
        tray_y_range=TRAY_Y_RANGE,
        min_cube_tray_dist=MIN_CUBE_TRAY_DIST,
    )

    if env.action_dim != 7:
        raise ValueError(f"Expected 7D OSC action, got {env.action_dim}")
    return env

# Inference Loop
def main():
    global video_writer

    print("=" * 65)
    print("FINE-TUNED SMOLVLA + FRANKA PANDA | PICK AND PLACE INTO TRAY")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Model:", MODEL_DIR)
    print("Task:", TASK)

    policy = load_model()
    preprocessor, postprocessor = load_processors()
    env = create_environment()

    successes = 0
    quit_requested = False

    try:
        # Reset environments
        obs = env.reset()
        env.sim.forward()
        env.render()

        # Initialize video recording if enabled
        if SAVE_VIDEO:
            start_video_recording(env)
            record_video(obs)

        # Get tray geometry
        gid = env.sim.model.geom_name2id("tray_floor_collision")

        tray_floor_top = (
            env.sim.data.geom_xpos[gid][2]
            + env.sim.model.geom_size[gid][2]
        )

        cube_half = float(env.cube.size[2])

        # Episode
        for ep in range(NUM_EPISODES):

            if quit_requested:
                break

            # Reset environment
            obs = env.reset()
            env.render()

            # Reset video is continuous across episodes
            if SAVE_VIDEO:
                record_video(obs)

            print("\nInitial settling...")

            for _ in range(10):

                obs, reward, done, info = env.step(
                    np.array([0, 0, 0, 0, 0, 0, -1.0])
                )

                env.render()

                if SAVE_VIDEO:
                    record_video(obs)

            # Reset SmolVLA policy
            policy.reset()
            tray_xy = env.tray_xy.copy()

            print(f"\n=== Episode {ep + 1}/{NUM_EPISODES} ===")

            print(
                "Cube position:",
                np.round(obs["cube_pos"], 3)
            )

            print(
                "Tray position:",
                np.round(tray_xy, 3)
            )

            print(
                "Cube quaternion:",
                np.round(obs["cube_quat"], 3)
            )

            # Inference loop
            hold = 0
            success = False

            for step in range(MAX_STEPS):

                # Prepare observation
                observation = prepare_observation(obs)

                # Predict SmolVLA action
                model_action = predict_action(
                    policy,
                    preprocessor,
                    postprocessor,
                    observation,
                    step
                )

                # Convert to OSC action
                robot_action = action_to_osc(model_action)

                if VERBOSE:
                    print(
                        f"Step {step:3d} | "
                        f"Action: {np.round(robot_action, 3)}"
                    )

                # Execute action
                if EXECUTE_ACTIONS:

                    obs, reward, done, info = env.step(
                        robot_action
                    )

                    env.render()

                    if SAVE_VIDEO:
                        record_video(obs)

                else:
                    env.render()
                    time.sleep(0.05)

                # Success check
                cube = obs["cube_pos"]

                resting_in_tray = (
                    abs(cube[0] - tray_xy[0]) < 0.04
                    and abs(cube[1] - tray_xy[1]) < 0.04
                    and cube[2] < (
                        tray_floor_top + cube_half + 0.015
                    )
                )

                hold = hold + 1 if resting_in_tray else 0

                if hold >= SUCCESS_HOLD_STEPS:

                    success = True

                    print(
                        f"\nSUCCESS: Cube remained in tray "
                        f"for {SUCCESS_HOLD_STEPS} steps."
                    )

                    break

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    quit_requested = True
                    break

            # Episde summary
            successes += int(success)

            print(
                f"\nEpisode {ep + 1}: "
                f"{'SUCCESS' if success else 'FAIL'} "
                f"after {step + 1} steps"
            )

            if quit_requested:
                break

        # Final results
        print("\n" + "=" * 65)

        print(
            f"RESULT: {successes}/{NUM_EPISODES} successes"
        )

        print("Checkpoint:", CHECKPOINT)

        print("Action steps:", N_ACTION_STEPS)

        print("=" * 65)

    finally:
        stop_video_recording()
        env.close()
        cv2.destroyAllWindows()
        print("\nEnvironment closed.")


if __name__ == "__main__":
    main()