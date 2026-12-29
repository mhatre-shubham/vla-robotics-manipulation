
import time
import numpy as np
import cv2
import torch
import robosuite as suite

from robosuite.controllers import load_controller_config
from robosuite.utils import transform_utils as T

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import PolicyProcessorPipeline

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from environments.panda_lift_tray import PandaLiftTray

MODEL_ID = "lerobot/smolvla_libero"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TASK = "Pick up the cube from the table and place it inside the blue tray."
IMAGE_SIZE = 256
MAX_STEPS = 800
CONTROL_FREQ = 20
EXECUTE_ACTIONS = True

# Image processing
def process_image(image):
    image = np.asarray(image)
    image = cv2.rotate(image, cv2.ROTATE_180)
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = torch.from_numpy(image.copy()).permute(2, 0, 1)
    image = image.float() / 255.0
    return image

def show_camera_views(obs):
    agentview = cv2.rotate(obs["agentview_image"], cv2.ROTATE_180)
    wrist_view = cv2.rotate(obs["robot0_eye_in_hand_image"], cv2.ROTATE_180)

    agentview = cv2.resize(agentview, (512, 512))
    wrist_view = cv2.resize(wrist_view, (512, 512))

    cv2.imshow("Agent View - External Camera", cv2.cvtColor(agentview, cv2.COLOR_RGB2BGR))
    cv2.imshow("Wrist View - Panda Hand Camera", cv2.cvtColor(wrist_view, cv2.COLOR_RGB2BGR))

    cv2.waitKey(1)

# Robot State
def get_robot_state(obs):
    eef_position = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
    eef_quaternion = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
    eef_axis_angle = T.quat2axisangle(eef_quaternion).astype(np.float32)
    gripper_position = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).flatten()

    state = np.concatenate([
        eef_position,
        eef_axis_angle,
        gripper_position
    ])
    return state.astype(np.float32)

# Prepare observation for SmolVLA
def prepare_observation(obs):
    image_agentview = process_image(obs["agentview_image"])
    image_wrist = process_image(obs["robot0_eye_in_hand_image"])
    robot_state = get_robot_state(obs)

    observation = {
        "observation.images.image": image_agentview.unsqueeze(0),
        "observation.images.image2": image_wrist.unsqueeze(0),
        "observation.state": torch.from_numpy(robot_state).unsqueeze(0),
        "task": [TASK]
    }
    return observation

# SMOLVLA Action Prediction
def predict_action(policy, preprocessor, postprocessor, observation):

    # 1. Prepare observation
    model_input = preprocessor(observation)

    # 2. Predict normalized action
    with torch.inference_mode():
        normalized_action = policy.select_action(model_input)

    normalized_action_np = normalized_action.detach().cpu().numpy()

    # 3. Extract gripper output before postprocessing
    normalized_gripper = float(normalized_action_np.reshape(-1, 7)[0, -1])

    # 4. Apply postprocessor
    transition = {"action": normalized_action}
    processed_transition = postprocessor(transition)

    action = processed_transition["action"]

    if isinstance(action, torch.Tensor):
        action = action.detach().cpu().numpy()

    action = np.asarray(action, dtype=np.float32)
    action = action.reshape(-1, 7)[0]

    # 5. Print diagnostics
    print("\n========== ACTION DIAGNOSTICS ==========")

    print("Normalized 7D action:")
    print(np.round(normalized_action_np.reshape(-1, 7)[0], 4))

    print("\nPostprocessed 7D action:")
    print(np.round(action, 4))

    print("\nGripper before postprocessing:", normalized_gripper)
    print("Gripper after postprocessing:", float(action[-1]))

    print("========================================")

    # 6. Validate
    if not np.all(np.isfinite(action)):
        raise ValueError(f"Invalid action: {action}")

    return action


# Action conversion for OSC controller
def action_to_osc(action):
    action = np.asarray(action, dtype=np.float32).flatten()

    if action.shape != (7,):
        raise ValueError(f"Expected 7D action, got {action.shape}")

    osc_action = np.clip(action, -1.0, 1.0)
    return osc_action

def main():
    print("=" * 55)
    print("SMOLVLA + FRANKA PANDA + OSC_POSE")
    print("=" * 55)
    print("Device:", DEVICE)
    print("Model:", MODEL_ID)

    # Load SmolVLA model
    print("\nLoading SmolVLA...")
    policy = SmolVLAPolicy.from_pretrained(MODEL_ID)
    policy = policy.to(DEVICE)
    policy.eval()
    policy.reset()
    print("SmolVLA loaded.")

    # Load preprocessor and postprocessor
    print("\nLoading processors...")
    preprocessor = PolicyProcessorPipeline.from_pretrained(
        MODEL_ID,
        config_filename="policy_preprocessor.json"
    )
    postprocessor = PolicyProcessorPipeline.from_pretrained(
        MODEL_ID,
        config_filename="policy_postprocessor.json"
    )
    print("Processors loaded.")

    # Load OSC configuration
    print("\nLoading OSC_POSE controller...")
    controller_config = load_controller_config(default_controller="OSC_POSE")

    # Create environment
    print("\nCreating Franka Panda environment...")
    env = suite.make(
        env_name="PandaLiftTray",
        robots="Panda",
        controller_configs=controller_config,
        has_renderer=True,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=IMAGE_SIZE,
        camera_widths=IMAGE_SIZE,
        camera_depths=False,
        control_freq=CONTROL_FREQ,
        horizon=MAX_STEPS,
        ignore_done=True,
        reward_shaping=True
    )

    action_low, action_high = env.action_spec

    print("Action dimension:", env.action_dim)
    print("Action low:", action_low)
    print("Action high:", action_high)

    try:
        # Reset environment
        obs = env.reset()
        # Test gripper command +1
        for _ in range(20):
            action = np.zeros(env.action_dim)
            action[-1] = 1.0
            obs, reward, done, info = env.step(action)

        # Test gripper command -1
        for _ in range(20):
            action = np.zeros(env.action_dim)
            action[-1] = -1.0
            obs, reward, done, info = env.step(action)
        print("\nEnvironment initialized.")
        print("\nAvailable observations:")
        print(list(obs.keys()))

        # Inference loop
        print("\nStarting SmolVLA control loop...")
        print("Execution enabled:", EXECUTE_ACTIONS)

        for step in range(MAX_STEPS):
            show_camera_views(obs)
            observation = prepare_observation(obs)

            model_action = predict_action(
                policy,
                preprocessor,
                postprocessor,
                observation
            )

            robot_action = action_to_osc(model_action)

            print("\nStep:", step)
            print("SmolVLA action:")
            print(np.round(model_action, 4))
            print("OSC action:")
            print(np.round(robot_action, 4))

            if EXECUTE_ACTIONS:
                print("Model action:", model_action)
                print("Robot action:", robot_action)
                print("Gripper command:", robot_action[-1])
                obs, reward, done, info = env.step(robot_action)
                print("Reward:", reward)
                env.render()

                if done:
                    print("Episode finished.")
                    break
            else:
                env.render()
                time.sleep(0.05)

        print("\nControl loop finished.")

    finally:
        env.close()
        cv2.destroyAllWindows()
        print("\nEnvironment closed.")


if __name__ == "__main__":
    main()
