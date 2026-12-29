
import robosuite as suite
import numpy as np
import cv2

from robosuite.controllers import load_composite_controller_config

# Load controller configuration
config = load_composite_controller_config(
    controller="BASIC",
    robot="Panda"
)

# Create environment
env = suite.make(
    env_name="Lift",
    robots="Panda",
    controller_configs=config,

    has_renderer=True,
    has_offscreen_renderer=True,

    use_camera_obs=True,
    camera_names=[
        "agentview",
        "robot0_eye_in_hand"
    ],
    camera_heights=256,
    camera_widths=256,

    control_freq=20,
    horizon=1000,
    ignore_done=True,
)

try:
    # Reset environment
    obs = env.reset()

    # Print all observation names and shapes
    print("\n========== OBSERVATIONS ==========")

    for key, value in obs.items():
        print(f"{key}: {np.asarray(value).shape}")

    # Extract robot state
    robot_state = {
        "joint_positions": obs["robot0_joint_pos"],
        "joint_velocities": obs["robot0_joint_vel"],
        "eef_position": obs["robot0_eef_pos"],
        "eef_orientation": obs["robot0_eef_quat"],
        "gripper_position": obs["robot0_gripper_qpos"],
    }

    print("\n========== ROBOT STATE ==========")

    for name, value in robot_state.items():
        print(f"{name}: {np.asarray(value).shape}")

    # Extract camera observations
    images = {
        "agentview": obs["agentview_image"],
        "wrist_camera": obs["robot0_eye_in_hand_image"],
    }

    print("\n========== CAMERA OBSERVATIONS ==========")

    for name, image in images.items():
        print(f"{name}: {image.shape}")

    # Inspect action space
    action_low, action_high = env.action_spec
    action = np.zeros_like(action_low)

    print("\n========== ACTION INFORMATION ==========")
    print("Action shape:", action.shape)

    # Simulation loop
    print("\nSimulation running. Press Q to exit.")

    while True:

        agentview = cv2.cvtColor(
            obs["agentview_image"],
            cv2.COLOR_RGB2BGR
        )

        wrist_camera = cv2.cvtColor(
            obs["robot0_eye_in_hand_image"],
            cv2.COLOR_RGB2BGR
        )

        cv2.imshow("Agent View", agentview)
        cv2.imshow("Panda Wrist Camera", wrist_camera)

        # Send zero action
        obs, reward, done, info = env.step(action)

        env.render()

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cv2.destroyAllWindows()
    env.close()
