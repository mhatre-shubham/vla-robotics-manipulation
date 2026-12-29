
import robosuite as suite
import cv2
import numpy as np

from robosuite.controllers import load_composite_controller_config

config = load_composite_controller_config(
    controller="BASIC",
    robot="Panda"
)

env = suite.make(
    env_name="Lift",
    robots="Panda",
    controller_configs=config,

    has_renderer=True,
    has_offscreen_renderer=True,

    use_camera_obs=True,
    camera_names=["agentview", "robot0_eye_in_hand"],
    camera_heights=256,
    camera_widths=256,

    control_freq=20,
    horizon=1000,
    ignore_done=True,
)

try:
    obs = env.reset()

    # Display observation variable names
    print("\n========== OBSERVATION VARIABLES ==========")

    for key, value in obs.items():
        print(f"{key:35s} shape={np.shape(value)}  dtype={np.asarray(value).dtype}")

    # Display action-space information
    action_low, action_high = env.action_spec

    action = np.zeros_like(action_low)

    print("\n========== ACTION VARIABLES ==========")
    print("action")

    print("\nAction shape:", action.shape)
    print("Action space dimensions:", action_low.shape)

    print("\n========== RUNNING SIMULATION ==========")

    while True:

        # Get camera images
        agentview = obs["agentview_image"]
        wrist_camera = obs["robot0_eye_in_hand_image"]

        # Convert RGB to BGR
        agentview = cv2.cvtColor(
            agentview, cv2.COLOR_RGB2BGR
        )

        wrist_camera = cv2.cvtColor(
            wrist_camera, cv2.COLOR_RGB2BGR
        )

        # Display cameras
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
