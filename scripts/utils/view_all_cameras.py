
import robosuite as suite
import cv2
import numpy as np

from robosuite.controllers import load_controller_config

# Configuration
CAMERA_NAMES = ["frontview"]

IMAGE_WIDTH = 512
IMAGE_HEIGHT = 512
CONTROL_FREQ = 20
HORIZON = 1000

# Discover available cameras

def discover_cameras():

    config = load_controller_config(
        default_controller="OSC_POSE"
    )

    env = suite.make(
        env_name="Lift",
        robots="Panda",
        controller_configs=config,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=CONTROL_FREQ,
        horizon=HORIZON,
    )

    try:
        env.reset()
        model = env.sim.model
        available = []

        print("\n========== MUJOCO CAMERAS ==========")

        for i in range(model.ncam):
            name = model.camera_id2name(i)
            if name:
                available.append(name)
                print(f"{i}: {name}")

        return available

    finally:
        env.close()


# Create environment
def create_environment(cameras):

    config = load_controller_config(
        default_controller="OSC_POSE"
    )

    env = suite.make(
        env_name="Lift",
        robots="Panda",
        controller_configs=config,

        has_renderer=True,
        has_offscreen_renderer=True,

        use_camera_obs=True,

        camera_names=cameras,
        camera_heights=IMAGE_HEIGHT,
        camera_widths=IMAGE_WIDTH,

        control_freq=CONTROL_FREQ,
        horizon=HORIZON,
        ignore_done=True,
    )

    return env

def display_cameras(obs, cameras):
    for name in cameras:
        key = name + "_image"
        if key not in obs:
            continue

        image = np.asarray(obs[key])

        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        cv2.imshow(name.upper(), image)


def main():
    env = None
    try:

        # Discover actual camera names
        available = discover_cameras()

        print("\n========== REQUESTED CAMERAS ==========")
        cameras = [
            name for name in CAMERA_NAMES
            if name in available
        ]

        for name in CAMERA_NAMES:
            if name in cameras:
                print(f"[FOUND] {name}")
            else:
                print(f"[NOT FOUND] {name}")

        if not cameras:
            raise RuntimeError(
                "None of the requested cameras exist."
            )

        # Create environment with selected cameras
        env = create_environment(cameras)
        obs = env.reset()
        print("\n========== CAMERA OBSERVATIONS ==========")

        for name in cameras:
            key = name + "_image"
            if key in obs:
                print(name, obs[key].shape)

        # Zero action
        action = np.zeros(env.action_dim)

        print("\nSimulation running.")
        print("Press Q to exit.")

        while True:

            # Display all three views
            display_cameras(obs, cameras)

            # Advance simulation
            obs, reward, done, info = env.step(action)

            # Native Robosuite viewer
            env.render()

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("Simulation interrupted.")

    finally:

        cv2.destroyAllWindows()

        if env is not None:
            env.close()

        print("Environment closed.")


if __name__ == "__main__":
    main()