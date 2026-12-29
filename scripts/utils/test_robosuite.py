
import robosuite as suite
import numpy as np

env = suite.make(
    env_name="Lift",
    robots="Panda",
    has_renderer=True,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    control_freq=20,
    horizon=1000,
    ignore_done=True,
)

try:
    print("Environment created successfully")

    obs = env.reset()

    # Inspect action space
    low, high = env.action_spec

    print("\nAction dimension:", len(low))
    print("Action lower limits:", low)
    print("Action upper limits:", high)

    # Inspect observations
    print("\nObservation keys and shapes:")

    for key, value in obs.items():
        if isinstance(value, np.ndarray):
            print(key, value.shape)

    # Zero-action simulation
    for step in range(1000):

        action = np.zeros(env.action_dim)

        obs, reward, done, info = env.step(action)

        env.render()

finally:
    env.close()
