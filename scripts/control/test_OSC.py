
import robosuite as suite

# Load OSC_POSE controller configuration
controller_config = suite.load_controller_config(
    default_controller="OSC_POSE"
)

print("OSC controller configuration:")
print(controller_config)

# Create Panda Lift environment with OSC
env = suite.make(
    env_name="Lift",
    robots="Panda",
    controller_configs=controller_config,
    has_renderer=True,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    control_freq=20,
    horizon=1000,
    ignore_done=True,
)

try:
    obs = env.reset()

    print("\nEnvironment initialized with OSC_POSE")

    print("Action dimension:", env.action_dim)
    print("Action ccc:", env.action_spec)

    for step in range(1000):

        # Initially send zero Cartesian commands
        action = env.action_spec[0] * 0

        obs, reward, done, info = env.step(action)

        env.render()

finally:
    env.close()
