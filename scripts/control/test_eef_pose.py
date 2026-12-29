
import numpy as np
import robosuite as suite
from robosuite.controllers import load_composite_controller_config

# Load OSC controller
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
    has_offscreen_renderer=False,
    use_camera_obs=False,
    control_freq=20,
    horizon=1000,
    ignore_done=True,
)

def print_ee_pose(robot):

    position = robot.sim.data.site_xpos[
        robot.eef_site_id["right"]
    ]

    quaternion = robot.sim.data.site_xmat[
        robot.eef_site_id["right"]
    ].reshape(3, 3)

    print("\nEnd-Effector Position:")
    print(f"X: {position[0]:.4f} m")
    print(f"Y: {position[1]:.4f} m")
    print(f"Z: {position[2]:.4f} m")

    print("\nEnd-Effector Rotation Matrix:")
    print(quaternion)

try:

    obs = env.reset()
    robot = env.robots[0]
    controller = robot.part_controllers["right"]

    print("Input minimum:", controller.input_min)
    print("Input maximum:", controller.input_max)

    print("Output minimum:", controller.output_min)
    print("Output maximum:", controller.output_max)

    print("Initial end-effector pose:")
    print_ee_pose(robot)

    input("\nPress ENTER to move along X")

    action = np.zeros(env.action_dim)
    action[0] = 0.2

    for _ in range(50):
        obs, reward, done, info = env.step(action)
        env.render()

    print("\nAfter X movement:")
    print_ee_pose(robot)

    input("\nPress ENTER to move along Z")

    action = np.zeros(env.action_dim)
    action[2] = 0.2

    for _ in range(50):
        obs, reward, done, info = env.step(action)
        env.render()

    print("\nAfter Z movement:")
    print_ee_pose(robot)

finally:
    env.close()