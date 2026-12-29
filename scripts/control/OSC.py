
import numpy as np
import robosuite as suite
from robosuite.controllers import load_composite_controller_config

# 1. Load OSC controller configuration
config = load_composite_controller_config(
    controller="BASIC",
    robot="Panda"
)

# 2. Create environment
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


def test_gripper(value, steps=50):

    action = np.zeros(env.action_dim)

    # Keep arm pose unchanged
    action[:6] = 0.0

    # Gripper command
    action[6] = value

    print(f"Gripper command: {value}")

    for _ in range(steps):
        obs, reward, done, info = env.step(action)
        env.render()

input("Press ENTER to OPEN gripper")
test_gripper(-1.0)

input("Press ENTER to CLOSE gripper")
test_gripper(1.0)

try:
    obs = env.reset()
    robot = env.robots[0]

    print("Panda initialized successfully")
    print("Action dimension:", env.action_dim)

    # 3. Orientation test function
    def test_rotation(axis, value, steps=50):

        action = np.zeros(env.action_dim)

        # No Cartesian translation
        action[0:3] = 0.0

        # Rotation command
        action[3 + axis] = value

        # No gripper movement
        action[6] = 0.0

        print("\nInitial EE orientation:")
        print(robot._hand_quat)

        for _ in range(steps):
            obs, reward, done, info = env.step(action)
            env.render()

        print("\nFinal EE orientation:")
        print(robot._hand_quat)

    # 4. Roll: rotation around X
    input("\nPress ENTER to test ROLL (X)")
    test_rotation(axis=0, value=0.2)

    # 5. Pitch: rotation around Y
    input("\nPress ENTER to test PITCH (Y)")
    test_rotation(axis=1, value=0.2)

    # 6. Yaw: rotation around Z
    input("\nPress ENTER to test YAW (Z)")
    test_rotation(axis=2, value=0.2)

    print("\nAll orientation tests completed.")

finally:
    env.close()
