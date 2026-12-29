
import time
import numpy as np
import robosuite as suite
from robosuite.controllers import load_controller_config


# Configuration
CONTROL_FREQ = 20
STEPS_PER_TEST = 60

# Robosuite OSC controller
controller_config = load_controller_config(
    default_controller="OSC_POSE"
)


# Helper functions
def print_gripper_state(obs, command):

    print(f"\nGripper command: {command}")

    if "robot0_gripper_qpos" in obs:
        print(
            "Gripper joint positions:",
            obs["robot0_gripper_qpos"]
        )

    if "robot0_gripper_qvel" in obs:
        print(
            "Gripper joint velocities:",
            obs["robot0_gripper_qvel"]
        )

def execute_gripper_command(env, obs, command, label):

    print("\n" + "=" * 55)
    print(label)
    print("Command:", command)
    print("=" * 55)

    # Hold the current robot end-effector pose
    action = np.zeros(env.action_dim)

    # Last action dimension controls the gripper
    action[-1] = command

    for step in range(STEPS_PER_TEST):

        obs, reward, done, info = env.step(action)

        # Render simulation
        env.render()

        if step % 10 == 0:
            print(
                f"Step {step}: ",
                end=""
            )
            print_gripper_state(obs, command)

    return obs

# Main
def main():

    print("\nStarting Panda Gripper Test")

    env = suite.make(
        env_name="Lift",
        robots="Panda",
        controller_configs=controller_config,

        has_renderer=True,
        has_offscreen_renderer=False,

        use_camera_obs=False,

        control_freq=CONTROL_FREQ,
        horizon=1000,

        ignore_done=True,
        reward_shaping=False
    )

    try:

        # Print action dimensions
        action_low, action_high = env.action_spec

        print("\nAction dimension:", env.action_dim)
        print("Action low:", action_low)
        print("Action high:", action_high)

        # Reset environment
        obs = env.reset()

        print("\nEnvironment reset completed.")

        time.sleep(2)

        # Test 1: Open gripper
        obs = execute_gripper_command(
            env,
            obs,
            command=-1.0,
            label="TEST 1: OPEN GRIPPER"
        )
        time.sleep(10)

        # Test 2: Close gripper
        obs = execute_gripper_command(
            env,
            obs,
            command=1.0,
            label="TEST 2: CLOSE GRIPPER"
        )
        time.sleep(10)

        # Test 3: Open gripper again
        obs = execute_gripper_command(
            env,
            obs,
            command=-1.0,
            label="TEST 3: OPEN GRIPPER AGAIN"
        )
        time.sleep(10)
        print("\n" + "=" * 55)
        print("GRIPPER TEST COMPLETED")
        print("=" * 55)

    finally:

        env.close()
        print("\nEnvironment closed.")


if __name__ == "__main__":
    main()