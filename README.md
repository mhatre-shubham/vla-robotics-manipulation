# Vision-Language-Action Models for Robotic Manipulation

This project uses SmolVLA to control a simulated Franka Panda robot for language-guided grasping and pick-and-place. The policy takes a natural-language instruction and robot observations as input and predicts actions that are executed through the robot controller. The current task is to pick up a cube from a table and place it inside a tray.

## Demo
The following demonstrations show SmolVLA performing language-conditioned pick-and-place manipulation with the Franka Panda robot.

<table>
  <tr>
    <td align="center">
      <img src="assets/smolvla_demo_1.gif" width="350" alt="SmolVLA Demo 1">
    </td>
    <td align="center">
      <img src="assets/smolvla_demo_2.gif" width="350" alt="SmolVLA Demo 2">
    </td>
  </tr>
</table>

## Overview
This repository brings together the core components of a language-conditioned manipulation workflow:
1. Environment design - Custom Franka Panda manipulation environment with a tray and configurable cube and tray position randomization.
2. Demonstration generation - Scripted expert behaviour produces synchronized camera, robot-state, action, and language data in the LeRobot dataset format.
3. Policy integration - SmolVLA consumes two camera views, robot state, and a natural-language task instruction.
4. Action execution - Policy actions are post-processed and sent to the Panda through robosuite's Cartesian OSC pose controller.
5. Evaluation - Checks successful placement by verifying that the cube is inside the tray.

## Observation and Action Interfaces

### Observations

| Input | Representation | Description |
|---|---|---|
| External camera | RGB | Third-person workspace view |
| Wrist camera | RGB | Eye-in-hand view |
| Robot state | 8D float vector | End-effector position, axis-angle orientation, and gripper positions |
| Task instruction | Text | Natural-language manipulation instruction |

**Robot state:**
```text
[x, y, z, ax, ay, az, g1, g2]
```

**Actions:**
The policy outputs a 7D action vector representing Cartesian translation, rotation, and gripper control:
```text
[dx, dy, dz, drx, dry, drz, gripper]
```
## Getting Started

Follow these steps to set up the project and run the simulation.

### 1. Clone the Repository
```bash
git clone https://github.com/mhatre-shubham/vla-robotics-manipulation.git
cd vla-robotics-manipulation
```

### 2. Set Up the Environment
Create and activate a Python virtual environment, then install the required dependencies.
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 3. Verify the Simulation
Run the Robosuite test script to verify that the simulation environment is configured correctly.
```bash
python scripts/utils/test_robosuite.py
python scripts/utils/view_all_cameras.py
```

### 4. Collect Expert Demonstrations
Expert demonstrations are generated using a scripted expert controller.
```bash
python scripts/data_collection/collect_expert_demonstrations.py
```

### 5. Fine-tune SmolVLA

Fine-tune the pretrained SmolVLA policy using the collected LeRobot demonstration dataset.

The training uses the pretrained `lerobot/smolvla_libero` checkpoint with action-expert-only fine-tuning, keeping the vision-language model frozen.

```bash
lerobot-train \
    --policy.path=lerobot/smolvla_libero \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --policy.train_expert_only=true \
    --dataset.repo_id=local/panda_lift_tray \
    --dataset.root=./datasets/panda_lift_tray \
    --rename_map='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
    --batch_size=8 \
    --steps=10000 \
    --save_freq=2000 \
    --output_dir=outputs/smolvla_panda_tray \
    --job_name=smolvla_panda_tray
```

The trained model and corresponding LeRobot processor configurations are saved in the output directory.

### 6. Run SmolVLA Inference
Execute the inference script to evaluate the fine-tuned SmolVLA policy in the simulation.
```bash
python scripts/smolvla/inference_smolvla.py
```

**Note:** SmolVLA inference requires a compatible fine-tuned checkpoint and the corresponding LeRobot processor configurations for the target manipulation task.

## References

- [SmolVLA Model](https://huggingface.co/lerobot/smolvla_libero)
- [LeRobot Documentation](https://huggingface.co/docs/lerobot)
- [LeRobot GitHub Repository](https://github.com/huggingface/lerobot)
- [robosuite Documentation](https://robosuite.ai/)
- [MuJoCo Documentation](https://mujoco.readthedocs.io/)