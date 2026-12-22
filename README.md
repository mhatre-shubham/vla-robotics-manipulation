# Vision-Language-Action Models for Robotic Manipulation

This project uses **SmolVLA** to control a simulated **Franka Panda** robot for language-guided grasping and pick-and-place. The policy takes a natural-language instruction and robot observations as input and predicts actions that are executed through the robot controller in simulation.

## Demo

<p align="center">
  <img src="assets/VLA_Robotics.gif" width="1300" alt="VLA Robotics"/>
</p>

## Project Details

- **Simulation and control:** Built a grasping and pick-and-place application in **robosuite** with the **MuJoCo** physics engine. Integrated the SmolVLA policy with the Franka Panda controller to execute predicted actions in simulation.
- **Demonstration collection:** Collected expert demonstrations in simulation and used **LeRobot** to prepare observations and actions for training.
- **Model fine-tuning:** Fine-tuned the pretrained **SmolVLA** model in **Python** for the task-specific observation and action spaces.
- **Language-conditioned execution:** Ran the fine-tuned policy in simulation to demonstrate how natural-language instructions guide robotic manipulation.

## Repository Status

The GIF above shows the fine-tuned SmolVLA policy performing a pick-and-place task in simulation. Source code and setup instructions are coming soon.
