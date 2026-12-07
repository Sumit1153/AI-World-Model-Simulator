# AI World Model Simulator

## Project Overview

AI World Model Simulator is a Python-based Artificial Intelligence project that uses PyTorch and Neural Networks to learn robot movement in a grid environment.

The robot learns to predict its next position based on its current position, goal, action, and obstacle map.

The system uses these predictions to select actions and navigate toward the target while avoiding obstacles.

## Project Objectives

- Build a simulated robot environment.
- Generate training data for robot movement.
- Train a neural network using PyTorch.
- Predict the robot's next position.
- Implement AI-based action selection.
- Visualize the robot's movement and path.

## Technologies Used

- Python
- PyTorch
- NumPy
- Matplotlib

## Main Features

1. 8×8 grid-based robot environment.
2. Neural network-based world model.
3. Next-state prediction.
4. AI path planning using predicted positions.
5. Obstacle avoidance through environment validation.
6. Graphical simulation of the robot's path.

## Model Configuration

| Parameter | Value |
|---|---|
| Grid Size | 8 × 8 |
| Training Samples | 5,000 |
| Input Features | 72 |
| Hidden Layers | 128, 128 |
| Output Features | 2 |
| Epochs | 30 |
| Optimizer | Adam |
| Loss Function | MSE |

## Simulation Result

The robot successfully navigated from starting position `(1,1)` to the goal `(6,6)` while avoiding obstacles.

Total movements: 10.

## Future Improvements

- Reinforcement Learning
- Multi-step planning
- Dynamic obstacles
- Improved prediction accuracy
- Advanced model-predictive control