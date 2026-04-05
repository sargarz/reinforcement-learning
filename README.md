# Cat and Mouse: Reinforcement Learning Gridworld

This project implements a custom 4x4 GridWorld environment using the Gymnasium framework. It serves as a comparative study of various Reinforcement Learning (RL) algorithms, specifically Dynamic Programming, Monte Carlo, and Temporal Difference methods, to solve a dynamic path-finding problem.

## Project Overview

In this environment, an agent (the cat) must navigate around walls to catch a moving target (the mouse). The mouse follows a deterministic path from the bottom-left corner toward a piece of cheese in the top-right corner.

* **Grid Size:** 4x4
* **State Space:** 112 possible states (16 cat positions $\times$ 7 mouse steps)
* **Action Space:** 4 discrete actions (Up, Down, Left, Right)
* **Total State-Action Complexity:** 448 (Satisfying the $< 600$ assignment constraint)
* **Reward Structure:** +1.0 for catching the mouse, -0.01 penalty for each step taken. Max steps per episode is 50.

## Algorithms Implemented

* **Model-Based (Dynamic Programming):**
  * Policy Iteration
  * Value Iteration
* **Model-Free (Monte Carlo):**
  * On-policy $\epsilon$-greedy Monte Carlo Control
* **Model-Free (Temporal Difference):**
  * SARSA (On-policy TD Control)
  * Q-Learning (Off-policy TD Control)

## File Structure

* `main.ipynb`: The primary Jupyter Notebook containing the full report, algorithm executions, and visualizations.
* `gridworld.py`: Contains the custom Gymnasium environment (`CatAndMouse-v0`) and Pygame rendering logic.
* `dp.py`: Implementation of Policy Iteration and Value Iteration.
* `mc.py`: Implementation of the Monte Carlo control algorithm.
* `td.py`: Implementation of SARSA and Q-Learning algorithms.
* `random_agent.py`: A baseline agent that takes random actions.
* `plots.py` & `benchmark.py`: Helper functions for generating performance graphs and policy matrices.
* `requirements.txt`: List of required Python packages.
* `sprites/`: Directory containing the visual assets (`cat2.png`, `mouse2.png`, `cheese2.png`, `floor.png`).


## Usage
Install the required dependencies:

```bash
pip install -r requirements.txt
```
To view the report and training results, open main.ipynb in Jupyter Notebook

Alternatively, you can test the algorithms visually by running the environment script directly in your terminal:
```bash
python gridworld.py
```
(You can toggle the `control_policy` variable at the bottom of `gridworld.py` to watch the cat run using DP, MC, or SARSA).
