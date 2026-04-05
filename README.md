# Cat and Mouse: Reinforcement Learning GridWorld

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
