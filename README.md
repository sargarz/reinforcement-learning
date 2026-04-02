## WG1
### Env
All requirements mentioned in the doc are met for custom env. 

$$S = 16 \text{ (cat locations)} \times 7 \text{ (mouse steps)} = \mathbf{112} \text{ total states}$$
$$S \times A = 112 \times 4 = 448 < 600$$


### Important things to know for WG2
Dynamic Programming requires a perfect model of the environment: $$p(s', r | s, a)$$. I have pre-calculated this within the `_build_P()` method and stored them in `self.P`
* **How to use it:** loop through `self.P[state][action]`
* **Output format:** it returns `[(probability, next_state, reward, terminated)]`. (probability is always `1.0` since our environment is deterministic)

_Small note_: DP algorithms in WG2 do not interact with the step function, they only use self.P dictionary. Because self.P represents the true underlying MDP without the 50-step time limit, DP algorithms will solve for the optimal path assuming infinite time.

**Rewards & rules**
* **Winning:** +1.0 reward for catching the mouse (terminates episode)
* **Step Penalty:** -0.01 reward for every step (to force the algorithm to find the shortest path)
* **Walls:** if you try to move into a red fence/wall, you stay in the same state and still take the -0.01 step penalty
* **Terminal States:** if a state is already terminal, `env.P` says you stay in that exact state with a `0.0` reward. This prevents infinite reward loops when you code Value Iteration.

## WG2
### Policy Iteration Components
These helper functions implement the two main steps required for Policy Iteration in WG2.

### Bellman_expectation: 
Calculates the value of a state $s$ by looking one step ahead. It applies the Bellman Expectation Equation by summing over actions and transitions defined in env.P.

### Formula: 
$$v_{\pi}(s) = \sum_{a} \pi(a|s) \sum_{s', r} p(s', r | s, a) [r + \gamma v_{\pi}(s')]$$

### Policy_evaluation: 
Iteratively updates the Value Function $V$ for the current policy until it converges.

#### Convergence: 
The loop breaks when the maximum change $\Delta$ in value across all states is smaller than theta.$\newline$
Output: Returns the array V representing state values.$\newline$

### Policy_improvement: 
Updates the policy to be greedy while using $V$. $\newline$
It calculates Q-values for every action in every state and picks the argmax. $\newline$
Output: Returns a deterministic policy matrix (one-hot encoded) where policy[s, best_action] = 1.0.

### Still to do in `dp.py`
* Experimenting and plotting

### changes made

* added policy_iteration: i tied the evaluation and improvement functions into one loop to meet the full project requirements
* fixed value_iteration: i rewrote this to use the gym.env object and Bellman optimality equation. it now correctly reads transition probabilities from env.P
* standardized Outputs: both algorithms now return numpy arrays for state values and policies to work with the pygame loop and notebook plots
* improved termination: added logic to set future value to zero for terminal states, ensuring the cat finds the mouse correctly

### visualization (max)

* 2 functions in the benchmark file added --- the `make_value_board()` and `make_reward_prog()` functions
* the board is an ascii representation of the policy displaying the selected direction per space given a mouse location
* the rewards display both the sum reward and the reward per step - and you can input a number of seeds to test in different circumstances
* Started to make the jupyter notebook work --- initialized an environment and some basic code in order to visualize the work from weak 2

Please note that the given functions very easily show the same basic information for the following weeks. 

## WG3
### Monte Carlo algorithms
This workgroup implements Monte Carlo without exploring starts in `mc.py`.

### Part 1: Prediction (First-Visit MC)
`first_visit_mc_prediction_action_values(...)` estimates action values $Q(s,a)$ from sampled episodes under a fixed policy.

How it works:
* Generates full episodes with `env.reset()` and repeated `env.step(action)`
* Computes returns by walking backward through each episode
* Uses first-visit updates only (each `(state, action)` is updated once per episode)
* Updates using an incremental mean (no need to store full returns lists)

### Part 2: Control (On-policy $\epsilon$-greedy)
`mc_control_epsilon_greedy(...)` learns a policy while exploring.

How it works:
* Chooses random action with probability $\epsilon$, greedy action otherwise
* Updates $Q(s,a)$ using first-visit Monte Carlo returns
* Optionally decays $\epsilon$ over time for less exploration later
* Returns both learned `Q` and a `greedy_policy(state)` function

### Benchmark mode
Benchmarking logic is moved to `benchmark.py` via `run_dp_mc_benchmark(...)`.

In `gridworld.py`:
* Benchmark mode has been removed from the main execution path.
* The script now runs a single visual simulation by default.
* `control_policy = "mc"`, `"dp"`, or `"sarsa"` selects which learned policy controls the cat.

### Still to do in `dp.py`
* Additional parameter sweeps and plotting refinements.

## WG4

* Added a check ensuring the cat spawns at least 3 tiles away from the mouse
* Also added tracking of amount of steps cat took to find the mouse within the `info` dictionary
* Added SARSA Prediction and SARSA Control in `td.py`
* Bonus: Added $\epsilon$-decay logic. the agent explores heavily at the start and becomes progressively "greedier" as it learns, improving stability.
* updated the `__main__` block in `gridworld.py` to allow instant toggling between DP, **MC**, and SARSA for visual testing.

---
**TO DO:** Integrate and benchmark Q-learning results in the notebook report section.

## WG5
### Comparison and discussion (MC vs TD vs Random, DP as reference)


## Big TODO
* Report: Write **Abstract**
* Dynamic Programming section: include explanation + plots/policy outputs + brief interpretation.
* Monte Carlo section: include explanation of chosen MC variant + hyperparameters + plots/results.
* Temporal Difference section: include **SARSA and Q-learning** explanations, hyperparameters, and results.
* Comparison and Discussion section: compare **MC vs TD** with plots and discussion of strengths/limitations.
* Conclusion section: add final conclusions from results.
* Check everything
* Remove benchmark.py when finished!
* Make the rendering of the policy board look better and figure out whether it is behaving correctly