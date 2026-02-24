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
### To do in `dp.py`
* Policy Iteration (2 parts)
* Value Iteration
* Experimenting and plotting
