Running the gridworld shows a pop up window, where the cat tries to catch the mouse with a range of 50 steps

## Grid
3x3 grid because:
A x S < 600 rule (4 x 81 = 324)

4x4 grid wouldn't work:
- The cat has 16 possible spots
- The mouse has 16 possible spots
- Total possible states (S) = 16 x 16 = 256 states.
- You have 4 actions (A)
- A x S = 4 x 256 = 1024

## Use automated mouse movements, instead of same agent behaviour as the cat:
- The required algorithms (DP, MC, TD) are designed for one learner and cannot handle a second learning agent
- Automating the mouse ensures the environment's rules stay fixed, allowing the cat to actually converge on a solution.
- Hardcoding the mouse's movement maintains the fixed probabilities, needed specifically for the Dynamic Programming part

## Important for WG2
Dynamic Programming requires a function to compute the transition probabilities $p(s',r|s,a)$ because these algorithms need perfect knowledge of the environment's dynamics. Since the mouse currently moves stochastically, we must either simplify it to be deterministic or add a function that explicitly calculates the mathematical probabilities for every possible next state. Probably a simple transition where the mouse always moves to a specific spot is the easiest.

## To-do list from WG3
- Change the grid to 4 x 4.
- Add 4 walls into the grid.
- Make a deterministic mouse path.
- Make a cat agent.