import numpy as np
from collections import defaultdict
from mc import _state_key 

def sarsa_prediction(env, policy, num_episodes, alpha=0.1, discount_factor=1.0, max_steps=100):
    """
    TD(0) Prediction for action values (SARSA prediction), WG4.
    Evaluates a given policy using the SARSA update rule.
    """
    n_actions = env.action_space.n
    Q = defaultdict(lambda: np.zeros(n_actions))
    state_to_key = _state_key

    for _ in range(num_episodes):
        state, _ = env.reset()
        state_key = state_to_key(state)
        
        # Sarsa requires us to pick the first action before entering the step loop
        action = int(policy(state))

        for _ in range(max_steps):
            # Take a step
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state_key = state_to_key(next_state)
            done = terminated or truncated

            # Choose the next action according to our policy
            next_action = int(policy(next_state))

            # If the episode terminated, the future value is strictly 0
            next_q = 0.0 if terminated else Q[next_state_key][next_action]

            # TD Update rule
            td_target = reward + discount_factor * next_q
            td_error = td_target - Q[state_key][action]
            Q[state_key][action] += alpha * td_error

            if done:
                break
                
            # Step forward to the next state and action
            state_key = next_state_key
            action = next_action

    return Q

def sarsa_control_epsilon_greedy(env, num_episodes, alpha=0.1, epsilon=0.1, discount_factor=1.0, max_steps=100, epsilon_decay=None, min_epsilon=0.01, seed=None):
    """
    On-policy SARSA control (TD(0)), WG4.
    Finds the optimal epsilon-greedy policy.
    """
    n_actions = env.action_space.n
    rng = np.random.default_rng(seed)
    Q = defaultdict(lambda: np.zeros(n_actions))
    state_to_key = _state_key
    
    current_epsilon = float(epsilon)
    
    def choose_action(state_key):
        if rng.random() < current_epsilon:
            return int(rng.integers(n_actions))
        return int(np.argmax(Q[state_key]))

    for _ in range(num_episodes):
        state, _ = env.reset()
        state_key = state_to_key(state)
        action = choose_action(state_key)
        
        for _ in range(max_steps):
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state_key = state_to_key(next_state)
            done = terminated or truncated
            
            # Sarsa chooses the next action before updating
            next_action = choose_action(next_state_key)
            next_q = 0.0 if terminated else Q[next_state_key][next_action]
            
            td_target = reward + discount_factor * next_q
            td_error = td_target - Q[state_key][action]
            Q[state_key][action] += alpha * td_error
            
            if done:
                break
                
            state_key = next_state_key
            action = next_action
            
        # Bonus points: epsilon decay?
        if epsilon_decay is not None:
            current_epsilon = max(min_epsilon, current_epsilon * epsilon_decay)
            
    def greedy_policy(state):
        state_key = _state_key(state)
        return int(np.argmax(Q[state_key]))
        
    return Q, greedy_policy


from collections import defaultdict
# automatically creates a default value for missing keys, so the code can use new states without manual initialization and checking!
import numpy as np


def q_learning_td_control(env, num_episodes, gamma, epsilon, alpha=0.1):
    """
    :param env: gridworld environment
    :param num_episodes: number of episodes
    :param gamma: discount factor (dictates how important future decisions are)
    :param epsilon: parameter epsilon greedy policy (behavior policy)
    :param alpha: step size (per Q value update)
    :return: optimal state-action (Q) policy.
    """

    def epsilon_greedy_action(q, state, e, env_):
        """

        :param q: Q_values
        :param state: current state
        :param e: epsilon value (usually small)
        :param env_: current environment
        :return: either return a random sample action or an action taking the greedy action.
        """
        if np.random.rand() < e:
            return env.action_space.sample()

        else:
            return np.argmax(q[state, :])

    Q = np.zeros((env.obervation_space.n, env.action_space.n))

    for episode in range(num_episodes):
        S, _ = env.reset()

        while not done:
            action = epsilon_greedy_action(Q, S, epsilon, env)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            #Q learning equation:
            Q[S, action] = Q[S, action] + alpha * (reward + gamma * (np.max(Q[next_state, :]) - Q[S, action]))
            S = next_state

    def greedy_policy(state):
        """

        :param state: current state
        :return: greedy policy action based on learned Q_values
        """
        return np.argmax(Q[state, :])

    return Q, greedy_policy