import numpy as np
# automatically creates a default value for missing keys, so the code can use new states without manual initialization and checking!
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
    cumulative_rewards = []
    values_per_ep = []
    
    current_epsilon = float(epsilon)
    
    def choose_action(state_key):
        if rng.random() < current_epsilon:
            return int(rng.integers(n_actions))
        return int(np.argmax(Q[state_key]))

    for _ in range(num_episodes):
        state, _ = env.reset()
        state_key = state_to_key(state)
        action = choose_action(state_key)
        total_reward = 0.0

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
            total_reward += reward

            if done:
                break
                
            state_key = next_state_key
            action = next_action

        cumulative_rewards.append(total_reward)
        values_per_ep.append(Q.copy())
        # Bonus points: epsilon decay?
        if epsilon_decay is not None:
            current_epsilon = max(min_epsilon, current_epsilon * epsilon_decay)
            
    def greedy_policy(state):
        state_key = _state_key(state)
        return int(np.argmax(Q[state_key]))
        
    return Q, greedy_policy, cumulative_rewards, values_per_ep

def q_learning_td_control(
    env,
    num_episodes,
    gamma,
    epsilon,
    alpha=0.1,
    max_steps=100,
    epsilon_decay=None,
    min_epsilon=0.01,
    seed=None,
):
    """
    Off-policy Q-learning control (TD(0)).

    Args:
        env: Environment with reset/step and discrete action space.
        num_episodes: Number of episodes.
        gamma: Discount factor.
        epsilon: Initial epsilon for behavior policy.
        alpha: Learning rate.
        max_steps: Max steps per episode.
        epsilon_decay: Optional multiplicative epsilon decay per episode.
        min_epsilon: Minimum epsilon when decay is enabled.
        seed: RNG seed.

    Returns:
        Q: defaultdict mapping state -> action-value array.
        greedy_policy: callable(state) -> greedy action under Q.
    """
    n_actions = env.action_space.n
    rng = np.random.default_rng(seed)
    Q = defaultdict(lambda: np.zeros(n_actions))
    state_to_key = _state_key
    cumulative_rewards = []
    values_per_ep = []

    current_epsilon = float(epsilon)

    def choose_action(state_key, e):
        if rng.random() < e:
            return int(rng.integers(n_actions))
        return int(np.argmax(Q[state_key]))

    for _ in range(num_episodes):
        state, _ = env.reset()
        state_key = state_to_key(state)
        total_reward = 0.0

        for _ in range(max_steps):
            action = choose_action(state_key, current_epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state_key = state_to_key(next_state)
            done = terminated or truncated

            next_q_max = 0.0 if terminated else float(np.max(Q[next_state_key]))
            td_target = reward + gamma * next_q_max
            td_error = td_target - Q[state_key][action]
            Q[state_key][action] += alpha * td_error
            total_reward += reward
            if done:
                break

            state_key = next_state_key

        cumulative_rewards.append(total_reward)
        values_per_ep.append(Q.copy())
        if epsilon_decay is not None:
            current_epsilon = max(min_epsilon, current_epsilon * epsilon_decay)

    def greedy_policy(state):
        state_key = state_to_key(state)
        return int(np.argmax(Q[state_key]))

    return Q, greedy_policy, cumulative_rewards, values_per_ep