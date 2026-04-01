from collections import defaultdict
# automatically creates a default value for missing keys, so the code can use new states without manual initialization and checking!
import numpy as np


def _state_key(state):
    """Convert a state to a hashable dictionary key."""
    if isinstance(state, np.integer):
        return int(state)
    if isinstance(state, (int, str, tuple)):
        return state
    if isinstance(state, np.ndarray):
        if state.ndim == 0:
            return state.item()
        return tuple(state.ravel())
    if isinstance(state, list):
        return tuple(state)
    return state


def _epsilon_greedy_action(Q, state_key, epsilon, n_actions, rng):
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    return int(np.argmax(Q[state_key]))


def first_visit_mc_prediction_action_values(env,policy,num_episodes,discount_factor=1.0,max_steps=100,):
    """
    First-visit Monte Carlo prediction (without exploring starts) for action values.

    Args:
        env: Environment with reset/step and discrete action space.
        policy: Callable that maps state -> action.
        num_episodes: Number of episodes.
        discount_factor: Gamma in [0, 1].
        max_steps: Max steps per episode.

    Returns:
        Q: defaultdict mapping state -> action-value array.
    """
    n_actions = env.action_space.n
    Q = defaultdict(lambda: np.zeros(n_actions))
    N = defaultdict(lambda: np.zeros(n_actions, dtype=np.int32))

    state_to_key = _state_key
    gamma = discount_factor

    for _ in range(num_episodes):
        episode = []
        state, _ = env.reset()

        for _ in range(max_steps):
            state_key = state_to_key(state)
            action = int(policy(state))
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode.append((state_key, action, reward))
            state = next_state
            if done:
                break

        G = 0.0
        visited_state_actions = set()
        for t in range(len(episode) - 1, -1, -1):
            state_key, action, reward = episode[t]
            G = gamma * G + reward
            if (state_key, action) in visited_state_actions:
                continue
            visited_state_actions.add((state_key, action))
            counts_for_state = N[state_key]
            counts_for_state[action] += 1
            count = counts_for_state[action]
            values_for_state = Q[state_key]
            # Incremental mean update to avoid separate sum/count dictionaries.
            values_for_state[action] += (G - values_for_state[action]) / count

    return Q


def mc_control_epsilon_greedy(env,num_episodes,epsilon=0.1,discount_factor=1.0,max_steps=100,epsilon_decay=None,min_epsilon=0.01,seed=None):
    """
    On-policy first-visit Monte Carlo control without exploring starts.

    The behavior policy is epsilon-greedy with respect to Q.

    Returns:
        A tuple: (Q, greedy_policy, cumulative_rewards, values_per_ep)
        Q: defaultdict mapping state -> action-value array.
        greedy_policy: callable(state) -> greedy action under Q.
        cumulative_rewards: list of cumulative reward for each episode
        values_per_ep: list of dictionaries containing the value for each episode

    """
    n_actions = env.action_space.n
    rng = np.random.default_rng(seed)

    Q = defaultdict(lambda: np.zeros(n_actions))
    N = defaultdict(lambda: np.zeros(n_actions, dtype=np.int32))

    state_to_key = _state_key
    choose_action = _epsilon_greedy_action
    gamma = discount_factor
    cumulative_rewards = []
    values_per_ep = []

    current_epsilon = float(epsilon)

    for _ in range(num_episodes):
        episode = []
        state, _ = env.reset()

        for _ in range(max_steps):
            state_key = state_to_key(state)
            action = choose_action(Q, state_key, current_epsilon, n_actions, rng)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode.append((state_key, action, reward))
            state = next_state
            if done:
                break
        total_reward = 0.0
        G = 0.0
        visited_state_actions = set()
        for t in range(len(episode) - 1, -1, -1):
            state_key, action, reward = episode[t]
            total_reward += reward
            G = gamma * G + reward
            if (state_key, action) in visited_state_actions:
                continue
            visited_state_actions.add((state_key, action))
            counts_for_state = N[state_key]
            counts_for_state[action] += 1
            count = counts_for_state[action]
            values_for_state = Q[state_key]

            # Mean update to avoid separate sum/count dictionaries.
            values_for_state[action] += (G - values_for_state[action]) / count

        cumulative_rewards.append(total_reward)
        values_per_ep.append(Q.copy())
        if epsilon_decay is not None:
            current_epsilon = max(min_epsilon, current_epsilon * epsilon_decay)

    def greedy_policy(state):
        state_key = _state_key(state)
        return int(np.argmax(Q[state_key]))

    return Q, greedy_policy, cumulative_rewards, values_per_ep