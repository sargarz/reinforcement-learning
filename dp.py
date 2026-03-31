import numpy as np


def _q_values_from_v(env, state, V, discount):
    """Compute Q(s, a) from V for all actions in a given state."""
    n_actions = env.action_space.n
    q_values = np.zeros(n_actions)
    for a in range(n_actions):
        for prob, next_state, reward, terminated in env.P[state][a]:
            v_next = 0 if terminated else V[next_state]
            q_values[a] += prob * (reward + discount * v_next)
    return q_values

def bellman_expectation(env, state, V, policy_probs, discount):
    """
    Makes one-step lookahead and applies the bellman expectation equation, WG2
    """
    value = 0.0
    n_actions = env.action_space.n
    for action in range(n_actions):
        prob_action = policy_probs[action]
        if prob_action > 0:
            for prob, next_state, reward, terminated in env.P[state][action]:
                # If terminated, future value is 0
                v_next = 0 if terminated else V[next_state]
                value += prob_action * prob * (reward + discount * v_next)
    return value

def policy_evaluation(env, policy, discount=1.0, theta=1e-5):
    """
    policy evaluation algorithm using bellmann expectation, WG2
    """
    n_states = env.observation_space.n
    V = np.zeros(n_states)
    while True:
        delta = 0.0
        for s in range(n_states):
            v = V[s]
            new_v = bellman_expectation(env, s, V, policy[s], discount)
            V[s] = new_v
            delta = max(delta, abs(v - new_v))
        if delta < theta:
            break
    return V

def policy_improvement(env, V, discount=1.0):
    """
    Uses the Value function V to use a greedy strategy to improve the policy, WG2
    """
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    policy = np.zeros((n_states, n_actions))
    for s in range(n_states):
        q_values = _q_values_from_v(env, s, V, discount)
        best_action = np.argmax(q_values)
        policy[s, best_action] = 1.0
    return policy

def policy_iteration(env, discount=1.0, theta=1e-5):
    """
    Full Policy Iteration algorithm, WG2
    """
    # start with a policy that picks all actions equally
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    policy = np.ones((n_states, n_actions)) / n_actions
    while True:
        # evaluate the current policy
        V = policy_evaluation(env, policy, discount, theta)
        # improve the policy based on the new value function
        new_policy = policy_improvement(env, V, discount)
        # check if the policy has stopped changing
        if np.array_equal(new_policy, policy):
            break
        policy = new_policy
    return policy, V

def value_iteration(env, discount=0.99, theta=1e-5):
    """
    Value Iteration algorithm, WG2.
    Directly computes the optimal value function and extracts the policy.
    """
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    V = np.zeros(n_states)

    # find the optimal value function
    while True:
        delta = 0.0
        for s in range(n_states):
            v = V[s]
            q_values = _q_values_from_v(env, s, V, discount)
            # bellman optimality equation: take the max over actions
            new_v = np.max(q_values)
            V[s] = new_v
            delta = max(delta, abs(v - new_v))
        if delta < theta:
            break

    # extract the deterministic policy from the optimal V
    policy = np.zeros((n_states, n_actions))
    for s in range(n_states):
        q_values = _q_values_from_v(env, s, V, discount)
        best_action = np.argmax(q_values)
        policy[s, best_action] = 1.0
    return policy, V