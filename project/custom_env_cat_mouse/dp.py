import numpy as np
def bellman_expectation(env, state, V, policy_probs, discount):
    """
    Makes one-step lookahead and applies the bellman expectation equation, WG2
    """
    value = 0
    for action in range(env.action_space.n):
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
    V = np.zeros(env.observation_space.n)
    while True:
        delta = 0
        for s in range(env.observation_space.n):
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
    policy = np.zeros((env.observation_space.n, env.action_space.n))
    
    for s in range(env.observation_space.n):
        q_values = np.zeros(env.action_space.n)
        
        for a in range(env.action_space.n):
            for prob, next_state, reward, terminated in env.P[s][a]:
                v_next = 0 if terminated else V[next_state]
                q_values[a] += prob * (reward + discount * v_next)
                
        best_action = np.argmax(q_values)
        policy[s, best_action] = 1.0   
    return policy

def policy_iteration(env, discount=1.0, theta=1e-5):
    """
    Full Policy Iteration algorithm, WG2
    """
    # start with a policy that picks all actions equally
    policy = np.ones((env.observation_space.n, env.action_space.n)) / env.action_space.n
    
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
    V = np.zeros(env.observation_space.n)

    # find the optimal value function
    while True:
        delta = 0
        for s in range(env.observation_space.n):
            v = V[s]
            q_values = np.zeros(env.action_space.n)
            
            for a in range(env.action_space.n):
                for prob, next_state, reward, terminated in env.P[s][a]:
                    v_next = 0 if terminated else V[next_state]
                    q_values[a] += prob * (reward + discount * v_next)
            
            # bellman optimality equation: take the max over actions
            new_v = np.max(q_values)
            V[s] = new_v
            delta = max(delta, abs(v - new_v))
            
        if delta < theta:
            break

    # extract the deterministic policy from the optimal V
    policy = np.zeros((env.observation_space.n, env.action_space.n))
    for s in range(env.observation_space.n):
        q_values = np.zeros(env.action_space.n)
        for a in range(env.action_space.n):
            for prob, next_state, reward, terminated in env.P[s][a]:
                v_next = 0 if terminated else V[next_state]
                q_values[a] += prob * (reward + discount * v_next)
                
        best_action = np.argmax(q_values)
        policy[s, best_action] = 1.0
        
    return policy, V

