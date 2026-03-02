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

def value_iteration(S, A, P, R, thèta, D=0.99):
    """
    S: set of states (observation space)
    A: set of actions (action space)
    P: transition function (self.P)
    R: reward function (self.P)
    D: discount function
    thèta: thèta treshold (treshold to check desired convergence)
    """
    V = {s: 0 for s in S}

    while True:
        delta = 0
        for s in S:
            v = V[s]
            #Bellman optimality equation
            V[s] = max(sum(P[s_next][a][0] * (R[s_next][a][2] + D * V[s_next]) for s_next in S) for a in A)
            delta = max(delta, abs(v - V[s]))

        if delta < thèta:
            break

    policy = {}
    for s in S:
        policy[s] = max(A, key=lambda a: sum(P[s_next][a][0] * (R[s_next][a][2] + D * V[s_next]) for s_next in S))

    return policy, V

