import numpy as np


def make_random_policy(env, seed=None):
    """Create a random policy function for a discrete-action environment."""
    n_actions = env.action_space.n
    rng = np.random.default_rng(seed)

    def random_policy(_state):
        return int(rng.integers(n_actions))

    return random_policy


def evaluate_random_agent(env, num_episodes=100, max_steps=100, seed=None):
    """Run a random policy for multiple episodes and report simple metrics."""
    policy = make_random_policy(env, seed=seed)

    rewards = []
    steps = []
    successes = []

    for episode in range(num_episodes):
        episode_seed = None if seed is None else seed + episode
        state, _ = env.reset(seed=episode_seed)

        total_reward = 0.0
        step_count = 0

        for _ in range(max_steps):
            action = policy(state)
            state, reward, terminated, truncated, _ = env.step(action)

            total_reward += float(reward)
            step_count += 1

            if terminated or truncated:
                successes.append(bool(terminated))
                break
        else:
            successes.append(False)

        rewards.append(total_reward)
        steps.append(step_count)

    return {
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "avg_steps": float(np.mean(steps)) if steps else 0.0,
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "rewards": rewards,
        "steps": steps,
        "successes": successes,
    }
