import gymnasium as gym
import numpy as np


def run_dp_mc_benchmark(env_id, dp_policy, mc_policy_fn, num_runs=10, size=4, max_steps=50):
    """Run repeated episodes for DP and MC policies and print comparison metrics."""
    env = gym.make(env_id, render_mode=None, size=size, max_steps=max_steps)

    def run_episode_with_policy(action_fn):
        obs, _ = env.reset()
        total_reward = 0.0
        steps = 0

        while True:
            action = action_fn(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            steps += 1
            if terminated or truncated:
                return total_reward, steps, bool(terminated)

    mc_rewards, mc_steps, mc_success = [], [], []
    dp_rewards, dp_steps, dp_success = [], [], []

    for _ in range(num_runs):
        reward, steps, success = run_episode_with_policy(lambda obs: mc_policy_fn(obs))
        mc_rewards.append(reward)
        mc_steps.append(steps)
        mc_success.append(success)

        reward, steps, success = run_episode_with_policy(lambda obs: int(np.argmax(dp_policy[obs])))
        dp_rewards.append(reward)
        dp_steps.append(steps)
        dp_success.append(success)

    env.close()

    mc_avg_reward = float(np.mean(mc_rewards))
    dp_avg_reward = float(np.mean(dp_rewards))
    mc_avg_steps = float(np.mean(mc_steps))
    dp_avg_steps = float(np.mean(dp_steps))
    mc_success_rate = float(np.mean(mc_success))
    dp_success_rate = float(np.mean(dp_success))

    print(f"\n=== DP vs MC comparison ({num_runs} runs) ===")
    print(f"MC -> avg reward: {mc_avg_reward:.3f}, avg steps: {mc_avg_steps:.2f}, success rate: {mc_success_rate:.2%}")
    print(f"DP -> avg reward: {dp_avg_reward:.3f}, avg steps: {dp_avg_steps:.2f}, success rate: {dp_success_rate:.2%}")
    print("Differences (MC - DP):")
    print(f"  reward diff: {mc_avg_reward - dp_avg_reward:.3f}")
    print(f"  steps diff : {mc_avg_steps - dp_avg_steps:.2f}")
    print(f"  success diff: {(mc_success_rate - dp_success_rate):.2%}\n")

    return {
        "mc_avg_reward": mc_avg_reward,
        "dp_avg_reward": dp_avg_reward,
        "mc_avg_steps": mc_avg_steps,
        "dp_avg_steps": dp_avg_steps,
        "mc_success_rate": mc_success_rate,
        "dp_success_rate": dp_success_rate,
    }
