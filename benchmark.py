import gymnasium as gym
import numpy as np
from io import StringIO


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

def make_policy_board(pol, mouse_pos):
    """
    Takes a policy and an environment and makes a representation of the policy as a string
    Parameters:
        pol: a policy, which can be taken straight up because this method just represents the direction
        mouse_pos: the position of the mouse on the screen
    Returns:
        str: a string representing the policy
    """
    board = StringIO()
    board.write("=================\n")
    def find_dir(list):
        if list[0] == 1.:
            return ">"
        elif list[1] == 1.:
            return "v"
        elif list[2] == 1.:
            return "<"
        elif list[3] == 1.:
            return "^"
    pol_rep = [find_dir(list) for list in pol]



    for i in range(4):
        for j in range(4):
            pos = (i + j*4)*7+mouse_pos
            board.write(f"| {pol_rep[pos]} ")

        board.write("|\n=================\n")

    board_val = board.getvalue()
    board.close()
    return board_val

def make_policy_board_alt(pol_fn, mouse_pos):
    """
    Takes a policy and an environment and makes a representation of the policy as a string
    Parameters:
        pol: a policy, which can be taken straight up because this method just represents the direction
        mouse_pos: the position of the mouse on the screen
    Returns:
        str: a string representing the policy
    """
    board = StringIO()
    board.write("=================\n")
    def find_dir(fn_res):
        if fn_res == 1:
            return ">"
        elif fn_res == 2:
            return "v"
        elif fn_res == 3:
            return "<"
        elif fn_res == 4:
            return "^"




    for i in range(4):
        for j in range(4):
            pos = (i + j*4)*7+mouse_pos
            if find_dir(pol_fn(pos)) != None:
                to_dis = find_dir(pol_fn(pos))
            else:
                to_dis = '*'
            board.write(f"| {to_dis} ")

        board.write("|\n=================\n")

    board_val = board.getvalue()
    board.close()
    return board_val

def make_reward_prog(pol, pol_vals, env_id, size=4, steps=50, seeds=None):
    """
    Find the total reward as well as the reward at each step for a policy.

    Uses a list of seeds and tests the policy for each given seed

    Assumes that the policy is in the form of a list of lists with the preferred policy having the highest value.

    Returns:
        total_rewards: a list of the sum reward across all steps per seed
        reward_over_time: a list of lists of the reward at each step per seed
    """
    if seeds is None:
        seeds = [42]
    env = gym.make(env_id, render_mode=None, size=size, max_steps=steps)

    total_rewards = []
    rewards_over_time = []
    vals_over_time = []
    for seed in seeds:
        reward_over_time = []
        total_reward = 0
        vals = []
        obs, _ = env.reset(seed=seed) #we want to measure the same path every time to measure reward
        while True:
            obs, reward, terminated, truncated, _ = env.step(int(np.argmax(pol[obs])))
            reward_over_time.append(reward)
            total_reward += reward
            vals.append(pol_vals[obs])
            if terminated or truncated:
                break

        total_rewards.append(total_reward)
        rewards_over_time.append(reward_over_time)
        vals_over_time.append(vals)

    return total_rewards, rewards_over_time, vals_over_time

def make_reward_prog_alt(pol_fn, pol_vals, env_id, size=4, steps=50, seeds=None):
    """
    Find the total reward as well as the reward at each step for a policy.

    Uses a list of seeds and tests the policy for each given seed

    Assumes that the policy is in the form of a list of lists with the preferred policy having the highest value.

    Returns:
        total_rewards: a list of the sum reward across all steps per seed
        reward_over_time: a list of lists of the reward at each step per seed
    """
    if seeds is None:
        seeds = [42]
    env = gym.make(env_id, render_mode=None, size=size, max_steps=steps)

    total_rewards = []
    rewards_over_time = []
    vals_over_time = []
    for seed in seeds:
        reward_over_time = []
        total_reward = 0
        vals = []
        obs, _ = env.reset(seed=seed) #we want to measure the same path every time to measure reward
        while True:
            fn = pol_fn(obs)
            obs, reward, terminated, truncated, _ = env.step(fn)
            reward_over_time.append(reward)
            total_reward += reward
            vals.append(pol_vals[obs][fn])
            if terminated or truncated:
                break

        total_rewards.append(total_reward)
        rewards_over_time.append(reward_over_time)
        vals_over_time.append(vals)

    return total_rewards, rewards_over_time, vals_over_time
