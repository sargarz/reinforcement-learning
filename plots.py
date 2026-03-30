import numpy as np
import matplotlib.pyplot as plt

"""
Hyperparameters MC:
- num_episodes 
- epsilon 
- epsilon_decay
- min_epsilon
- discount_factor
- max_steps
"""


def mc_plots(env, mc_policy_fn, n_iterations=1000):
    """Run repeated episodes for DP and MC policies and print comparison metrics."""



    def run_episode_with_policy(action_fn):
        #Initializes necessary variables to store information for plotting
        obs, _ = env.reset()
        total_reward = 0.0
        steps = 0
        partial_heatmap = np.zeros((4,4))

        while True:
            action = action_fn(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            obs_1d = int((obs - env.mouse_step_index) / len(env.mouse_path))
            partial_heatmap[obs_1d // 4][obs_1d % 4] += 1
            total_reward += float(reward)
            steps += 1
            if terminated or truncated:
                return total_reward, steps, bool(terminated), partial_heatmap

    mc_rewards, mc_avg_rewards, mc_steps, mc_avg_steps, mc_success = [], [], [], [], []
    heatmap_data = np.zeros((4,4))

    #Reward, steps and location data accumulates for given number of steps.
    for _ in range(n_iterations):
        reward, steps, success, heatmap = run_episode_with_policy(lambda obs: mc_policy_fn(obs))
        mc_rewards.append(reward)
        mc_avg_rewards.append(float(np.mean(mc_rewards)))
        mc_steps.append(steps)
        mc_avg_steps.append(float(np.mean(mc_steps)))
        mc_success.append(success)
        heatmap_data += heatmap



    env.close()

    #3 subplots are created: Average steps over number of episodes, Average reward over number of episodes and heatmap of cat's location over number of episodes.
    #First two subplots should display a form of convergence after 1000 iterations.

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, sharex='col')
    ax1.plot(np.arange(0, n_iterations, 1),mc_avg_steps)
    ax1.set_xlabel("Number of episodes")
    ax1.set_ylabel("Average Steps")

    ax2.plot(np.arange(0,n_iterations, 1), mc_avg_rewards)
    ax2.set_xlabel("Number of episodes")
    ax2.set_ylabel("Average Reward")

    im = ax3.imshow(heatmap_data, cmap="hot", interpolation="nearest")
    ax3.set_title("Cat Loc Grid")
    ax3.set_xlabel("Column")
    ax3.set_ylabel("Row")

    fig.colorbar(im, ax=ax3)

    plt.tight_layout()
    plt.show()

    pass