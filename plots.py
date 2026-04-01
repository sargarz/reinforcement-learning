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

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, sharex='col', figsize=[12,6])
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

def comparison_plots(value_evolution_1, cumulative_rewards_1, value_evolution_2, cumulative_rewards_2, value_evolution_3, cumulative_rewards_3, true_values):
    """
    Generates plots comparing cumulative reward and root mean squared error for 3 different algorithms (1:mc, 2:sarsa, 3: ql)
    Returns:
        nothing, just renders some plots
    """

    rmse_list_1 = []
    rmse_list_2 = []
    rmse_list_3 = []

    for i in range(len(value_evolution_1)):
        rmse_ep_1 = []
        rmse_ep_2 = []
        rmse_ep_3 = []
        for j in range(112):
            pred_val_1 = max(value_evolution_1[i][j])
            pred_val_2 = max(value_evolution_2[i][j])
            pred_val_3 = max(value_evolution_3[i][j])
            true_value = max(true_values[j])
            rmse_1 = np.sqrt((true_value - pred_val_1) ** 2)
            rmse_2 = np.sqrt((true_value - pred_val_2) ** 2)
            rmse_3 = np.sqrt((true_value - pred_val_3) ** 2)
            rmse_ep_1.append(rmse_1)
            rmse_ep_2.append(rmse_2)
            rmse_ep_3.append(rmse_3)
        rmse_list_1.append(np.sqrt(np.sum(rmse_ep_1)))
        rmse_list_2.append(np.sqrt(np.sum(rmse_ep_2)))
        rmse_list_3.append(np.sqrt(np.sum(rmse_ep_3)))

    fig, ax = plt.subplots(2, 1, figsize=[12,6])
    fig.subplots_adjust(hspace=0.5)

    ax[0].plot(np.arange(0, len(cumulative_rewards_1), 1), cumulative_rewards_1, color='r', label='Monte Carlo', alpha=0.35 )
    ax[0].plot(np.arange(len(cumulative_rewards_1)), cumulative_rewards_2, color='g', label='SARSA', alpha=0.35)
    ax[0].plot(np.arange(len(cumulative_rewards_1)), cumulative_rewards_3, color='b', label='Q-Learning', alpha=0.35)

    ax[0].legend(loc='lower right')
    ax[0].set_xlabel("Number of episodes")
    ax[0].set_ylabel("Cumulative Reward")
    ax[0].set_title("Cumulative Reward per Algorithm")

    ax[1].plot(np.arange(len(cumulative_rewards_1)), rmse_list_1, color='r', label='Monte Carlo')
    ax[1].plot(np.arange(len(cumulative_rewards_1)), rmse_list_2, color='g', label='SARSA')
    ax[1].plot(np.arange(len(cumulative_rewards_1)), rmse_list_3, color='b', label='Q-Learning')

    ax[1].legend(loc='upper right')
    ax[1].set_xlabel("Number of episodes")
    ax[1].set_ylabel("Root Mean Squared Error")
    ax[1].set_title("Root Mean Squared Error per Algorithm")

    plt.show()
    pass
