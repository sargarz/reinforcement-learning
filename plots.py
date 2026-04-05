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


def mc_plots(env, policy_fn, title: str, n_iterations=1000):
    """Run repeated episodes for DP, MC and TD policies and print comparison metrics."""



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
        reward, steps, success, heatmap = run_episode_with_policy(lambda obs: policy_fn(obs))
        mc_rewards.append(reward)
        mc_avg_rewards.append(float(np.mean(mc_rewards)))
        mc_steps.append(steps)
        mc_avg_steps.append(float(np.mean(mc_steps)))
        mc_success.append(success)
        heatmap_data += heatmap



    env.close()

    #3 subplots are created: Average steps over number of episodes, Average reward over number of episodes and heatmap of cat's location over number of episodes.
    #First two subplots should display a form of convergence after 500 iterations.

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, sharex='col', figsize=[12,6])
    ax1.plot(np.arange(0, n_iterations, 1),mc_avg_steps)
    ax1.set_xlabel("Number of episodes")
    ax1.set_ylabel("Average Steps")

    ax2.plot(np.arange(0,n_iterations, 1), mc_avg_rewards)
    ax2.set_xlabel("Number of episodes")
    ax2.set_ylabel("Average Reward")

    im = ax3.imshow(heatmap_data, cmap="summer", interpolation="nearest")
    ax3.set_title("Cat Loc Grid")
    ax3.set_xlabel("Column")
    ax3.set_ylabel("Row")

    fig.colorbar(im, ax=ax3)
    plt.title(title)
    plt.tight_layout()
    plt.show()

    return heatmap_data, mc_rewards, mc_steps

def comparison_plots(val_evo_1, cumulative_rewards_1, val_evo_2, cumulative_rewards_2, val_evo_3, cumulative_rewards_3, true_values):
    """
    Generates plots comparing cumulative reward and root mean squared error for 3 different algorithms (1:mc, 2:sarsa, 3: ql)
    Returns:
        nothing, just renders some plots
    """

    rmse_list_1 = []
    rmse_list_2 = []
    rmse_list_3 = []

    # vals_1_last =  val_evo_1[-1]
    # val_evo_1_filtered = []
    # for i in val_evo_1:
    #     i_filtered = {key:val for key, val in i.items() if max(vals_1_last[key]) != 0}
    #     val_evo_1_filtered.append(i_filtered)
    #
    # vals_2_last = val_evo_2[-1]
    # val_evo_2_filtered = []
    # for i in val_evo_2:
    #     i_filtered = {key:val for key, val in i.items() if max(vals_2_last[key]) != 0}
    #     val_evo_2_filtered.append(i_filtered)
    #
    # vals_3_last = val_evo_3[-1]
    # val_evo_3_filtered = []
    # for i in val_evo_3:
    #     i_filtered = {key:val for key, val in i.items() if max(vals_3_last[key]) != 0}
    #     val_evo_3_filtered.append(i_filtered)

    rmse_list_1_filtered = []
    rmse_list_2_filtered = []
    rmse_list_3_filtered = []

    for i in range(len(val_evo_1)):
        rmse_ep_1 = []
        rmse_ep_2 = []
        rmse_ep_3 = []

        rmse_ep_1_filtered = []
        rmse_ep_2_filtered = []
        rmse_ep_3_filtered = []
        for j in range(112):
            true_value = true_values[j]
            pred_val_1 = max(val_evo_1[i][j])
            if max(val_evo_1[-1][j]) > 0:
                rmse_ep_1_filtered.append((true_value - pred_val_1) ** 2)

            rmse_1 = (true_value - pred_val_1) ** 2
            rmse_ep_1.append(rmse_1)
            pred_val_2 = max(val_evo_2[i][j])
            if max(val_evo_2[-1][j]) != 0:
                rmse_ep_2_filtered.append((true_value - pred_val_2) ** 2)
            rmse_2 = (true_value - pred_val_2) ** 2
            rmse_ep_2.append(rmse_2)
            pred_val_3 = max(val_evo_3[i][j])
            if max(val_evo_3[-1][j]) != 0:
                rmse_ep_3_filtered.append((true_value - pred_val_3) ** 2)
            rmse_3 = (true_value - pred_val_3) ** 2
            rmse_ep_3.append(rmse_3)

        rmse_list_1.append(np.sqrt(np.sum(rmse_ep_1)))
        rmse_list_2.append(np.sqrt(np.sum(rmse_ep_2)))
        rmse_list_3.append(np.sqrt(np.sum(rmse_ep_3)))

        rmse_list_1_filtered.append(np.sqrt(np.sum(rmse_ep_1_filtered)))
        rmse_list_2_filtered.append(np.sqrt(np.sum(rmse_ep_2_filtered)))
        rmse_list_3_filtered.append(np.sqrt(np.sum(rmse_ep_3_filtered)))

    fig = plt.figure(layout='constrained', figsize=[10, 7])
    subfigs = fig.subfigures(2, 1)

    axs_top = subfigs[0].subplots()

    axs_top.plot(np.arange(0, len(cumulative_rewards_1), 1), cumulative_rewards_1, color='r', label='Monte Carlo', alpha=0.35 )
    axs_top.plot(np.arange(len(cumulative_rewards_1)), cumulative_rewards_2, color='g', label='SARSA', alpha=0.35)
    axs_top.plot(np.arange(len(cumulative_rewards_1)), cumulative_rewards_3, color='y', label='Q-Learning', alpha=0.35)

    axs_top.legend(loc='lower right')
    axs_top.set_xlabel("Number of episodes")
    axs_top.set_ylabel("Cumulative Reward")

    axs_bottom = subfigs[1].subplots(1, 2)
    axs_bottom[0].plot(np.arange(len(cumulative_rewards_1)), rmse_list_1, color='r', label='Monte Carlo')
    axs_bottom[0].plot(np.arange(len(cumulative_rewards_1)), rmse_list_2, color='g', label='SARSA')
    axs_bottom[0].plot(np.arange(len(cumulative_rewards_1)), rmse_list_3, color='y', label='Q-Learning')

    axs_bottom[0].legend(loc='upper right')
    axs_bottom[0].set_xlabel("Number of episodes")
    axs_bottom[0].set_ylabel("Root Mean Squared Error")
    axs_bottom[0].set_title("All, Including Untraversed States")

    axs_bottom[1].plot(np.arange(500), rmse_list_1_filtered[:500], color='r', label='Monte Carlo')
    axs_bottom[1].plot(np.arange(500), rmse_list_2_filtered[:500], color='g', label='SARSA')
    axs_bottom[1].plot(np.arange(500), rmse_list_3_filtered[:500], color='y', label='Q-Learning')

    axs_bottom[1].legend(loc='upper right')
    axs_bottom[1].set_xlabel("Number of episodes")
    axs_bottom[1].set_ylabel("Root Mean Squared Error")
    axs_bottom[1].set_title("First 500, Excluding Untraversed States")

    subfigs[0].suptitle("Cumulative Reward per Algorithm")
    subfigs[1].suptitle("Root Mean Squared Error")
    plt.show()
    pass

def error_traversed_states_only(val_ev_1, val_ev_2, val_ev_3, true_values):
    """
    Generates plots where, compared to the others, error is only tested for traversed states
    Returns:
        nothing, just renders some plots
    """
    rmse_list_1 = []
    rmse_list_2 = []
    rmse_list_3 = []

    for i in range(len(val_ev_1)):
        rmse_ep_1 = []
        rmse_ep_2 = []
        rmse_ep_3 = []

        for j in range(112):
            true_val = true_values[j]
            if max(val_ev_1[-1][j]) > 0:
                pred_val_1 = max(val_ev_1[i][j])
                rmse_1 = (true_val - pred_val_1) ** 2
                rmse_ep_1.append(rmse_1)
            if max(val_ev_2[-1][j]) > 0:
                pred_val_2 = max(val_ev_2[i][j])
                rmse_2 = (true_val - pred_val_2) ** 2
                rmse_ep_2.append(rmse_2)
            if max(val_ev_3[-1][j]) > 0:
                pred_val_3 = max(val_ev_3[i][j])
                rmse_3 = (true_val - pred_val_3) ** 2
                rmse_ep_3.append(rmse_3)

        rmse_list_1.append(np.sqrt(np.sum(rmse_ep_1)))
        rmse_list_2.append(np.sqrt(np.sum(rmse_ep_2)))
        rmse_list_3.append(np.sqrt(np.sum(rmse_ep_3)))

    fig, ax = plt.subplots(figsize=[6,8])

    ax.plot(np.arange(500), rmse_list_1[:500], color='r', label='Monte Carlo')
    ax.plot(np.arange(500), rmse_list_2[:500], color='g', label='SARSA')
    ax.plot(np.arange(500), rmse_list_3[:500], color='y', label='Q-Learning')

    ax.legend(loc='upper right')
    ax.set_xlabel("Number of episodes")
    ax.set_ylabel("Root Mean Squared Error")
    ax.set_title("Root Mean Squared Error per Algorithm (Only Updated States)")
