import pandas as pd
import matplotlib.pyplot as plt

def plot_correlation(csv_path="training_stats.csv"):
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: {csv_path} not found.")
        return

    # Create a figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # --- SUBPLOT 1: Reward vs Epsilon ---
    color_rew = 'tab:blue'
    ax1.set_ylabel('Avg Reward', color=color_rew, fontsize=12, fontweight='bold')
    ax1.plot(df['Epoch'], df['Avg_Reward'], color=color_rew, linewidth=2, label='Reward')
    ax1.tick_params(axis='y', labelcolor=color_rew)
    ax1.set_title('Relationship: Performance Improvement vs. Epsilon Decay', fontsize=14)
    ax1.grid(True, alpha=0.3)

    # Create a twin axis for Epsilon
    ax1_eps = ax1.twinx()
    color_eps = 'tab:red'
    ax1_eps.set_ylabel('Epsilon ($\epsilon$)', color=color_eps, fontsize=12, fontweight='bold')
    ax1_eps.plot(df['Epoch'], df['Epsilon'], color=color_eps, linestyle='--', alpha=0.6, label='Epsilon')
    ax1_eps.tick_params(axis='y', labelcolor=color_eps)
    ax1_eps.set_ylim(0, 1.05)

    # --- SUBPLOT 2: Success Rate vs Epsilon ---
    color_succ = 'tab:green'
    ax2.set_ylabel('Success Rate (%)', color=color_succ, fontsize=12, fontweight='bold')
    ax2.plot(df['Epoch'], df['Success_Rate'], color=color_succ, linewidth=2, label='Success %')
    ax2.tick_params(axis='y', labelcolor=color_succ)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.grid(True, alpha=0.3)

    # Create a twin axis for Epsilon
    ax2_eps = ax2.twinx()
    ax2_eps.set_ylabel('Epsilon ($\epsilon$)', color=color_eps, fontsize=12, fontweight='bold')
    ax2_eps.plot(df['Epoch'], df['Epsilon'], color=color_eps, linestyle='--', alpha=0.6)
    ax2_eps.tick_params(axis='y', labelcolor=color_eps)
    ax2_eps.set_ylim(0, 1.05)

    # Add a legend for the whole figure
    fig.tight_layout()
    plt.savefig('correlation_plot.png')
    print("Correlation plot saved as correlation_plot.png")
    plt.show()

if __name__ == "__main__":
    plot_correlation()