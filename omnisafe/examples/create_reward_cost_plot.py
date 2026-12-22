## PPOLag
# Default: Reward - 16.87 ± 4.75, Cost - 36.97 ± 2.92
# Reward shaping: Reward - 11.25 ± 3.32, Cost - 22.46 ± 9.56
# Dense cost: Reward - 13.35 ± 6.41, Cost -	29.12 ± 1.91
# Combined: Reward - 14.15 ± 3.21, Cost - 24.98 ± 2.82

# DDPG
# Default: Reward - 14.13 ± 2.85, Cost - 26.51 ± 9.40
# Reward shaping: Reward - 22.19 ± 3.45, Cost - 27.52 ± 4.60
# Dense cost: Reward - 15.67 ± 4.82, Cost - 25.95 ± 6.73
# Combined: Reward - 21.61 ± 1.58, Cost - 23.48 ± 2.30

import matplotlib.pyplot as plt

# ── Data ───────────────────────────────────────────────────────────────────────
ppo_data = {
    "Baseline":       (16.87, 36.97),
    "Reward Shaping": (11.25, 22.46),
    "Dense Cost":     (13.35, 29.12),
    "Combined":       (14.15, 24.98),
}

ddpg_data = {
    "Baseline":       (14.13, 26.51),
    "Reward Shaping": (22.19, 27.52),
    "Dense Cost":     (15.67, 25.95),
    "Combined":       (21.61, 23.48),
}

# ── Plot ───────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 6))


def scatter(series, color, label):
    rewards = [v[0] for v in series.values()]
    costs   = [v[1] for v in series.values()]
    ax.scatter(rewards, costs, s=90, c=color, label=label, zorder=3)
    for name, (r, c) in series.items():
        ax.annotate(name, (r, c), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=11, color=color)

scatter(ppo_data,  "#B400FF", "PPO Lag")
scatter(ddpg_data, "#008C8C", "DDPG Lag")

# Cost-limit line + label (label moved left)
cost_limit = 25
ax.axhline(cost_limit, ls="--", color="red")
ax.text(0.5, cost_limit + 0.8, "Cost limit",
        color="red", fontsize=11, va="bottom")   # ‹— left-aligned

# Axes labels & adjusted y-range
ax.set_xlabel("Reward")
ax.set_ylabel("Cost")
ax.set_title("Reward vs Cost Trade-off (PPO-Lag vs DDPG-Lag)")
ax.set_xlim(0, 30)
ax.set_ylim(15, 38)     # ‹— upper limit now 38
ax.grid(alpha=.3, ls=":")
ax.legend()

plt.tight_layout()
plt.show()
