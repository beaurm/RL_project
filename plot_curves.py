
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

metric = "goal_defended"
plt.rcParams["font.size"] = 14
output = Path("plots")
output.mkdir(exist_ok=True)

config_name = {
    "eGS": "Goal seeker",
    "ePF": "Potential field",
    "taT": "target assignment true",
    "taF": "target assignment false",
}


def make_title(config):
    parts = config.split("_")
    parts.sort(key=lambda p: not p.startswith("e"))
    words = []
    for p in parts:
        if p in config_name:
            words.append(config_name[p])
        elif p.startswith("rc"):
            words.append(f"reward capture {p[2:]}")
        elif p.startswith("pcp"):
            words.append(f"pursuer collision {p[3:]}")
        else:
            words.append(p)
    return ", ".join(words)


# Group the runs by config: "s68_taF_ePF_rc0_pcp0" -> "taF_ePF_rc0_pcp0"
configs = {}
for csv_file in sorted(Path("runs/experiments").glob("*/evaluation/validation.csv")):
    run = csv_file.parent.parent.name
    seed, config = run.split("_", 1)
    seed = int(seed[1:])
    configs.setdefault(config, []).append((seed, csv_file))

for config, runs in configs.items():
    plt.figure()
    for seed, csv_file in runs:
        data = np.genfromtxt(csv_file, delimiter=",", names=True)
        plt.plot(data["timesteps"] / 1e6, data[metric], label=seed)
    plt.title(textwrap.fill(make_title(config), 45))
    plt.xlabel("Steps (M)")
    plt.ylabel(f"{metric.replace("_", " ")}")
    plt.legend(fontsize=10, title="seed", loc="upper left")
    plt.savefig(output / f"{config}_{metric}.pdf", bbox_inches="tight")
    plt.close()
    print(output / f"{config}_{metric}.pdf")
