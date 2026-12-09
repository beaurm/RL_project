
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

metric = "goal_defended"
output = Path("plots")
output.mkdir(exist_ok=True)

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
        plt.plot(data["timesteps"], data[metric], label=seed)
    plt.title(config)
    plt.xlabel("timesteps")
    plt.ylabel(metric)
    plt.legend()
    plt.savefig(output / f"{config}_{metric}.png")
    plt.close()
    print(output / f"{config}_{metric}.png")
