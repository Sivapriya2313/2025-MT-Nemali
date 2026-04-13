import re
import matplotlib.pyplot as plt

log_file = "baseline_chair_2137895.out"

epochs = []
losses = []

with open(log_file, "r") as f:
    for line in f:
        match = re.search(r"Epoch (\d+), Loss = ([0-9.]+)", line)
        if match:
            epochs.append(int(match.group(1)))
            losses.append(float(match.group(2)))

plt.figure()
plt.plot(epochs, losses, marker='o')
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Baseline SBIR Training Loss (ShoeV2)")
plt.grid(True)
plt.savefig("training_loss_chair.png")
plt.show()
