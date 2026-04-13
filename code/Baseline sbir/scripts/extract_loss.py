import re

log_file = "baseline_chair_2137895.out"

epochs = []
losses = []

with open(log_file, "r") as f:
    for line in f:
        match = re.search(r"Epoch (\d+), Loss = ([0-9.]+)", line)
        if match:
            epoch = int(match.group(1))
            loss = float(match.group(2))
            epochs.append(epoch)
            losses.append(loss)

print("Epochs:", epochs)
print("Losses:", losses)
