import matplotlib.pyplot as plt
import re
import argparse

def parse_loss(log_file):
    losses = []
    with open(log_file, "r") as f:
        for line in f:
            m = re.search(r"avg loss:\s*([0-9.]+)", line)
            if m:
                losses.append(float(m.group(1)))
    return losses

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True)
    p.add_argument("--out", default="loss_curve.png")
    args = p.parse_args()

    losses = parse_loss(args.log)

    plt.figure()
    plt.plot(losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Average Loss")
    plt.title("Phase-1 Training Loss")
    plt.grid(True)
    plt.savefig(args.out)
    print(f"Saved loss curve to {args.out}")

if __name__ == "__main__":
    main()
