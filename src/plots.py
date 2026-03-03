import os
import numpy as np
import matplotlib.pyplot as plt


def main() -> None:
    hist = np.load("results/history.npy", allow_pickle=True).item()
    os.makedirs("results", exist_ok=True)

    plt.figure()
    plt.plot(hist["train_loss"], label="train")
    plt.plot(hist["val_loss"], label="val")
    plt.title("World Model Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig("results/training_loss.png", dpi=200)

    plt.figure()
    plt.plot(hist["val_state_mse"])
    plt.title("Validation Next-State MSE")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.savefig("results/val_state_mse.png", dpi=200)

    plt.figure()
    plt.plot(hist["val_reward_mae"])
    plt.title("Validation Reward MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.savefig("results/val_reward_mae.png", dpi=200)

    plt.figure()
    plt.plot(hist["val_done_acc"])
    plt.title("Validation Done Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.savefig("results/val_done_acc.png", dpi=200)

    print("Saved plots to results/")


if __name__ == "__main__":
    main()
