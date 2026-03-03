# DriveDynamics

Model-based reinforcement learning world model for the **CarRacing-v3** environment. Collect driving rollouts, train a neural model to predict next state, reward, and termination, and run "imagination" rollouts without querying the real environment.

## What this project does

- **Collect data**: Run the CarRacing-v3 environment with a random driving policy; compress raw (96×96×3) frames into 15-dimensional features; save transitions to `data/rollouts.npz`.
- **Train a world model**: Train a PyTorch model that, given state and action, predicts next state, reward, and done probability. Saves the checkpoint to `models/world_model.pt` and training history to `results/history.npy`.
- **Plot training**: Visualize train/val loss, next-state MSE, reward MAE, and done accuracy in `results/`.
- **Imagination**: Load the trained model and roll forward in "model space" from an initial observation—no real env steps—and plot predicted rewards and done probabilities.

## Structure

- `src/` – Python source (collect_data, world_model, train_world_model, imagine, plots)
- `data/` – collected rollouts (`rollouts.npz`)
- `models/` – saved world model checkpoint
- `results/` – training history, plots, imagination outputs

## Requirements

- Python 3.9+
- `gymnasium[box2d]`, `torch`, `numpy`, `matplotlib`, `tqdm`

pip install "gymnasium[box2d]" torch numpy matplotlib tqdm
