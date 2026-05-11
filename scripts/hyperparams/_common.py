from __future__ import annotations


DEFAULT_TOTAL_TIMESTEPS = 10_000_000
DEFAULT_NUM_SEEDS = 3
DEFAULT_NUM_ENVS = 8
DEFAULT_NUM_STEPS = 128
DEFAULT_IMAGE_SIZE = 64


def base_args(maze: str) -> dict:
    return {
        "maze": maze,
        "total_timesteps": DEFAULT_TOTAL_TIMESTEPS,
        "num_seeds": DEFAULT_NUM_SEEDS,
        "n_envs": DEFAULT_NUM_ENVS,
        "n_steps": DEFAULT_NUM_STEPS,
        "n_epochs": 4,
        "image_size": DEFAULT_IMAGE_SIZE,
        "learning_rate": [3e-4, 1e-4],
        "gae_lambda": [0.9, 0.95],
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "gru_hidden_size": 256,
        "cnn_features_dim": 256,
        "action_concat": True,
        "steps_log_freq": 1,
        "update_log_freq": 1,
    }


def make_hparams(
    *,
    experiment_name: str,
    maze: str,
    algorithm: str,
    overrides: dict | None = None,
) -> dict:
    args = base_args(maze)
    if overrides is not None:
        args.update(overrides)
    return {
        "file_name": f"runs_{experiment_name}.txt",
        "command": f".venv/bin/python main.py --algorithm {algorithm}",
        "args": [{**args, "study_name": experiment_name}],
    }
