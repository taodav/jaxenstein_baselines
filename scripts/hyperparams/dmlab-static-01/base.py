from __future__ import annotations


MAZE = "dmlab-static-01"
DEFAULT_TOTAL_TIMESTEPS = 50_000_000
DEFAULT_NUM_SEEDS = 5
DEFAULT_NUM_ENVS = 256
DEFAULT_NUM_STEPS = 128
DEFAULT_IMAGE_SIZE = 64


def base_args() -> dict:
    return {
        "maze": MAZE,
        "total_timesteps": DEFAULT_TOTAL_TIMESTEPS,
        "num_seeds": DEFAULT_NUM_SEEDS,
        "n_envs": DEFAULT_NUM_ENVS,
        "n_steps": DEFAULT_NUM_STEPS,
        "n_epochs": 4,
        "image_size": DEFAULT_IMAGE_SIZE,
        "learning_rate": 2.5e-4,
        "gae_lambda": 0.95,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "gru_hidden_size": 256,
        "cnn_features_dim": 256,
        "action_concat": True,
        "steps_log_freq": 16,
        "update_log_freq": 40,
        "progress_log_freq": 40,
    }


def make_hparams(
    *,
    experiment_name: str,
    algorithm: str,
    overrides: dict | None = None,
) -> dict:
    args = base_args()
    if overrides is not None:
        args.update(overrides)
    return {
        "file_name": f"runs_{experiment_name}.txt",
        "command": f"uv run python main.py --algorithm {algorithm}",
        "args": [{**args, "study_name": experiment_name}],
    }
