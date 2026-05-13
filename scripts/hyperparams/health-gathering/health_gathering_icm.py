from pathlib import Path

from baselines.utils.file_system import import_module_from_path


base = import_module_from_path(Path(__file__).with_name("base.py"))
exp_name = Path(__file__).stem
hparams = base.make_hparams(
    experiment_name=exp_name,
    algorithm="icm",
    overrides={
        "icm_learning_rate": [3e-4, 1e-4],
        "icm_reward_coef": [0.1, 1.0, 10.0],
        "icm_latent_size": 128,
        "icm_hidden_size": 256,
        "icm_update_epochs": 1,
    },
)
