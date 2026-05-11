from pathlib import Path

from baselines.utils.file_system import import_module_from_path


base = import_module_from_path(Path(__file__).with_name("base.py"))
exp_name = Path(__file__).stem
hparams = base.make_hparams(
    experiment_name=exp_name,
    algorithm="rnd",
    overrides={
        "rnd_reward_coef": [0.1, 1.0, 10.0],
        "rnd_loss_coef": [0.01, 0.1],
        "rnd_hidden_size": 128,
        "rnd_output_size": 128,
        "rnd_num_layers": 2,
        "intrinsic_advantage_coef": 1.0,
    },
)
