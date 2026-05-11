from pathlib import Path

from baselines.utils.file_system import import_module_from_path


base = import_module_from_path(Path(__file__).with_name("base.py"))
exp_name = Path(__file__).stem
hparams = base.make_hparams(experiment_name=exp_name, algorithm="ppo")
