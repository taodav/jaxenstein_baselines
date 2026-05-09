# jaxenstein_baselines
Baselines for the JAXENSTEIN environment.

## Recurrent PPO Timing Runs

SB3 ViZDoom baseline:

```bash
.venv/bin/python scripts/train_sb3_recurrent_ppo_vizdoom.py \
  --env VizdoomMyWayHome-v1 \
  --total-timesteps 1000000 \
  --n-envs 8 \
  --device cuda \
  --update-log-freq 1 \
  --run-dir runs/sb3_recurrent_ppo_vizdoom_1m
```

JAXENSTEIN baseline:

```bash
.venv/bin/python -m baselines.ppo_rnn \
  --maze my-way-home \
  --total-timesteps 1000000 \
  --n-envs 8 \
  --num-seeds 1 \
  --update-log-freq 1 \
  --run-dir runs/jax_ppo_rnn_jaxenstein_1m
```

## Random Policy Timing Runs

Miniworld:

```bash
.venv/bin/python -m scripts.random_policy_miniworld \
  --env MiniWorld-Hallway-v0 \
  --steps 10000 \
  --obs-width 64 \
  --obs-height 64 \
  --save-gif runs/miniworld_random.gif
```

JAXENSTEIN:

```bash
.venv/bin/python -m scripts.random_policy_jaxenstein \
  --maze simple \
  --steps 10000 \
  --save-gif runs/jaxenstein_random.gif
```

ViZDoom:

```bash
.venv/bin/python -m scripts.random_policy_vizdoom \
  --env VizdoomMyWayHome-v1 \
  --steps 10000 \
  --save-gif runs/vizdoom_random.gif
```
