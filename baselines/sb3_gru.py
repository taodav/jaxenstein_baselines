"""GRU recurrent SB3 policies and compact CNNs for image PPO baselines."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch as th
from gymnasium import spaces
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticCnnPolicy
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.distributions import Distribution
from stable_baselines3.common.preprocessing import is_image_space
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import Schedule
from torch import nn


class DataEfficientCNN(BaseFeaturesExtractor):
    """Small image feature extractor inspired by Rainbow's data-efficient CNN."""

    def __init__(
        self,
        observation_space: spaces.Space,
        features_dim: int = 256,
        normalized_image: bool = False,
    ) -> None:
        assert isinstance(observation_space, spaces.Box), (
            "DataEfficientCNN must be used with a Box image observation space, "
            f"not {observation_space}"
        )
        assert is_image_space(
            observation_space,
            check_channels=False,
            normalized_image=normalized_image,
        ), (
            "DataEfficientCNN expects channel-first uint8 images in [0, 255], "
            f"got {observation_space}"
        )
        super().__init__(observation_space, features_dim)

        n_input_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=5, stride=5, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=5, stride=5, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )

        with th.no_grad():
            n_flatten = self.cnn(th.as_tensor(observation_space.sample()[None]).float()).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.linear(self.cnn(observations))


class CnnGruPolicy(RecurrentActorCriticCnnPolicy):
    """CNN actor-critic recurrent policy using GRUs for policy and value paths."""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: list[int] | dict[str, list[int]] | None = None,
        activation_fn: type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_class: type[BaseFeaturesExtractor] = DataEfficientCNN,
        features_extractor_kwargs: dict[str, Any] | None = None,
        share_features_extractor: bool = True,
        normalize_images: bool = True,
        optimizer_class: type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: dict[str, Any] | None = None,
        gru_hidden_size: int = 256,
        shared_lstm: bool = False,
        enable_critic_lstm: bool = True,
    ):
        self.gru_hidden_size = gru_hidden_size

        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            lr_schedule=lr_schedule,
            net_arch=[] if net_arch is None else net_arch,
            activation_fn=activation_fn,
            ortho_init=ortho_init,
            use_sde=use_sde,
            log_std_init=log_std_init,
            full_std=full_std,
            use_expln=use_expln,
            squash_output=squash_output,
            features_extractor_class=features_extractor_class,
            features_extractor_kwargs=features_extractor_kwargs,
            share_features_extractor=share_features_extractor,
            normalize_images=normalize_images,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            lstm_hidden_size=gru_hidden_size,
            n_lstm_layers=1,
            shared_lstm=shared_lstm,
            enable_critic_lstm=enable_critic_lstm,
        )

        self.lstm_actor = nn.GRU(
            self.features_dim,
            gru_hidden_size,
            num_layers=1,
        )
        if self.enable_critic_lstm:
            self.lstm_critic = nn.GRU(
                self.features_dim,
                gru_hidden_size,
                num_layers=1,
            )

        self.lstm_hidden_state_shape = (1, 1, gru_hidden_size)
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

    @staticmethod
    def _process_sequence(
        features: th.Tensor,
        gru_states: tuple[th.Tensor, th.Tensor],
        episode_starts: th.Tensor,
        gru: nn.GRU,
    ) -> tuple[th.Tensor, tuple[th.Tensor, th.Tensor]]:
        n_seq = gru_states[0].shape[1]
        hidden_state = gru_states[0]
        features_sequence = features.reshape((n_seq, -1, gru.input_size)).swapaxes(0, 1)
        episode_starts = episode_starts.reshape((n_seq, -1)).swapaxes(0, 1)

        if th.all(episode_starts == 0.0):
            gru_output, hidden_state = gru(features_sequence, hidden_state)
            gru_output = th.flatten(gru_output.transpose(0, 1), start_dim=0, end_dim=1)
            return gru_output, (hidden_state, th.zeros_like(hidden_state))

        gru_output = []
        for features_t, episode_start in zip(features_sequence, episode_starts, strict=True):
            hidden_t, hidden_state = gru(
                features_t.unsqueeze(dim=0),
                (1.0 - episode_start).view(1, n_seq, 1) * hidden_state,
            )
            gru_output.append(hidden_t)

        gru_output = th.flatten(th.cat(gru_output).transpose(0, 1), start_dim=0, end_dim=1)
        return gru_output, (hidden_state, th.zeros_like(hidden_state))

    def get_distribution(
        self,
        obs: th.Tensor,
        lstm_states: tuple[th.Tensor, th.Tensor],
        episode_starts: th.Tensor,
    ) -> tuple[Distribution, tuple[th.Tensor, ...]]:
        distribution, gru_states = super().get_distribution(obs, lstm_states, episode_starts)
        return distribution, gru_states

    def forward(
        self,
        obs: th.Tensor,
        lstm_states: RNNStates,
        episode_starts: th.Tensor,
        deterministic: bool = False,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, RNNStates]:
        return super().forward(obs, lstm_states, episode_starts, deterministic)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            dict(
                gru_hidden_size=self.gru_hidden_size,
            )
        )
        return data
