from gymnasium.envs.registration import register

from .asv_grid_env import ASVGridEnv

register(
    id="ASVGrid-v0",
    entry_point="src.envs.asv_grid_env:ASVGridEnv",
)

__all__ = ["ASVGridEnv"]
