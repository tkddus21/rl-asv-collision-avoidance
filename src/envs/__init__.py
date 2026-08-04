from gymnasium.envs.registration import register

from .asv_grid_env import ASVGridEnv
from .asv_ocean_env import ASVOceanEnv

register(
    id="ASVGrid-v0",
    entry_point="src.envs.asv_grid_env:ASVGridEnv",
)
register(
    id="ASVOcean-v0",
    entry_point="src.envs.asv_ocean_env:ASVOceanEnv",
)

__all__ = ["ASVGridEnv", "ASVOceanEnv"]
