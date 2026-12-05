import gymnasium as gym

from .gridmaze import GridMazeEnv, render_rgb
from .model import MazeModel

if "MazeBench-v0" not in gym.registry:
    gym.register(id="MazeBench-v0", entry_point="mazebench.envs.gridmaze:GridMazeEnv")

__all__ = ["GridMazeEnv", "MazeModel", "render_rgb"]
