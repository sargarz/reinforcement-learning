from gymnasium.envs.registration import register

register(
    id="Cat&Mouse_Grid/GridWorld-v0",
    entry_point="Cat&Mouse_Grid.envs:GridWorldEnv",
)
