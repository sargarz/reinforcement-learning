from enum import Enum
import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np
from gymnasium.envs.registration import register

class Actions(Enum):
    right = 0
    up = 1
    left = 2
    down = 3

class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None, size=3):
        # We enforce a size of 3 to keep A * S < 600 (3^2 * 3^2 * 4 = 324)
        self.size = size  
        self.window_size = 512 

        # We have 4 actions: "right", "up", "left", "down"
        self.action_space = spaces.Discrete(4)

        # The observation space is a single integer representing the combined 
        # locations of the cat and the mouse. Total states = size^4
        self.observation_space = spaces.Discrete(self.size**4)

        self._action_to_direction = {
            Actions.right.value: np.array([1, 0]),
            Actions.up.value: np.array([0, 1]),
            Actions.left.value: np.array([-1, 0]),
            Actions.down.value: np.array([0, -1]),
        }

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        self.window = None
        self.clock = None

    def _get_obs(self):
        """Converts the 2D coordinates of cat and mouse into a single 1D discrete state."""
        cat_1d = self._cat_location[0] * self.size + self._cat_location[1]
        mouse_1d = self._mouse_location[0] * self.size + self._mouse_location[1]
        # Combine them into a single integer between 0 and 80
        return cat_1d * (self.size**2) + mouse_1d

    def _get_info(self):
        return {
            "distance": np.linalg.norm(
                self._cat_location - self._mouse_location, ord=1
            )
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Randomize cat location
        self._cat_location = self.np_random.integers(0, self.size, size=2, dtype=int)

        # Randomize Mouse location, ensuring it doesn't start on the cat
        self._mouse_location = self._cat_location
        while np.array_equal(self._mouse_location, self._cat_location):
            self._mouse_location = self.np_random.integers(0, self.size, size=2, dtype=int)

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def _move_mouse(self):
        """The mouse automatically tries to move away from the cat."""
        # 50% chance the mouse moves (makes the environment stochastic, so it's catchable)
        if self.np_random.random() < 0.5: 
            best_dist = -1
            best_moves = []
            
            # 4 possible directions the mouse could run
            directions = [np.array([1, 0]), np.array([0, 1]), np.array([-1, 0]), np.array([0, -1])]
            
            for d in directions:
                new_mouse_pos = np.clip(self._mouse_location + d, 0, self.size - 1)
                
                # Calculate Manhattan distance to the cat for this hypothetical move
                dist = np.linalg.norm(self._cat_location - new_mouse_pos, ord=1)
                
                if dist > best_dist:
                    best_dist = dist
                    best_moves = [new_mouse_pos]
                elif dist == best_dist:
                    # If multiple moves give the same good distance, remember them
                    if not any(np.array_equal(new_mouse_pos, m) for m in best_moves):
                        best_moves.append(new_mouse_pos)
            
            # Pick randomly from the best evasion moves
            if best_moves:
                idx = self.np_random.integers(0, len(best_moves))
                self._mouse_location = best_moves[idx]

    def step(self, action):
        direction = self._action_to_direction[action]
        
        # 1. Move the cat (The Learning Agent)
        self._cat_location = np.clip(
            self._cat_location + direction, 0, self.size - 1
        )
        
        # Check if cat caught the Mouse immediately
        terminated = np.array_equal(self._cat_location, self._mouse_location)
        
        # 2. If the cat missed, the mouse gets a turn to run away
        if not terminated:
            self._move_mouse()
            
            # Check again just in case the mouse cornered itself
            terminated = np.array_equal(self._cat_location, self._mouse_location)
        
        # Reward: +1.0 for catching the mouse, -0.01 for every step to encourage speed
        reward = 1.0 if terminated else -0.01  
        
        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, False, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))
        pix_square_size = self.window_size / self.size

        # Draw the mouse (gray square)
        pygame.draw.rect(
            canvas,
            (128, 128, 128),
            pygame.Rect(
                pix_square_size * self._mouse_location,
                (pix_square_size, pix_square_size),
            ),
        )
        
        # Draw the cat (orange circle)
        pygame.draw.circle(
            canvas,
            (255, 165, 0),
            (self._cat_location + 0.5) * pix_square_size,
            pix_square_size / 3,
        )

        # Draw Gridlines
        for x in range(self.size + 1):
            pygame.draw.line(
                canvas, 0, (0, pix_square_size * x), (self.window_size, pix_square_size * x), width=3
            )
            pygame.draw.line(
                canvas, 0, (pix_square_size * x, 0), (pix_square_size * x, self.window_size), width=3
            )

        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()


# Register the environment
register(
    id='CatAndMouse-v0',
    entry_point='__main__:GridWorldEnv',
)

# Test the environment using gym.make
env = gym.make('CatAndMouse-v0', render_mode="human", size=3)

# Reset the environment to place the cat and mouse
obs, info = env.reset()
print(f"Starting Observation (1D state): {obs}")

# Run a quick loop to let the cat take random steps
for step in range(50):
    # Pick a random action (0=Right, 1=Up, 2=Left, 3=Down)
    action = env.action_space.sample() 
    
    # Take the step
    obs, reward, terminated, truncated, info = env.step(action)
    
    # Pause slightly so the PyGame window doesn't close instantly
    pygame.time.wait(200) 
    
    if terminated:
        print(f"The Cat caught the Mouse in {step + 1} steps!")
        break

# Close the window when finished
env.close()