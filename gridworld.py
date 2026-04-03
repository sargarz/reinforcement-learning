from enum import Enum
from pathlib import Path
import time
import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np
from gymnasium.envs.registration import register
from dp import value_iteration
from mc import mc_control_epsilon_greedy
from td import sarsa_control_epsilon_greedy

# Define the 4 possible moves for agent
class Actions(Enum):
    right = 0
    up = 1
    left = 2
    down = 3

class GridWorldEnv(gym.Env):
    # Setup for the Pygame window and frame rate
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None, size=4, max_steps=50, use_apple_background=True):
        self.size = size  
        self.window_size = 512 
        self.max_steps = max_steps
        self.sprite_surfaces = {}
        self._scaled_sprites = {}
        self._sprite_tile_size = None

        # Option to use apple as background
        self.use_apple_background = use_apple_background
        self.apple_background_path = Path("sprites/floor.png")
        self.apple_background_surface = None

        # The mouse's hardcoded path from bottom-left to top-right
        self.mouse_path = [
            np.array([0, 3]), np.array([1, 3]), np.array([2, 3]), np.array([3, 3]), 
            np.array([3, 2]), np.array([3, 1]), np.array([3, 0])
        ]
        self.mouse_path_tuples = {tuple(p) for p in self.mouse_path}
        
        self.cheese_location = self.mouse_path[-1] # The mouse is heading for the cheese
        
        self.action_space = spaces.Discrete(4) # 4 moves: 0, 1, 2, 3
        
        self.observation_space = spaces.Discrete((self.size**2) * len(self.mouse_path))

        # Maps the action numbers to actual coordinate changes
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
        
        self.walls = set()
        self._setup_fixed_walls() # Put the fences in the grid
        self._build_P() # Pre-calculate all transition probabilities for DP algorithms

    def _get_sprite_paths(self):
        # Path for the sprites (cat,mouse,cheese)
        return {
            "cat": Path("sprites/cat2.png"),
            "mouse": Path("sprites/mouse2.png"),
            "cheese": Path("sprites/cheese2.png"),
        }

    def _ensure_sprites_loaded(self):
        if self.sprite_surfaces and (not self.use_apple_background or self.apple_background_surface is not None):
            return

        base_dir = Path(__file__).resolve().parent
        for name, sprite_path in self._get_sprite_paths().items():
            sprite_path = Path(sprite_path)
            if not sprite_path.is_absolute():
                sprite_path = (base_dir / sprite_path).resolve()
            if not sprite_path.is_file():
                continue
            self.sprite_surfaces[name] = pygame.image.load(str(sprite_path))

        # Load apple background if needed
        if self.use_apple_background and self.apple_background_surface is None:
            apple_path = self.apple_background_path
            if not apple_path.is_absolute():
                apple_path = (base_dir / apple_path).resolve()
            if apple_path.is_file():
                self.apple_background_surface = pygame.image.load(str(apple_path)).convert()

    def _get_scaled_sprite(self, sprite_name, target_size):
        if sprite_name not in self.sprite_surfaces:
            return None

        # Use a tuple of (name, size) as the cache key to allow mixed sprite sizes safely
        cache_key = (sprite_name, target_size)

        if cache_key not in self._scaled_sprites:
            self._scaled_sprites[cache_key] = pygame.transform.smoothscale(
                self.sprite_surfaces[sprite_name],
                (target_size, target_size),
            )

        return self._scaled_sprites[cache_key]

    def _setup_fixed_walls(self):
        # Coordinates of where we want the red walls to be
        predefined_walls = [
            ((2, 0), (3, 0)), 
            ((1, 1), (2, 1)), 
            ((1, 1), (1, 2)), 
            ((2, 2), (2, 3))  
        ]
        # Add both directions so movement checks are symmetric.
        self.walls.update((a, b) for a, b in predefined_walls)
        self.walls.update((b, a) for a, b in predefined_walls)

    def _build_P(self):
        # This creates the big dictionary needed for WG2
        # It tells the agent: "If I'm in state S and do action A, where do I go and what's the reward?"
        n_actions = getattr(self.action_space, 'n', 4)
        n_states = getattr(self.observation_space, 'n', self.size**2 * len(self.mouse_path))
        self.P = {s: {a: [] for a in range(n_actions)} for s in range(n_states)}
        for state in range(n_states):
            mouse_idx = state % len(self.mouse_path)
            cat_1d = state // len(self.mouse_path)
            cat_loc = np.array([cat_1d // self.size, cat_1d % self.size])
            
            # If cat already caught the mouse, this state is done
            if np.array_equal(cat_loc, self.mouse_path[mouse_idx]):
                for a in range(n_actions):
                    self.P[state][a] = [(1.0, state, 0.0, True)]
                continue

            for a in range(n_actions):
                direction = self._action_to_direction[a]
                # Check if the move is legal (no walls or grid edges)
                if self._is_valid_move(cat_loc, direction):
                    next_cat_loc = cat_loc + direction
                else:
                    next_cat_loc = cat_loc
                    
                term = np.array_equal(next_cat_loc, self.mouse_path[mouse_idx])
                next_mouse_idx = mouse_idx
                
                # If cat missed, mouse takes its deterministic step
                if not term:
                    if next_mouse_idx < len(self.mouse_path) - 1:
                        next_mouse_idx += 1
                    term = np.array_equal(next_cat_loc, self.mouse_path[next_mouse_idx])
                    
                # Assign rewards: +1 for catching mouse, small penalty for every step taken
                reward = 1.0 if term else -0.01
                next_cat_1d = next_cat_loc[0] * self.size + next_cat_loc[1]
                next_state = next_cat_1d * len(self.mouse_path) + next_mouse_idx
                self.P[state][a] = [(1.0, next_state, reward, term)]

    def _get_obs(self):
        # Flattens 2D cat position and mouse step into a single integer ID for the agent
        cat_1d = self._cat_location[0] * self.size + self._cat_location[1]
        return cat_1d * len(self.mouse_path) + self.mouse_step_index

    def _get_info(self):
        # Extra info we might want to track, like distance, steps, and time
        elapsed_seconds = time.perf_counter() - self.episode_start_time
        return {
            "distance": np.linalg.norm(
                self._cat_location - self._mouse_location, ord=1
            ),
            "steps": self.current_step,
            "elapsed_seconds": elapsed_seconds,
        }

    def _is_valid_move(self, current_pos, direction):
        # Helper to make sure the cat/mouse doesn't walk through walls or off the grid
        target_pos = current_pos + direction
        return (
            0 <= target_pos[0] < self.size
            and 0 <= target_pos[1] < self.size
            and (tuple(current_pos), tuple(target_pos)) not in self.walls
        )

    def reset(self, seed=None, options=None):
        # Reset everything to start a new episode
        super().reset(seed=seed, options=options)

        self.current_step = 0 # Reset time counter
        self.episode_start_time = time.perf_counter()

        self.mouse_step_index = 0
        self._mouse_location = self.mouse_path[self.mouse_step_index]

        # Randomize cat starting position (exploring starts for monte carlo)
        while True:
            self._cat_location = self.np_random.integers(0, self.size, size=2, dtype=int)

            spawned_on_path = tuple(self._cat_location) in self.mouse_path_tuples
            dist = np.linalg.norm(self._cat_location - self._mouse_location, ord=1)

            if not spawned_on_path and dist >= 3:
                break

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def _move_mouse(self):
        # Moves the mouse one step forward along its fixed path
        if self.mouse_step_index < len(self.mouse_path) - 1:
            self.mouse_step_index += 1
            self._mouse_location = self.mouse_path[self.mouse_step_index]

    def step(self, action):
        # This runs every time the agent makes a choice
        self.current_step += 1 

        direction = self._action_to_direction[action]
        
        # 1. Cat moves if the path is clear
        if self._is_valid_move(self._cat_location, direction):
            self._cat_location = self._cat_location + direction
        
        terminated = np.array_equal(self._cat_location, self._mouse_location)
        
        # 2. Mouse moves if it hasn't been caught yet
        if not terminated:
            self._move_mouse()
            terminated = np.array_equal(self._cat_location, self._mouse_location)
        
        reward = 1.0 if terminated else -0.01  
        
        # 3. Stop if we've hit the max step limit (Truncation)
        truncated = self.current_step >= self.max_steps

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, truncated, info

    def render(self):
        # Standard Gymnasium render function
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def _render_frame(self):
        # All the visual code for Pygame (Cheese, Mouse, Cat, Grid, Walls)
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        elif not pygame.get_init():
            pygame.init()
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        self._ensure_sprites_loaded()

        canvas = pygame.Surface((self.window_size, self.window_size))
        if self.use_apple_background and self.apple_background_surface is not None:
            # Scale apple image to fit window
            apple_bg = pygame.transform.smoothscale(self.apple_background_surface, (self.window_size, self.window_size))
            canvas.blit(apple_bg, (0, 0))
        else:
            canvas.fill((255, 255, 255))
        pix_square_size = self.window_size / self.size
        tile_size = int(pix_square_size)

        # Draw the cheese 
        if self.mouse_step_index < len(self.mouse_path) - 1:
            small_tile_size = int(tile_size * 0.6) # Shrink to 60%
            offset = (tile_size - small_tile_size) // 2 # Offset to center the sprite

            cheese_sprite = self._get_scaled_sprite("cheese", small_tile_size)
            if cheese_sprite is not None:
                canvas.blit(
                    cheese_sprite,
                    (int(self.cheese_location[0] * pix_square_size) + offset, 
                     int(self.cheese_location[1] * pix_square_size) + offset),
                )
            else:
                # Fallback: Shrink the polygon points closer to the center
                pygame.draw.polygon(
                    canvas,
                    (255, 215, 0), 
                    [
                        (self.cheese_location[0] * pix_square_size + pix_square_size * 0.35, self.cheese_location[1] * pix_square_size + pix_square_size * 0.65),
                        (self.cheese_location[0] * pix_square_size + pix_square_size * 0.5, self.cheese_location[1] * pix_square_size + pix_square_size * 0.35),
                        (self.cheese_location[0] * pix_square_size + pix_square_size * 0.65, self.cheese_location[1] * pix_square_size + pix_square_size * 0.65),
                    ]
                )

        # Draw the tiny mouse (gray square)
        small_tile_size = int(tile_size * 0.6)
        offset = (tile_size - small_tile_size) // 2

        mouse_sprite = self._get_scaled_sprite("mouse", small_tile_size)
        if mouse_sprite is not None:
            canvas.blit(
                mouse_sprite,
                (int(self._mouse_location[0] * pix_square_size) + offset, 
                 int(self._mouse_location[1] * pix_square_size) + offset),
            )
        else:
            # Fallback: Increase offset to 0.45 and shrink width/height to 0.1
            mouse_rect = pygame.Rect(
                tuple((pix_square_size * (self._mouse_location + 0.45)).tolist()),
                (pix_square_size * 0.1, pix_square_size * 0.1),
            )
            pygame.draw.rect(
                canvas,
                (128, 128, 128),
                mouse_rect,
            )
        
        # Draw the cat (orange circle)
        cat_sprite = self._get_scaled_sprite("cat", tile_size)
        if cat_sprite is not None:
            canvas.blit(
                cat_sprite,
                (int(self._cat_location[0] * pix_square_size), int(self._cat_location[1] * pix_square_size)),
            )
        else:
            cat_center = tuple(((self._cat_location + 0.5) * pix_square_size).tolist())
            pygame.draw.circle(
                canvas,
                (255, 165, 0),
                cat_center,
                pix_square_size / 3,
            )

        # Draw the faint gray grid lines
        for x in range(self.size + 1):
            pygame.draw.line(canvas, (200, 200, 200), (0, pix_square_size * x), (self.window_size, pix_square_size * x), width=2)
            pygame.draw.line(canvas, (200, 200, 200), (pix_square_size * x, 0), (pix_square_size * x, self.window_size), width=2)

        # Draw the thick dark brown wall fences
        for w in self.walls:
            c1, c2 = w
            if c1 < c2: 
                if c1[0] != c2[0]: 
                    x_pix = c2[0] * pix_square_size
                    y_start = c1[1] * pix_square_size
                    y_end = (c1[1] + 1) * pix_square_size
                    # Darker brown (60, 40, 30) and thicker width=14
                    pygame.draw.line(canvas, (60, 40, 30), (x_pix, y_start), (x_pix, y_end), width=14)
                else: 
                    x_start = c1[0] * pix_square_size
                    x_end = (c1[0] + 1) * pix_square_size
                    y_pix = c2[1] * pix_square_size
                    # Darker brown (60, 40, 30) and thicker width=14
                    pygame.draw.line(canvas, (60, 40, 30), (x_start, y_pix), (x_end, y_pix), width=14)

        if self.render_mode == "human":
            if self.window is None:
                pygame.init()
                pygame.display.init()
                self.window = pygame.display.set_mode((self.window_size, self.window_size))
            if self.clock is None:
                self.clock = pygame.time.Clock()
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))

    def close(self):
        # Shut down Pygame safely
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()

# Register the environment so we can call it with gym.make()
register(
    id='CatAndMouse-v0',
    entry_point='__main__:GridWorldEnv',
)

if __name__ == "__main__":
    # Toggle between 'mc', 'dp', or 'sarsa' control
    control_policy = "sarsa"
    # Train with MC and SARSA control on a non-rendered env for speed.
    train_env = gym.make('CatAndMouse-v0', render_mode=None, size=4, max_steps=50)
    
    Q_mc, greedy_policy, mc_cum_rewards, mc_values_per_ep = mc_control_epsilon_greedy(
        train_env,
        num_episodes=5000,
        epsilon=0.2,
        epsilon_decay=0.999,
        min_epsilon=0.05,
        discount_factor=0.99,
        max_steps=50,
        seed=0,
    )

    Q_sarsa, sarsa_greedy_policy, sarsa_cum_rewards, sarsa_values_per_ep = sarsa_control_epsilon_greedy(
        train_env,
        num_episodes=5000,
        alpha=0.1,
        epsilon=0.2,
        epsilon_decay=0.999,
        min_epsilon=0.05,
        discount_factor=0.99,
        max_steps=50,
        seed=0,
    )
    train_env.close()

    # Build a DP policy from the known model for comparison/use.
    dp_env = gym.make('CatAndMouse-v0', render_mode=None, size=4, max_steps=50)
    dp_policy, dp_values = value_iteration(dp_env.unwrapped, discount=0.99)
    dp_env.close()

    # Visual test run using either MC, DP, or SARSA action selection.
    env = gym.make('CatAndMouse-v0', render_mode="human", size=4, max_steps=50)
    obs, info = env.reset()
    done = False
    policy_to_action = {
        "mc": lambda o: greedy_policy(o),
        "dp": lambda o: int(np.argmax(dp_policy[o])),
        "sarsa": lambda o: sarsa_greedy_policy(o),
    }
    while not done:
        action = policy_to_action.get(control_policy, policy_to_action["sarsa"])(obs)

        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            print(f"The Cat caught the Mouse in {info['steps']} steps and {info['elapsed_seconds']:.2f} seconds!")
            done = True
        elif truncated:
            print(f"Time's up! The Mouse escaped after {info['steps']} steps and {info['elapsed_seconds']:.2f} seconds!")
            done = True

        pygame.time.wait(100)

    env.close()