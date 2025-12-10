import time
import numpy as np
import math
from typing import List, Dict, Any, Optional

import gymnasium as gym
from gymnasium.envs.registration import register

import pymunk
from pymunk import Vec2d, Space
import pygame

register(
    id="Suika-v0",
    entry_point="suika_env_pymunk:SuikaEnv",
)


def mulberry32(seed: int):
    state = seed & 0xFFFFFFFF
    def rng():
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = state
        t = (t ^ (t >> 15)) * (t | 1)
        t &= 0xFFFFFFFF
        t ^= t + ((t ^ (t >> 7)) * (t | 61) & 0xFFFFFFFF)
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return rng


class SuikaEnv(gym.Env):
    metadata = {"render_modes": ["human", "none", "rgb_array"], "render_fps": 30}

    def __init__(self, width: float = 6.4, height: float = 9.6, render_mode: Optional[str] = None, limit: Optional[int] = None, obs_mode: str = "bins", num_bins: int = 8, seed = None):
        """Initialize instant of Suika Gym Env
        
        @params
            -width: width of suika container
            -height: height of suika container
            -render_mode: human, rgb_array, None
            -limit: limit number of bodies recorded
            -obs_mode: input space can be purely bodies or bins
            -num_bins: numbers of bins to split container space if using bins obs_mode
            -seed: set seed for random number generation"""

        self.render_mode = render_mode
        self._width = width
        self._height = height
        self._obs_mode = obs_mode

        self._state = "MENU"
        self._seed = seed
        self._rand = None
        self._bodies: List[pymunk.Body] = []
        self._bounds: List[pymunk.Body] = []
        self._space = pymunk.Space()
        self._space.gravity = (0, -10)
        self._create_bounds()
        self._space.on_collision(
            0, 0,
            begin=self.begin,
        )


        self._fruit_sizes = [
            {"radius": 0.24, "scoreValue": 1},
            {"radius": 0.32, "scoreValue": 3},
            {"radius": 0.40, "scoreValue": 6},
            {"radius": 0.56, "scoreValue": 10},
            {"radius": 0.64, "scoreValue": 15},
            {"radius": 0.72, "scoreValue": 21},
            {"radius": 0.84, "scoreValue": 28},
            {"radius": 0.96, "scoreValue": 36},
            {"radius": 1.28, "scoreValue": 45},
            {"radius": 1.60, "scoreValue": 55},
            {"radius": 1.92, "scoreValue": 66},
        ]
        self._score = 0
        self._fruits_merged = [0] * len(self._fruit_sizes)
        self._next_fruit_size = 0

        self._num_bins = num_bins
        
        # define action and observation space
        self.action_space = gym.spaces.Box(low=0.0, high=self._width, shape=(), dtype=float)
        if self._obs_mode == "big_bins" or self._obs_mode == "small_bins" or self._obs_mode == "bins":
            obs_len = (self._num_bins * 3) + 7  
        elif self._obs_mode == "bodies":
            self._limit = limit if limit is not None else 50
            obs_len = (self._limit * 3) + 7  
        elif self._obs_mode == "None":
            obs_len = self._num_bins * 3
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(obs_len,), dtype=np.float32
        )

        # helpers for reward/observation calculation
        self._column_center_mass = np.array([])
        self._flatness = 0.0
        self._watermelon = False
        

        if self.render_mode == "human" or self.render_mode == "rgb_array":
            pygame.init()
            self._scale = 60
            self._screen = pygame.display.set_mode((int(width * self._scale + 150), int(height * self._scale + 150)))
            self._clock = pygame.time.Clock()
            self._font = pygame.font.SysFont(None, 24)
            self._fruit_colors = [
                (139, 0, 0), (255, 102, 102), (128, 0, 128),
                (255, 200, 124), (255, 140, 0), (255, 0, 0),
                (255, 255, 224), (255, 182, 193), (255, 255, 0),
                (144, 238, 144), (0, 128, 0)
            ]


    def _set_next_fruit_size(self):
        """ 
        Sets next fruit size based on self._rand
        """
        self._next_fruit_size = int(self._rand() * 5)

    def calculate_score(self):
        """
        Calculates and sets total score of game
        """
        self._score = sum(self._fruit_sizes[i]["scoreValue"] * count for i, count in enumerate(self._fruits_merged))

    def seed(self, seed=None):
        """
        Set random number generation based on seed
        
        :param seed: seed for rng
        """
        if seed is None:
            seed = np.random.randint(2**32 - 1)

        self._seed = seed
        self._rand = mulberry32(self._seed)   # RNG based on actual seed

        return self._seed

    def reset(self, seed: Optional[int] = None):
        """
        Reset game back to starting position
        
        :param seed: set seed for rng
        """

        self._space = pymunk.Space()
        self._space.gravity = (0, -10)
        self._space.on_collision(
            0, 0,
            begin=self.begin,
            data=None
        )
        self._bodies = []
        self._bounds = []
        self._score = 0

        self._fruits_merged = [0] * len(self._fruit_sizes)

        self._last_score = 0
        self._merges_this_step = 0
        self._column_center_mass = np.zeros(4)
        self._flatness = 0.0
        self._watermelon = False
        # per-step and per-episode reward component tracking
        self._reward_components = {}
        self._episode_reward_components = {
            "score_delta": 0.0,
            "merges": 0.0,
            "com": 0.0,
            "watermelon": 0.0,
            "flatness": 0.0,
            "total": 0.0,
        }

        self._state = "READY"
        if seed is not None:
            self.seed(seed)

    # If the env has never been seeded → seed it now
        if self._rand is None:
            self.seed(np.random.randint(2**32 - 1))
        
        self._set_next_fruit_size()
        self._create_bounds()
        obs = self._get_observation()
        info = self._get_info()
        return obs, info

    def _create_bounds(self):
        """
        Creates boundaries of container
        """
        thickness = 0.05
        static_body = self._space.static_body
        # floor
        floor = pymunk.Segment(static_body, (0, 0), (self._width, 0), thickness)
        floor.friction = 1.0
        floor.collision_type = 1
        self._space.add(floor)
        self._bounds.append(floor)
        # left wall
        left = pymunk.Segment(static_body, (0, 0), (0, self._height), thickness)
        left.collision_type = 1
        left.friction = 1.0
        self._space.add(left)
        self._bounds.append(left)
        # right wall
        right = pymunk.Segment(static_body, (self._width, 0), (self._width, self._height), thickness)
        right.collision_type = 1 
        right.friction = 1.0
        self._space.add(right)
        self._bounds.append(right)

    def _add_fruit(self, x: float, size_index: int, y: float = None):
        """
        Drops/adds fruit at location selected


        :param x: x location of fruit
        :type x: float
        :param size_index: size/type of fruit
        :type size_index: int
        :param y: y lovation of fruit
        :type y: float
        """
        r = self._fruit_sizes[size_index]["radius"]
        if y is None:
            y = self._height - r - 0.1
        mass = 1
        moment = pymunk.moment_for_circle(mass, 0, r)
        body = pymunk.Body(mass, moment)
        body.position = (x, y)
        shape = pymunk.Circle(body, r)
        shape.friction = 0.3
        shape.elasticity = 0.1
        shape.collision_type = 0
        shape.user_data = {"sizeIndex": size_index}
        self._space.add(body, shape)
        self._bodies.append(body)
        return body

    def begin(self, arbiter, space, data):
        """
        Collision handler for bodies in pymunk. Merges if fruit of same type collide.
        """

        a_shape, b_shape = arbiter.shapes
        b1, b2 = id(a_shape.body), id(b_shape.body)

        if a_shape.body not in self._bodies or b_shape.body not in self._bodies:
            return False


        ua, ub = getattr(a_shape, "user_data", {}), getattr(b_shape, "user_data", {})
        sa, sb = ua.get("sizeIndex", -1), ub.get("sizeIndex", -2)



        if sa != sb:
            return True
        
        # calculate new fruit position and size
        mx = (a_shape.body.position[0] + b_shape.body.position[0]) / 2
        my = (a_shape.body.position[1] + b_shape.body.position[1]) / 2
        new_size = sa + 1

        # merge fruits
        if new_size < len(self._fruit_sizes):
            self._add_fruit(mx, new_size, my)
            self._fruits_merged[sa] += 1
            self.calculate_score()
            self._merges_this_step += 1

            # remove bodies from the space and from the our tracker
            if a_shape.body in self._bodies: self._bodies.remove(a_shape.body)
            if b_shape.body in self._bodies: self._bodies.remove(b_shape.body)
            space.remove(a_shape, a_shape.body, b_shape, b_shape.body)

        return False
    



    def step(self, action_x: float, dt: float = 1/60.0, max_substeps: int = 300):
        """
        Step for gym environment. Drops fruit at action x, Simulates physics, Return observation and info
        
        :param action_x: x location of fruit drop
        :type action_x: float
        :param dt: speed at which to simulate physics
        :type dt: float
        :param max_substeps: max number of steps of physics simulation before returning observation
        :type max_substeps: int
        """

        if self._state != "READY":
            return self._get_observation(), 0.0, True, False, {}

        self._last_score = self._score
        x = max(self._next_fruit_size, min(self._width - self._next_fruit_size, action_x))
        self._add_fruit(x, self._next_fruit_size)
        self._set_next_fruit_size()

        consecutive_settled = 0
        substep = 0
        settle_velocity_threshold = 0.01
        settle_consecutive_steps = 8

        while substep < max_substeps and consecutive_settled < settle_consecutive_steps:
            substep += 1
            self._space.step(dt)
            max_vel = max((body.velocity.length for body in self._bodies), default=0.0)
            consecutive_settled = consecutive_settled + 1 if max_vel <= settle_velocity_threshold else 0

        for body in self._bodies:
            if body.position.y > self._height:
                self._state = "LOSE"
                break

        
        terminated = self._state == "LOSE"
        truncated = False
        reward = self._get_reward(terminated)
        obs = self._get_observation()
        self._merges_this_step = 0
        info = self._get_info()
        # if the episode ended, add a summary of per-episode reward components
        if terminated:
            info["episode_reward_components"] = dict(self._episode_reward_components)
            # reset per-episode accumulators for the next episode
            for k in self._episode_reward_components.keys():
                self._episode_reward_components[k] = 0.0
        return obs, reward, terminated, truncated, info

    def render(self):
        """
        Renders game depending on render_mode (visual for human and rgb values for storing videos)
        """

        if self.render_mode != "human" and self.render_mode != "rgb_array":
            return
        
        self._screen.fill((0, 0, 0))
        height, scale = self._height, self._scale

        
        for body in self._bounds:
            pygame.draw.line(
                self._screen, (255, 255, 255),
                (int(body.a.x * scale + 75), int((height - body.a.y) * scale + 100)),
                (int(body.b.x * scale + 75), int((height - body.b.y) * scale + 100)),
                4
            )

        for body in self._bodies:
            for shape in body.shapes:
                ud = getattr(shape, "user_data", {})
                sizeIndex = ud.get("sizeIndex", 0)
                x = int(body.position.x * scale) + 75
                y = int((height - body.position.y) * scale) + 100
                r = int(shape.radius * scale)
                pygame.draw.circle(self._screen, self._fruit_colors[sizeIndex], (x, y), r)

        next_r = int(self._fruit_sizes[self._next_fruit_size]["radius"] * scale)
        pygame.draw.circle(self._screen, self._fruit_colors[self._next_fruit_size], (int(self._width * scale + 100), 50), next_r)
        text = self._font.render(f"Score: {self._score} | {self._state}", True, (255, 255, 255))
        self._screen.blit(text, (10, 10))
        
        if self.render_mode == "human":
            pygame.display.flip()
            self._clock.tick(self.metadata.get("render_fps", 30))
            pygame.event.pump()
            return None

        elif self.render_mode == "rgb_array":
            frame = pygame.surfarray.array3d(self._screen)
            # Transpose to (H, W, C)
            frame = frame.swapaxes(0, 1)
            return frame

    def _get_observation(self):
        """
        Retrieves observation based on obs_mode
        """

        if self._obs_mode == "bins" or self._obs_mode == "big_bins" or self._obs_mode=="small_bins":
            return self._get_obs_bins()
        elif self._obs_mode == "bodies":
            return self._get_obs_bodies()
        elif self._obs_mode == "None":
            return self._get_obs_none()
        
    def _get_obs_bins(self):
        """
        Calculates top fruits of each bin for obs_mode == bins
        """
        bins = np.full((self._num_bins * 3), -1.0, dtype=np.float64)
        bin_width = self._width / self._num_bins
        for body in self._bodies:
            y = body.position.y
            if y < 0 or y > self._height:
                continue
            x = body.position.x
            bin_index = min(int(x / bin_width), self._num_bins - 1)
            if bins[bin_index * 3] < y:
                [shape] = body.shapes
                bins[bin_index * 3] = x / self._width
                bins[bin_index * 3 + 1] = y / self._height
                bins[bin_index * 3 + 2] = shape.radius / self._fruit_sizes[-1]["radius"]

        obs = np.concatenate([
            bins,
            self._column_center_mass,
            np.array([
                self._next_fruit_size / 10.0,
                self._merges_this_step / 10.0,
                self._flatness,
            ], dtype=float)  
        ])
        return obs.astype(np.float32)
    
    def _get_obs_bodies(self):
        """
        Finds top self._limit bodies for obs_mode == bodies
        """
        bodies_info = []
        sorted_bodies = sorted(self._bodies, key=lambda b: b.position.y, reverse=True)
        for body in sorted_bodies:
            y = body.position.y / self._height
            x = body.position.x / self._width
            [shape] = body.shapes
            r = shape.radius / self._fruit_sizes[-1]["radius"]
            bodies_info.append(x)
            bodies_info.append(y)
            bodies_info.append(r)
        
        bodies_info = np.array(bodies_info, dtype=np.float64)
        limit = self._limit * 3

        if bodies_info.size == 0:
            bodies_info = np.full((limit), -1.0, dtype=np.float64)

        if len(bodies_info) < limit:
            pad = np.full((limit - len(bodies_info)), -1.0, dtype=np.float64)
            bodies_info = np.append(bodies_info, pad)
        else:
            bodies_info = bodies_info[:limit]

        obs = np.concatenate([
            bodies_info,
            self._column_center_mass,
            np.array([
                self._next_fruit_size / 10.0,
                self._merges_this_step / 10.0,
                self._flatness
            ], dtype=float)
        ])
        return obs.astype(np.float32)

    def _get_obs_none(self):
        """
        Returns top fruit of bins without heuristic features
        """
        bins = np.full((self._num_bins * 3), -1.0, dtype=np.float64)
        bin_width = self._width / self._num_bins
        for body in self._bodies:
            y = body.position.y
            if y < 0 or y > self._height:
                continue
            x = body.position.x
            bin_index = min(int(x / bin_width), self._num_bins - 1)
            if bins[bin_index * 3] < y:
                [shape] = body.shapes
                bins[bin_index * 3] = x / self._width
                bins[bin_index * 3 + 1] = y / self._height
                bins[bin_index * 3 + 2] = shape.radius / self._fruit_sizes[-1]["radius"]


        return np.array(bins, dtype=np.float64)

    def _get_info(self):
        """
        Retrieves information for tracking rewards
        """

        info = {
            "total_score": self._score, 
            "state": self._state,
            "made_watermelon": self._watermelon,
        }
        # Attach per-step contribution if available
        if hasattr(self, "_reward_components") and self._reward_components:
            info["reward_components"] = dict(self._reward_components)
        return info

    def _get_reward(self, terminated: bool):
        """
        Calculates reward based on score and heuristic features
        
        :param self: Description
        :param terminated: if game over, return -1
        :type terminated: bool
        """

        if terminated:
            return -1.0
        
        reward = 0.0
        self._score_delta = self._score - self._last_score
        watermelon = self._watermelon_achieved()
        self._flatness = self._calc_flatness()
        self._column_center_mass = self._find_column_center_mass()
        self._com = np.mean(self._column_center_mass)

        

        score_weight = 0.1
        merge_weight = 0.2
        com_weight = -0.1
        watermelon_weight = 20.0
        flatness_weight = -0.1

        

        # compute each contribution separately (so we can log them)
        score_contrib = self._score_delta * score_weight
        merge_contrib = merge_weight * self._merges_this_step
        com_contrib = self._com * com_weight
        watermelon_contrib = watermelon * watermelon_weight
        flatness_contrib = self._flatness * flatness_weight

        reward = (
            score_contrib
            + merge_contrib
            + com_contrib
            + watermelon_contrib
            + flatness_contrib
        )

        # keep the breakdown on the env so the caller (callback/wrapper) can read it
        self._reward_components = {
            "score_delta": float(score_contrib),
            "merges": float(merge_contrib),
            "com": float(com_contrib),
            "watermelon": float(watermelon_contrib),
            "flatness": float(flatness_contrib),
            "total": float(reward),
        }

        # add to the episode-level accumulator
        for k, v in self._reward_components.items():
            # don't double count 'total' until we've updated total
            if k == "total":
                continue
            if k not in self._episode_reward_components:
                self._episode_reward_components[k] = 0.0
            self._episode_reward_components[k] += float(v)

        self._episode_reward_components["total"] += float(reward)
        return reward
        

    def _find_column_center_mass(self):
        bin_width = self._width / 4
        bins = [0] * 4
        bin_heights = np.zeros(4)
        bin_max_heights = [0] * 4
        for body in self._bodies:
            y = body.position.y
            if y < 0 or y > self._height:
                continue
            x = body.position.x
            [shape] = body.shapes
            bin_index = min(int(x / bin_width), 3)
            bins[bin_index] += 1
            bin_heights[bin_index] += shape.radius * body.position.y
            if bin_max_heights[bin_index] < y:
                bin_max_heights[bin_index] = y

        for i in range(4):
            bin_heights[i] = bin_heights[i] / bins[i] if bins[i] > 0 else 0.0
            bin_heights[i] = bin_heights[i] / bin_max_heights[i] if bin_max_heights[i] > 0 else 0.0
        
        return bin_heights



    def _calc_flatness(self, bins=10):
        """Higher reward = flatter top."""
        xs = [b.position.x for b in self._bodies]
        ys = [b.position.y for b in self._bodies]
        if not xs:
            return 0.0

        # divide into bins along x-axis
        bin_edges = np.linspace(0, self._width, bins + 1)
        heights = np.zeros(bins)

        for i in range(bins):
            in_bin = [ys[j] for j, x in enumerate(xs) if bin_edges[i] <= x < bin_edges[i+1]]
            heights[i] = max(in_bin) if in_bin else 0.0

        # standard deviation = roughness
        flatness = np.std(heights)  # negative: smoother = higher reward
        return flatness / self._height


    def _watermelon_achieved(self):
        if self._watermelon:
            return 0.0
        
        for body in self._bodies:
            for shape in body.shapes:
                ud = getattr(shape, "user_data", {})
                if ud.get("sizeIndex") == len(self._fruit_sizes) - 1:
                    self._watermelon = True
                    return 1.0
        return 0.0

    def close(self):
        if self.render_mode == "human":
            pygame.display.quit()
            pygame.quit()




if __name__ == '__main__':
    env = SuikaEnv(render_mode="human")
    env.reset(seed=42)
    env.step(1.0)
