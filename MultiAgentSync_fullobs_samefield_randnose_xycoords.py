import gym
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from gym.spaces import Box, Discrete, Dict


# Font locations to try, in order. The first is the original Linux training
# machine; the rest let video generation work on macOS. Falls back to PIL's
# built-in bitmap font so render_image() never crashes on a missing font.
FONT_PATHS = (
    "/home/kumquat/Downloads/aileron_0102/Aileron-Bold.otf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)


def load_font(size=20):
    for fontpath in FONT_PATHS:
        try:
            return ImageFont.truetype(fontpath, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


### coop task ###
class MultiAgentSync_fullobs(MultiAgentEnv):
    def __init__(self, config=None):
        """Config takes in width, height, and ts"""
        config = config or {}
        # Dimensions of the grid.
        self.randomize = config.get("randomize", True)
        self.randomize_miss = config.get("randomize_miss", False)
        self.width = config.get("width", 8)
        self.height = config.get("height", 8)
        self.poke_coords1 = config.get("Poke1", [0, 2])
        self.poke_coords2 = config.get("Poke2", [0, 6])
        self.water_coords1 = config.get("Water1", [5, 2])
        self.water_coords2 = config.get("Water2", [5, 6])
        self.agent1_pos = config.get("Agent1", [0, 0])
        self.agent2_pos = config.get("Agent2", [0, 6])
        # End an episode after this many timesteps.
        self.timestep_limit = config.get("ts", 200)
        self.movement_reward = config.get("movement_reward", -0.1)
        self.sync_limit = config.get(
            "sync_limit", 2
        )  # default 2 steps but record up to 5
        self.observation_space = Dict(
            {
                "nosepoke1": Discrete(self.width / 2),
                "water1": Discrete(self.width / 2),
                "otheragent1": Discrete(self.width / 2),
                "self1": Discrete(self.width / 2),
                "otherpoke1": Discrete(self.width / 2),
                "nosepoke0": Discrete(self.width / 2),
                "water0": Discrete(self.height),
                "otheragent0": Discrete(self.height),
                "self0": Discrete(self.height),
                "otherpoke0": Discrete(self.height),
            }
        )
        # 0=up, 1=right, 2=down, 3=left, 4 = nothing
        self.action_space = Discrete(5)

        # Reset env.
        self.reset()

    def reset(self):
        """Returns initial observation of next(!) episode."""
        # Row-major coords.

        if self.randomize:
            self.agent1_pos = [
                random.randint(0, self.height - 1),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.agent2_pos = [
                random.randint(0, self.height - 1),
                random.randint(int(self.width / 2), self.width - 1),
            ]
            self.water_coords1 = [
                random.randint(int(self.height / 2), self.height - 1),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.poke_coords1 = [
                random.randint(0, int(self.height / 2) - 2),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.water_coords2 = [
                random.randint(int(self.height / 2), self.height - 1),
                random.randint(int(self.width / 2), self.width - 1),
            ]
            self.poke_coords2 = [
                random.randint(0, int(self.height / 2) - 2),
                random.randint(int(self.width / 2), self.width - 1),
            ]
        # punishment for movements

        # Accumulated rewards in this episode.
        self.agent1_R = 0.0
        self.agent2_R = 0.0

        # reward availability now
        self.water_available1 = 0
        self.water_available2 = 0
        self.gotwater1 = False
        self.gotwater2 = False
        self.poke1_recorded = False  # only record the first time agent pokes if the agent stays at the nose poke
        self.poke2_recorded = False
        self.sync_poke = 0
        self.sync_poke_last_step = 0
        self.nsync = 0
        self.miss = 0
        self.miss_last_step = 0
        self.poke_history1 = np.repeat(False, 5)  # poke in the last time point
        self.poke_history2 = np.repeat(False, 5)

        self.freeze1 = 0
        self.freeze2 = 0
        self.timeout = False

        # info dict
        self.ncorrect = 0
        self.ncorrect1 = 0
        self.ncorrect2 = 0
        self.nmiss1 = 0
        self.nmiss2 = 0
        self.npoke1 = 0
        self.npoke2 = 0
        self.ndrink1 = 0
        self.ndrink2 = 0
        # How many timesteps have we done in this episode.
        self.timesteps = 0
        # generate roll out videos
        self.agent1_icon = "assets/agent1.png"
        self.agent2_icon = "assets/agent2.png"
        self.np_icon = "assets/nosepoke.png"
        self.water_icon = "assets/water.png"
        self.image_list = []
        self.grid_size = (self.width, self.height)
        # Return the initial observation in the new episode.
        return self._get_obs()

    def step(self, action: dict):
        """
        Returns (next observation, rewards, dones, infos) after having taken the given actions.

        e.g.
        `action={"agent1": action_for_agent1, "agent2": action_for_agent2}`
        """
        self.sync_poke_last_step = self.sync_poke
        self.sync_poke = 0
        self.miss_last_step = self.miss
        self.miss = 0
        self.gotwater1 = False
        self.gotwater2 = False
        # increase our time steps counter by 1.
        self.timesteps += 1
        # An episode is "done" when we reach the time step limit.
        is_done = self.timesteps >= self.timestep_limit

        # time of drinking is random
        if self.freeze1 > 0:
            self.freeze1 = self.freeze1 - 1  # no action
            r1 = 0
            events1 = []
        else:
            events1 = self._move(self.agent1_pos, action["agent1"], is_agent1=1)

            if self.timeout:
                events1 = []
            if "drink" in events1:
                self.ndrink1 += 1
            elif "poke" in events1:
                self.npoke1 += 1
            if self.water_available1 == 1 and "drink" in events1:
                r1 = 2.0
                self.gotwater1 = True
                # self.drink1_list.append(self.timesteps)
                self.freeze1 = np.random.randint(4)
                self.water_available1 = 0
                if self.randomize:
                    self.water_coords1 = [
                        random.randint(int(self.height / 2), self.height - 1),
                        random.randint(0, int(self.width / 2) - 1),
                    ]  # upper left corner
                    self.poke_coords1 = [
                        random.randint(0, int(self.height / 2) - 2),
                        random.randint(0, int(self.width / 2) - 1),
                    ]  # upper left corner
            else:
                r1 = self.movement_reward
        # if "poke" in events1:
        #     self.poke1_list.append(self.timesteps)

        if self.freeze2 > 0:
            self.freeze2 = self.freeze2 - 1.0  # no action
            r2 = 0
            events2 = []
        else:
            events2 = self._move(self.agent2_pos, action["agent2"], is_agent1=0)

            if self.timeout:
                events2 = []
            if "drink" in events2:
                self.ndrink2 += 1
            elif "poke" in events2:
                self.npoke2 += 1
            if self.water_available2 == 1.0 and "drink" in events2:
                r2 = 2.0
                self.gotwater2 = True
                # self.drink2_list.append(self.timesteps)
                self.freeze2 = np.random.randint(4)
                self.water_available2 = 0
                if self.randomize:
                    self.water_coords2 = [
                        random.randint(int(self.height / 2), self.height - 1),
                        random.randint(int(self.width / 2), self.width - 1),
                    ]
                    self.poke_coords2 = [
                        random.randint(0, int(self.height / 2) - 2),
                        random.randint(int(self.width / 2), self.width - 1),
                    ]
            else:
                r2 = self.movement_reward

        # if "poke" in events2:
        #     self.poke2_list.append(self.timesteps)

        self.timeout = False
        poke_mat = np.array(
            [
                np.append(self.poke_history1[-self.sync_limit :], "poke" in events1),
                np.append(self.poke_history2[-self.sync_limit :], "poke" in events2),
            ]
        )
        # print(poke_mat)
        if np.all(np.any(poke_mat, axis=1)):  # sync poke
            self.sync_poke = 1

            # self.correct_list.append(self.timesteps)
            # reset poking history
            self.poke_history1 = np.repeat(False, 5)
            self.poke_history2 = np.repeat(False, 5)
        # if not in sync, give pushnishment to both
        elif np.any(poke_mat[:, 0]):
            r1 = -0.5
            r2 = -0.5
            self.poke_history1 = np.repeat(False, 5)
            self.poke_history2 = np.repeat(False, 5)
            # self.timeout = True
            self.miss = 1
            if poke_mat[0, 0]:
                self.nmiss1 += 1
                # self.miss1_list.append(self.timesteps)
            elif poke_mat[1, 0]:
                self.nmiss2 += 1
                # self.miss2_list.append(self.timesteps)
            if self.randomize_miss:
                self.water_coords1 = [
                    random.randint(int(self.height / 2), self.height - 1),
                    random.randint(0, int(self.width / 2) - 1),
                ]  # upper left corner
                self.poke_coords1 = [
                    random.randint(0, int(self.height / 2) - 2),
                    random.randint(0, int(self.width / 2) - 1),
                ]  # upper left corner
                self.water_coords2 = [
                    random.randint(int(self.height / 2), self.height - 1),
                    random.randint(int(self.width / 2), self.width - 1),
                ]
                self.poke_coords2 = [
                    random.randint(0, int(self.height / 2) - 2),
                    random.randint(int(self.width / 2), self.width - 1),
                ]
        else:
            self.poke_history1 = np.append(self.poke_history1[1:], "poke" in events1)
            self.poke_history2 = np.append(self.poke_history2[1:], "poke" in events2)

        if (
            self.sync_poke == 1
            and self.water_available1 == 0
            and self.water_available2 == 0
        ):  # cannot get double reward for sync poke
            r1 = 2.0
            r2 = 2.0
            self.ncorrect += 1
        if self.sync_poke == 1:
            self.water_available1 = 1
            self.water_available2 = 1
            self.nsync += 1

        # Get observations (based on new agent positions).
        obs = self._get_obs()

        self.agent1_R += r1
        self.agent2_R += r2

        rewards = {
            "agent1": r1,
            "agent2": r2,
        }

        # Generate a `done` dict (per-agent and total).
        dones = {
            "agent1": is_done,
            "agent2": is_done,
            # special `__all__` key indicates that the episode is done for all agents.
            "__all__": is_done,
        }
        self.events = {
            "agent1": events1,
            "agent2": events2,
        }
        info = {
            "agent1": {
                "ncorrect": self.ncorrect,
                "ncorrect1": self.ncorrect1,
                "nmiss": self.nmiss1,
                "npoke1": self.npoke1,
                "ndrink1": self.ndrink1,
            },
            "agent2": {
                "ncorrect": self.ncorrect,
                "ncorrect2": self.ncorrect2,
                "nmiss": self.nmiss2,
                "npoke2": self.npoke2,
                "ndrink2": self.ndrink2,
            },
        }

        return obs, rewards, dones, info  # <- info dict (not needed here).

    def _get_obs(self):
        """
        Returns obs space for one agent using each
        agent's current x/y-positions.
        """

        return {
            "agent1": {
                "nosepoke0": self.poke_coords1[0],
                "water0": self.water_coords1[0],
                "self0": self.agent1_pos[0],
                "otheragent0": self.agent2_pos[0],
                "otherpoke0": self.poke_coords2[0],
                "nosepoke1": self.poke_coords1[1],
                "water1": self.water_coords1[1],
                "self1": self.agent1_pos[1],
                "otheragent1": self.agent2_pos[1] - 4,
                "otherpoke1": self.poke_coords2[1] - 4,
            },
            "agent2": {
                "nosepoke0": self.poke_coords2[0],
                "water0": self.water_coords2[0],
                "self0": self.agent2_pos[0],
                "otheragent0": self.agent1_pos[0],
                "otherpoke0": self.poke_coords1[0],
                "nosepoke1": self.poke_coords2[1] - 4,
                "water1": self.water_coords2[1] - 4,
                "self1": self.agent2_pos[1] - 4,
                "otheragent1": self.agent1_pos[1],
                "otherpoke1": self.poke_coords1[1],
            },
        }

    def _move(self, coords, action, is_agent1):
        """
        Moves an agent (agent1 iff is_agent1=True, else agent2) from `coords` (x/y) using the
        given action (0=up, 1=right, etc..) and returns a resulting events dict:
        Agent1: "new" when entering a new field. "bumped" when having been bumped into by agent2.
        Agent2: "bumped" when bumping into agent1 (agent1 then gets -1.0).
        """
        orig_coords = coords[:]
        # Change the row: 0=up (-1), 2=down (+1)
        coords[0] += -1 if action == 0 else 1 if action == 2 else 0
        # Change the column: 1=right (+1), 3=left (-1)
        coords[1] += 1 if action == 1 else -1 if action == 3 else 0

        # check walls.
        # if is_agent1:
        #     bound = self.water_coords1
        # else:
        #     bound = self.water_coords2

        if coords[0] < 0:
            coords[0] = 0
        elif coords[0] >= self.height:
            coords[0] = self.height - 1
        # elif coords[0] >= bound[0]:
        #     coords[0] = bound[0]
        if is_agent1:
            if coords[1] < 0:
                coords[1] = 0
            elif coords[1] >= int(self.width / 2):  # midline
                coords[1] = int(self.width / 2) - 1
        else:
            if coords[1] < self.width / 2:
                coords[1] = int(self.width / 2)
            elif coords[1] >= self.width:
                coords[1] = self.width - 1

        # nose poke
        if is_agent1:
            if coords == self.poke_coords1:
                if not self.poke1_recorded:
                    self.poke1_recorded = True
                    return {"poke"}
            else:
                self.poke1_recorded = False

            if coords == self.water_coords1:
                return {"drink"}
        else:
            if coords == self.poke_coords2:
                if not self.poke2_recorded:
                    self.poke2_recorded = True
                    return {"poke"}
            else:
                self.poke2_recorded = False

            if coords == self.water_coords2:
                return {"drink"}

        # no action
        if action == 4:
            return {"no_action"}

        # No new tile for agent1.
        return set()

    def render(self, mode=None):
        print("_" * (self.width + 2))
        for r in range(self.height):
            print("|", end="")
            for c in range(self.width):
                field = r * self.width + c % self.width
                if self.agent1_pos == [r, c]:
                    print("1", end="")
                elif self.agent2_pos == [r, c]:
                    print("2", end="")
                elif self.poke_coords1 == [r, c]:
                    print("*", end="")
                elif self.poke_coords2 == [r, c]:
                    print("*", end="")
                elif self.water_coords1 == [r, c]:
                    print(".", end="")
                elif self.water_coords2 == [r, c]:
                    print(".", end="")
                else:
                    print(" ", end="")
            print("|")
        print("‾" * (self.width + 2))
        print(
            f"{'!SyncPoke!' if self.sync_poke == 1 else '!Miss!' if self.miss == 1 else ''}"
        )
        print(
            f"{'!Agent1Poke!' if ('poke' in self.events['agent1']) else '!Agent1Drink!' if 'drink' in self.events['agent1'] else ''}"
        )
        print(
            f"{'!Agent2Poke!' if 'poke' in self.events['agent2'] else '!Agent2Drink!' if 'drink' in self.events['agent2'] else ''}"
        )

        print("R1={: .1f}".format(self.agent1_R))
        print("R2={: .1f}".format(self.agent2_R))
        print()

    def render_image(self):
        # Set up the image size and grid parameters
        image_size = (414, 414)
        increment = 25
        grid_size = (8, 8)
        agent1_area_width = 4

        # Create a blank white image
        image = Image.new("RGB", (image_size[0] + 50, image_size[1] + 50), "white")
        draw = ImageDraw.Draw(image)

        # Calculate cell size
        cell_size = (image_size[0] // grid_size[0], image_size[1] // grid_size[1])

        # Draw grid
        for i in range(grid_size[0] + 1):
            draw.line(
                [
                    (i * cell_size[0] + increment, 0),
                    (i * cell_size[0] + increment, image_size[1]),
                ],
                fill="black",
            )

        for j in range(grid_size[1] + 1):
            draw.line(
                [
                    (0 + increment, j * cell_size[1]),
                    (image_size[0] + increment, j * cell_size[1]),
                ],
                fill="black",
            )

        # Highlight agent areas
        agent1_area = (
            0 + increment,
            0,
            agent1_area_width * cell_size[0] + increment,
            image_size[1],
        )
        agent2_area = (
            agent1_area_width * cell_size[0] + increment,
            0,
            image_size[0] + increment,
            image_size[1],
        )

        draw.rectangle(agent1_area, outline="black", width=2)
        draw.rectangle(agent2_area, outline="black", width=2)

        # Add text information
        new_font_size = 20  # Adjust the size as needed
        font = load_font(new_font_size)

        text_y_position = image_size[1] + 25

        text = (
            f"!Correct Trial!"
            if self.sync_poke == 1 or self.sync_poke_last_step == 1
            else "!Miss!" if self.miss == 1 or self.miss_last_step == 1 else ""
        )
        draw.text((170, text_y_position - 10), text, font=font, fill="black")
        # Move text information to the bottom
        self.draw_event_text(
            draw, self.events["agent1"], (30, text_y_position), font, "red"
        )
        self.draw_event_text(
            draw, self.events["agent2"], (290, text_y_position), font, "blue"
        )

        # Draw water and nose poke coordinates
        self.draw_symbol(image, self.water_icon, self.water_coords1, cell_size, increment)
        self.draw_symbol(image, self.water_icon, self.water_coords2, cell_size, increment)
        self.draw_symbol(image, self.np_icon, self.poke_coords1, cell_size, increment)
        self.draw_symbol(image, self.np_icon, self.poke_coords2, cell_size, increment)
        # Draw agent positions
        self.draw_symbol(image, self.agent1_icon, self.agent1_pos, cell_size, increment)
        self.draw_symbol(image, self.agent2_icon, self.agent2_pos, cell_size, increment)
        # Display the updated image
        self.image_list.append(image)

    def draw_symbol(self, image, symbol, position, cell_size, increment):
        # Calculate the center of the cell
        center_x = (position[1] + 0.5) * cell_size[0] + increment
        center_y = (position[0] + 0.5) * cell_size[1]

        icon = Image.open(symbol).convert("RGBA")
        icon_size = (
            int(cell_size[0] * 0.8),
            int(cell_size[1] * 0.8),
        )
        icon.thumbnail(icon_size, Image.LANCZOS)
        top_left_x = int(center_x - icon.width / 2)
        top_left_y = int(center_y - icon.height / 2)
        image.paste(icon, (top_left_x, top_left_y), icon)


    def draw_event_text(self, draw, events, position, font, color):
        text = (
            "!Agent Poke!"
            if "poke" in events
            else "!Agent Drink!" if "drink" in events else ""
        )
        draw.text(position, text, font=font, fill=color)

        ##############################################


### single task ###
class MultiAgentSing_fullobs(MultiAgentEnv):
    def __init__(self, config=None):
        """Config takes in width, height, and ts"""
        config = config or {}
        # Dimensions of the grid.
        self.randomize = config.get("randomize", True)
        self.width = config.get("width", 8)
        self.height = config.get("height", 6)
        self.vision = config.get("Vision", [1, 2])
        self.poke_coords1 = config.get("Poke1", [0, 2])
        self.poke_coords2 = config.get("Poke2", [0, 6])
        self.water_coords1 = config.get("Water1", [5, 2])
        self.water_coords2 = config.get("Water2", [5, 6])
        self.agent1_pos = config.get("Agent1", [0, 0])
        self.agent2_pos = config.get("Agent2", [0, 6])
        # End an episode after this many timesteps.
        self.timestep_limit = config.get("ts", 200)
        self.sync_limit = config.get(
            "sync_limit", 2
        )  # default 2 steps but record up to 5
        self.movement_reward = config.get("movement_reward", -0.1)
        self.observation_space = Dict(
            {
                "nosepoke1": Discrete(self.width / 2),
                "water1": Discrete(self.width / 2),
                "otheragent1": Discrete(self.width / 2),
                "self1": Discrete(self.width / 2),
                "otherpoke1": Discrete(self.width / 2),
                "nosepoke0": Discrete(self.width / 2),
                "water0": Discrete(self.height),
                "otheragent0": Discrete(self.height),
                "self0": Discrete(self.height),
                "otherpoke0": Discrete(self.height),
            }
        )
        # 0=up, 1=right, 2=down, 3=left, 4 = nothing
        self.action_space = Discrete(5)

        # Reset env.
        self.reset()

    def reset(self):
        """Returns initial observation of next(!) episode."""
        # Row-major coords.
        if self.randomize:
            self.agent1_pos = [
                random.randint(0, self.height - 1),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.agent2_pos = [
                random.randint(0, self.height - 1),
                random.randint(int(self.width / 2), self.width - 1),
            ]
            self.water_coords1 = [
                random.randint(int(self.height / 2), self.height - 1),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.poke_coords1 = [
                random.randint(0, int(self.height / 2) - 2),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.water_coords2 = [
                random.randint(int(self.height / 2), self.height - 1),
                random.randint(int(self.width / 2), self.width - 1),
            ]
            self.poke_coords2 = [
                random.randint(0, int(self.height / 2) - 2),
                random.randint(int(self.width / 2), self.width - 1),
            ]
        # reward availability now
        self.agent1_R = 0.0
        self.agent2_R = 0.0
        self.water_available1 = False
        self.water_available2 = False
        self.gotwater1 = False
        self.gotwater2 = False

        self.ncorrect = 0
        self.ncorrect1 = 0
        self.ncorrect2 = 0
        self.nmiss1 = 0
        self.nmiss2 = 0
        self.npoke1 = 0
        self.npoke2 = 0
        self.ndrink1 = 0
        self.ndrink2 = 0

        self.sync_poke = 0
        self.miss = 0
        self.poke_history1 = np.array([False, False])  # poke in the last time point
        self.poke_history2 = np.array([False, False])
        self.freeze1 = 0
        self.freeze2 = 0
        self.timeout = False

        self.poke1_recorded = False  # only record the first time agent pokes if the agent stays at the nose poke
        self.poke2_recorded = False

        self.agent1_icon = "assets/agent1.png"
        self.agent2_icon = "assets/agent2.png"
        self.np_icon = "assets/nosepoke.png"
        self.water_icon = "assets/water.png"
        self.timesteps = 0
        self.image_list = []
        self.grid_size = (self.width, self.height)
        # Return the initial observation in the new episode.
        return self._get_obs()

    def step(self, action: dict):
        """
        Returns (next observation, rewards, dones, infos) after having taken the given actions.

        e.g.
        `action={"agent1": action_for_agent1, "agent2": action_for_agent2}`
        """
        self.sync_poke = 0
        self.miss = 0
        self.gotwater1 = False
        self.gotwater2 = False
        # print(self.water_available1)
        # increase our time steps counter by 1.
        self.timesteps += 1
        # An episode is "done" when we reach the time step limit.
        is_done = self.timesteps >= self.timestep_limit
        # print(self.poke2_recorded)
        # time of drinking is random
        if self.freeze1 > 0:
            self.freeze1 = self.freeze1 - 1.0  # no action
            r1 = 0
            events1 = []

        else:
            events1 = self._move(self.agent1_pos, action["agent1"], is_agent1=1)

            if self.timeout:
                events1 = []
            if "drink" in events1:
                self.ndrink1 += 1
            elif "poke" in events1:
                self.npoke1 += 1
            if self.water_available1 and "drink" in events1:
                r1 = 2.0
                self.ncorrect1 += 1
                self.gotwater1 = True
                # self.drink1_list.append(self.timesteps)
                self.freeze1 = np.random.randint(4)
                self.water_available1 = False
                if self.randomize:
                    self.water_coords1 = [
                        random.randint(int(self.height / 2), self.height - 1),
                        random.randint(0, int(self.width / 2) - 1),
                    ]  # upper left corner
                    self.poke_coords1 = [
                        random.randint(0, int(self.height / 2) - 2),
                        random.randint(0, int(self.width / 2) - 1),
                    ]  # upper left corner
            elif (not self.water_available1) and "poke" in events1:
                r1 = 2.0
                self.water_available1 = True
                # self.poke1_list.append(self.timesteps)

            # elif "no_action" in events1:
            #     r1 = -0.1
            else:
                r1 = self.movement_reward

        if self.freeze2 > 0:
            self.freeze2 = self.freeze2 - 1.0  # no action
            r2 = 0
            events2 = []
        else:
            events2 = self._move(self.agent2_pos, action["agent2"], is_agent1=0)

            if self.timeout:
                events2 = []
            if "drink" in events2:
                self.ndrink2 += 1
            elif "poke" in events2:
                self.npoke2 += 1
            if self.water_available2 and "drink" in events2:
                r2 = 2.0
                self.ncorrect2 += 1
                self.gotwater2 = True
                # self.drink2_list.append(self.timesteps)
                self.freeze2 = np.random.randint(4)
                self.water_available2 = False
                if self.randomize:
                    self.water_coords2 = [
                        random.randint(int(self.height / 2), self.height - 1),
                        random.randint(int(self.width / 2), self.width - 1),
                    ]  # upper left corner
                    self.poke_coords2 = [
                        random.randint(0, int(self.height / 2) - 2),
                        random.randint(int(self.width / 2), self.width - 1),
                    ]  # upper left corner
            elif (not self.water_available2) and "poke" in events2:
                r2 = 2.0
                self.water_available2 = True
                # self.poke2_list.append(self.timesteps)
            # elif "no_action" in events2:
            #     r2 = -0.1
            else:
                r2 = self.movement_reward

        poke_mat = np.array(
            [
                np.append(self.poke_history1[-self.sync_limit :], "poke" in events1),
                np.append(self.poke_history2[-self.sync_limit :], "poke" in events2),
            ]
        )
        # print(poke_mat)
        if np.all(np.any(poke_mat, axis=1)):  # sync poke
            self.sync_poke = 1
            self.ncorrect += 1
            # reset poking history
            self.poke_history1 = np.repeat(False, 5)
            self.poke_history2 = np.repeat(False, 5)
        # if not in sync, give pushnishment to both and create time out - any poking in the next time step does not count
        elif np.any(poke_mat[:, 0]):
            self.poke_history1 = np.repeat(False, 5)
            self.poke_history2 = np.repeat(False, 5)
            self.miss = 1
            if poke_mat[0, 0]:
                self.nmiss1 += 1
            elif poke_mat[1, 0]:
                self.nmiss2 += 1
        else:
            self.poke_history1 = np.append(self.poke_history1[1:], "poke" in events1)
            self.poke_history2 = np.append(self.poke_history2[1:], "poke" in events2)

        # Get observations (based on new agent positions).
        obs = self._get_obs()

        self.agent1_R += r1
        self.agent2_R += r2

        rewards = {
            "agent1": r1,
            "agent2": r2,
        }

        # Generate a `done` dict (per-agent and total).
        dones = {
            "agent1": is_done,
            "agent2": is_done,
            # special `__all__` key indicates that the episode is done for all agents.
            "__all__": is_done,
        }
        self.events = {
            "agent1": events1,
            "agent2": events2,
        }

        info = {
            "agent1": {
                "ncorrect": self.ncorrect,
                "ncorrect1": self.ncorrect1,
                "nmiss": self.nmiss1,
                "npoke1": self.npoke1,
                "ndrink1": self.ndrink1,
            },
            "agent2": {
                "ncorrect": self.ncorrect,
                "ncorrect2": self.ncorrect2,
                "nmiss": self.nmiss2,
                "npoke2": self.npoke2,
                "ndrink2": self.ndrink2,
            },
        }
        return obs, rewards, dones, info  # <- info dict (not needed here).

    def _get_obs(self):
        """
        Returns obs space for one agent using each
        agent's current x/y-positions.
        """

        # discrete coordinate of the locations of nose poke water port and
        return {
            "agent1": {
                "nosepoke0": self.poke_coords1[0],
                "water0": self.water_coords1[0],
                "self0": self.agent1_pos[0],
                "otheragent0": self.agent2_pos[0],
                "otherpoke0": self.poke_coords2[0],
                "nosepoke1": self.poke_coords1[1],
                "water1": self.water_coords1[1],
                "self1": self.agent1_pos[1],
                "otheragent1": self.agent2_pos[1] - 4,
                "otherpoke1": self.poke_coords2[1] - 4,
            },
            "agent2": {
                "nosepoke0": self.poke_coords2[0],
                "water0": self.water_coords2[0],
                "self0": self.agent2_pos[0],
                "otheragent0": self.agent1_pos[0],
                "otherpoke0": self.poke_coords1[0],
                "nosepoke1": self.poke_coords2[1] - 4,
                "water1": self.water_coords2[1] - 4,
                "self1": self.agent2_pos[1] - 4,
                "otheragent1": self.agent1_pos[1],
                "otherpoke1": self.poke_coords1[1],
            },
        }

    def _move(self, coords, action, is_agent1):
        """
        Moves an agent (agent1 iff is_agent1=True, else agent2) from `coords` (x/y) using the
        given action (0=up, 1=right, etc..) and returns a resulting events dict:
        Agent1: "new" when entering a new field. "bumped" when having been bumped into by agent2.
        Agent2: "bumped" when bumping into agent1 (agent1 then gets -1.0).
        """
        orig_coords = coords[:]
        # Change the row: 0=up (-1), 2=down (+1)
        coords[0] += -1 if action == 0 else 1 if action == 2 else 0
        # Change the column: 1=right (+1), 3=left (-1)
        coords[1] += 1 if action == 1 else -1 if action == 3 else 0

        # check walls.

        if coords[0] < 0:
            coords[0] = 0
        elif coords[0] >= self.height:
            coords[0] = self.height - 1

        if is_agent1:
            if coords[1] < 0:
                coords[1] = 0
            elif coords[1] >= int(self.width / 2):  # midline
                coords[1] = int(self.width / 2) - 1

        else:
            if coords[1] < self.width / 2:
                coords[1] = int(self.width / 2)
            elif coords[1] >= self.width:
                coords[1] = self.width - 1

        # update agent location
        # nose poke
        if is_agent1:
            if coords == self.poke_coords1:
                if not self.poke1_recorded:
                    self.poke1_recorded = True
                    return {"poke"}
            else:
                self.poke1_recorded = False

            if coords == self.water_coords1:
                return {"drink"}
        else:
            if coords == self.poke_coords2:
                if not self.poke2_recorded:
                    self.poke2_recorded = True
                    return {"poke"}
            else:
                self.poke2_recorded = False

            if coords == self.water_coords2:
                return {"drink"}

        # no action
        if action == 4:
            return {"no_action"}
        # No new tile for agent1.
        return set()

    def render(self, mode=None):
        print("_" * (self.width + 2))
        for r in range(self.height):
            print("|", end="")
            for c in range(self.width):
                field = r * self.width + c % self.width
                if self.agent1_pos == [r, c]:
                    print("1", end="")
                elif self.agent2_pos == [r, c]:
                    print("2", end="")
                elif self.poke_coords1 == [r, c]:
                    print("*", end="")
                elif self.poke_coords2 == [r, c]:
                    print("*", end="")
                elif self.water_coords1 == [r, c]:
                    print(".", end="")
                elif self.water_coords2 == [r, c]:
                    print(".", end="")
                else:
                    print(" ", end="")
            print("|")
        print("‾" * (self.width + 2))
        print(
            f"{'!SyncPoke!' if self.sync_poke == 1 else '!Miss!' if self.miss == 1 else ''}"
        )
        print(
            f"{'!Agent1Poke!' if ('poke' in self.events['agent1']) else '!Agent1Drink!' if 'drink' in self.events['agent1'] else ''}"
        )
        print(
            f"{'!Agent2Poke!' if 'poke' in self.events['agent2'] else '!Agent2Drink!' if 'drink' in self.events['agent2'] else ''}"
        )

        print("R1={: .1f}".format(self.agent1_R))
        print("R2={: .1f}".format(self.agent2_R))
        print()

    def render_image(self):
        # Set up the image size and grid parameters
        image_size = (414, 414)
        increment = 25
        grid_size = (8, 8)
        agent1_area_width = 4

        # Create a blank white image
        image = Image.new("RGB", (image_size[0] + 50, image_size[1] + 50), "white")
        draw = ImageDraw.Draw(image)

        # Calculate cell size
        cell_size = (image_size[0] // grid_size[0], image_size[1] // grid_size[1])

        # Draw grid
        for i in range(grid_size[0] + 1):
            draw.line(
                [
                    (i * cell_size[0] + increment, 0),
                    (i * cell_size[0] + increment, image_size[1]),
                ],
                fill="black",
            )

        for j in range(grid_size[1] + 1):
            draw.line(
                [
                    (0 + increment, j * cell_size[1]),
                    (image_size[0] + increment, j * cell_size[1]),
                ],
                fill="black",
            )

        # Highlight agent areas
        agent1_area = (
            0 + increment,
            0,
            agent1_area_width * cell_size[0] + increment,
            image_size[1],
        )
        agent2_area = (
            agent1_area_width * cell_size[0] + increment,
            0,
            image_size[0] + increment,
            image_size[1],
        )

        draw.rectangle(agent1_area, outline="black", width=2)
        draw.rectangle(agent2_area, outline="black", width=2)

        # Add text information
        new_font_size = 20  # Adjust the size as needed
        font = load_font(new_font_size)

        text_y_position = image_size[1] + 25

        text = (
            f"!SyncPoke!" if self.sync_poke == 1 else "!UnsyncPoke!" if self.miss == 1 else ""
        )
        draw.text((170, text_y_position - 10), text, font=font, fill="black")
        # Move text information to the bottom
        self.draw_event_text(
            draw, self.events["agent1"], (30, text_y_position), font, "red"
        )
        self.draw_event_text(
            draw, self.events["agent2"], (290, text_y_position), font, "blue"
        )

         # Draw water and nose poke coordinates
        self.draw_symbol(image, self.water_icon, self.water_coords1, cell_size, increment)
        self.draw_symbol(image, self.water_icon, self.water_coords2, cell_size, increment)
        self.draw_symbol(image, self.np_icon, self.poke_coords1, cell_size, increment)
        self.draw_symbol(image, self.np_icon, self.poke_coords2, cell_size, increment)
        # Draw agent positions
        self.draw_symbol(image, self.agent1_icon, self.agent1_pos, cell_size, increment)
        self.draw_symbol(image, self.agent2_icon, self.agent2_pos, cell_size, increment)
        # Display the updated image
        self.image_list.append(image)

    def draw_symbol(self, image, symbol, position, cell_size, increment):
        # Calculate the center of the cell
        center_x = (position[1] + 0.5) * cell_size[0] + increment
        center_y = (position[0] + 0.5) * cell_size[1]

        icon = Image.open(symbol).convert("RGBA")
        icon_size = (
            int(cell_size[0] * 0.8),
            int(cell_size[1] * 0.8),
        )
        icon.thumbnail(icon_size, Image.LANCZOS)
        top_left_x = int(center_x - icon.width / 2)
        top_left_y = int(center_y - icon.height / 2)
        image.paste(icon, (top_left_x, top_left_y), icon)

    def draw_event_text(self, draw, events, position, font, color):
        text = (
            "!Agent Poke!"
            if "poke" in events
            else "!Agent Drink!" if "drink" in events else ""
        )
        draw.text(position, text, font=font, fill=color)

        ######################################


### only one side is learning, the other side is trained for single ###
class MultiAgentSync_oneside(MultiAgentEnv):
    def __init__(self, config=None):
        """Config takes in width, height, and ts"""
        config = config or {}
        # Dimensions of the grid.
        self.randomize = config.get("randomize", True)
        self.width = config.get("width", 8)
        self.height = config.get("height", 6)
        self.vision = config.get("Vision", [1, 2])
        self.poke_coords1 = config.get("Poke1", [0, 2])
        self.poke_coords2 = config.get("Poke2", [0, 6])
        self.water_coords1 = config.get("Water1", [5, 2])
        self.water_coords2 = config.get("Water2", [5, 6])
        self.agent1_pos = config.get("Agent1", [0, 0])
        self.agent2_pos = config.get("Agent2", [0, 6])
        # End an episode after this many timesteps.
        self.timestep_limit = config.get("ts", 200)
        self.movement_reward = config.get("movement_reward", -0.1)
        self.sync_limit = config.get(
            "sync_limit", 2
        )  # default 2 steps but record up to 5
        self.observation_space = Dict(
            {
                "nosepoke": Discrete(self.width * self.height / 2),
                "water": Discrete(self.width * self.height / 2),
                "otheragent": Discrete(self.width * self.height / 2),
                # 0 is unknown location, if known, block 1 to the last
                "self": Discrete(self.width * self.height / 2),
                "otherpoke": Discrete(self.width * self.height / 2),
                # "noise" : Discrete(self.width*self.height),
            }
        )
        # 0=up, 1=right, 2=down, 3=left, 4 = nothing
        self.action_space = Discrete(5)

        # Reset env.
        self.reset()

    def reset(self):
        """Returns initial observation of next(!) episode."""
        # Row-major coords.

        if self.randomize:
            self.agent1_pos = [
                random.randint(0, self.height - 1),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.agent2_pos = [
                random.randint(0, self.height - 1),
                random.randint(int(self.width / 2), self.width - 1),
            ]
            self.water_coords1 = [
                random.randint(int(self.height / 2), self.height - 1),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.poke_coords1 = [
                random.randint(0, int(self.height / 2) - 2),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.water_coords2 = [
                random.randint(int(self.height / 2), self.height - 1),
                random.randint(int(self.width / 2), self.width - 1),
            ]
            self.poke_coords2 = [
                random.randint(0, int(self.height / 2) - 2),
                random.randint(int(self.width / 2), self.width - 1),
            ]
        # punishment for movements

        # Accumulated rewards in this episode.
        self.agent1_R = 0.0
        self.agent2_R = 0.0

        # reward availability now
        self.water_available1 = 0
        self.water_available2 = 0
        self.gotwater1 = False
        self.gotwater2 = False
        self.poke1_recorded = False  # only record the first time agent pokes if the agent stays at the nose poke
        self.poke2_recorded = False
        self.sync_poke = 0
        self.miss = 0
        self.poke_history1 = np.repeat(False, 5)  # poke in the last time point
        self.poke_history2 = np.repeat(False, 5)

        self.freeze1 = 0
        self.freeze2 = 0
        self.timeout = False

        # info dict
        self.ncorrect = 0
        self.ncorrect1 = 0
        self.ncorrect2 = 0
        self.nmiss1 = 0
        self.nmiss2 = 0
        self.npoke1 = 0
        self.npoke2 = 0
        self.ndrink1 = 0
        self.ndrink2 = 0
        # How many timesteps have we done in this episode.
        self.timesteps = 0
        self.image_list = []
        self.grid_size = (self.width, self.height)
        # Return the initial observation in the new episode.
        return self._get_obs()

    def step(self, action: dict):
        """
        Returns (next observation, rewards, dones, infos) after having taken the given actions.

        e.g.
        `action={"agent1": action_for_agent1, "agent2": action_for_agent2}`
        """
        self.sync_poke = 0
        self.miss = 0
        self.gotwater1 = False
        self.gotwater2 = False
        # increase our time steps counter by 1.
        self.timesteps += 1
        # An episode is "done" when we reach the time step limit.
        is_done = self.timesteps >= self.timestep_limit

        # time of drinking is random
        if self.freeze1 > 0:
            self.freeze1 = self.freeze1 - 1.0  # no action
            r1 = 0
            events1 = []
        else:
            events1 = self._move(self.agent1_pos, action["agent1"], is_agent1=1)

            if self.timeout:
                events1 = []
            if "drink" in events1:
                self.ndrink1 += 1
            elif "poke" in events1:
                self.npoke1 += 1
            if self.water_available1 == 1.0 and "drink" in events1:
                r1 = 2.0
                self.gotwater1 = True
                # self.drink1_list.append(self.timesteps)
                self.freeze1 = np.random.randint(4)
                self.water_available1 = 0
                if self.randomize:
                    self.water_coords1 = [
                        random.randint(int(self.height / 2), self.height - 1),
                        random.randint(0, int(self.width / 2) - 1),
                    ]  # upper left corner
                    self.poke_coords1 = [
                        random.randint(0, int(self.height / 2) - 2),
                        random.randint(0, int(self.width / 2) - 1),
                    ]  # upper left corner
            elif (not self.water_available1) and "poke" in events1:
                r1 = 2.0
                self.water_available1 = True
            else:
                r1 = self.movement_reward
        # if "poke" in events1:
        #     self.poke1_list.append(self.timesteps)

        if self.freeze2 > 0:
            self.freeze2 = self.freeze2 - 1.0  # no action
            r2 = 0
            events2 = []
        else:
            events2 = self._move(self.agent2_pos, action["agent2"], is_agent1=0)

            if self.timeout:
                events2 = []
            if "drink" in events2:
                self.ndrink2 += 1
            elif "poke" in events2:
                self.npoke2 += 1
            if self.water_available2 == 1.0 and "drink" in events2:
                r2 = 2.0
                self.gotwater2 = True
                # self.drink2_list.append(self.timesteps)
                self.freeze2 = np.random.randint(4)
                self.water_available2 = 0
                if self.randomize:
                    self.water_coords2 = [
                        random.randint(int(self.height / 2), self.height - 1),
                        random.randint(int(self.width / 2), self.width - 1),
                    ]
                    self.poke_coords2 = [
                        random.randint(0, int(self.height / 2) - 2),
                        random.randint(int(self.width / 2), self.width - 1),
                    ]
            else:
                r2 = self.movement_reward

        # if "poke" in events2:
        #     self.poke2_list.append(self.timesteps)

        self.timeout = False
        poke_mat = np.array(
            [
                np.append(self.poke_history1[-self.sync_limit :], "poke" in events1),
                np.append(self.poke_history2[-self.sync_limit :], "poke" in events2),
            ]
        )
        # print(poke_mat)
        if np.all(np.any(poke_mat, axis=1)):  # sync poke
            self.sync_poke = 1
            self.ncorrect += 1
            # self.correct_list.append(self.timesteps)
            # reset poking history
            self.poke_history1 = np.repeat(False, 5)
            self.poke_history2 = np.repeat(False, 5)
        # if not in sync, give pushnishment to both and create time out - any poking in the next time step does not count
        elif np.any(poke_mat[:, 0]):
            r1 = -0.5
            r2 = -0.5
            self.poke_history1 = np.repeat(False, 5)
            self.poke_history2 = np.repeat(False, 5)
            # self.timeout = True
            self.miss = 1
            if poke_mat[0, 0]:
                self.nmiss1 += 1
                # self.miss1_list.append(self.timesteps)
            elif poke_mat[1, 0]:
                self.nmiss2 += 1
                # self.miss2_list.append(self.timesteps)
        else:
            self.poke_history1 = np.append(self.poke_history1[1:], "poke" in events1)
            self.poke_history2 = np.append(self.poke_history2[1:], "poke" in events2)

        if (
            self.sync_poke == 1 and self.water_available2 == 0
        ):  # cannot get double reward for sync poke
            r2 = 2.0
        if self.sync_poke == 1:
            self.water_available2 = 1.0

        # Get observations (based on new agent positions).
        obs = self._get_obs()

        self.agent1_R += r1
        self.agent2_R += r2

        rewards = {
            "agent1": r1,
            "agent2": r2,
        }

        # Generate a `done` dict (per-agent and total).
        dones = {
            "agent1": is_done,
            "agent2": is_done,
            # special `__all__` key indicates that the episode is done for all agents.
            "__all__": is_done,
        }
        self.events = {
            "agent1": events1,
            "agent2": events2,
        }
        info = {
            "agent1": {
                "ncorrect": self.ncorrect,
                "ncorrect1": self.ncorrect1,
                "nmiss": self.nmiss1,
                "npoke1": self.npoke1,
                "ndrink1": self.ndrink1,
            },
            "agent2": {
                "ncorrect": self.ncorrect,
                "ncorrect2": self.ncorrect2,
                "nmiss": self.nmiss2,
                "npoke2": self.npoke2,
                "ndrink2": self.ndrink2,
            },
        }

        return obs, rewards, dones, info  # <- info dict (not needed here).

    def _get_obs(self):
        """
        Returns obs space for one agent using each
        agent's current x/y-positions.
        """

        # discrete coordinate of the locations of nose poke water port and
        nosepoke_pos1 = (
            int(
                self.poke_coords1[0] * self.width / 2
                + (self.poke_coords1[1] % (self.width / 2) + 1)
            )
            - 1
        )
        nosepoke_pos2 = (
            int(
                self.poke_coords2[0] * self.width / 2
                + (self.poke_coords2[1] % (self.width / 2) + 1)
            )
            - 1
        )
        water_pos1 = (
            int(
                self.water_coords1[0] * self.width / 2
                + (self.water_coords1[1] % (self.width / 2) + 1)
            )
            - 1
        )
        water_pos2 = (
            int(
                self.water_coords2[0] * self.width / 2
                + (self.water_coords2[1] % (self.width / 2) + 1)
            )
            - 1
        )
        ag1_discrete_pos = (
            int(
                self.agent1_pos[0] * self.width / 2
                + (self.agent1_pos[1] % (self.width / 2) + 1)
            )
            - 1
        )
        ag2_discrete_pos = (
            int(
                self.agent2_pos[0] * self.width / 2
                + (self.agent2_pos[1] % (self.width / 2) + 1)
            )
            - 1
        )

        ag2other = ag1_discrete_pos
        ag1other = ag2_discrete_pos

        # noise1 = random.randint(1, self.width*self.height)
        # noise2 = random.randint(1, self.width*self.height)

        return {
            "agent1": {
                "nosepoke": nosepoke_pos1,
                "water": water_pos1,
                "self": ag1_discrete_pos,
                "otheragent": ag1other,
                "otherpoke": nosepoke_pos2,
            },
            "agent2": {
                "nosepoke": nosepoke_pos2,
                "water": water_pos2,
                "self": ag2_discrete_pos,
                "otheragent": ag2other,
                "otherpoke": nosepoke_pos1,
            },
        }

    def _move(self, coords, action, is_agent1):
        """
        Moves an agent (agent1 iff is_agent1=True, else agent2) from `coords` (x/y) using the
        given action (0=up, 1=right, etc..) and returns a resulting events dict:
        Agent1: "new" when entering a new field. "bumped" when having been bumped into by agent2.
        Agent2: "bumped" when bumping into agent1 (agent1 then gets -1.0).
        """
        orig_coords = coords[:]
        # Change the row: 0=up (-1), 2=down (+1)
        coords[0] += -1 if action == 0 else 1 if action == 2 else 0
        # Change the column: 1=right (+1), 3=left (-1)
        coords[1] += 1 if action == 1 else -1 if action == 3 else 0

        # check walls.
        if is_agent1:
            bound = self.water_coords1
        else:
            bound = self.water_coords2

        if coords[0] < 0:
            coords[0] = 0
        # elif coords[0] >= self.height:
        #     coords[0] = self.height - 1
        elif coords[0] >= bound[0]:
            coords[0] = bound[0]
        if is_agent1:
            if coords[1] < 0:
                coords[1] = 0
            elif coords[1] >= int(self.width / 2):  # midline
                coords[1] = int(self.width / 2) - 1
        else:
            if coords[1] < self.width / 2:
                coords[1] = int(self.width / 2)
            elif coords[1] >= self.width:
                coords[1] = self.width - 1

        # nose poke
        if is_agent1:
            if coords == self.poke_coords1:
                if not self.poke1_recorded:
                    self.poke1_recorded = True
                    return {"poke"}
            else:
                self.poke1_recorded = False

            if coords == self.water_coords1:
                return {"drink"}
        else:
            if coords == self.poke_coords2:
                if not self.poke2_recorded:
                    self.poke2_recorded = True
                    return {"poke"}
            else:
                self.poke2_recorded = False

            if coords == self.water_coords2:
                return {"drink"}

        # no action
        if action == 4:
            return {"no_action"}

        # No new tile for agent1.
        return set()

    def render(self, mode=None):
        print("_" * (self.width + 2))
        for r in range(self.height):
            print("|", end="")
            for c in range(self.width):
                field = r * self.width + c % self.width
                if self.agent1_pos == [r, c]:
                    print("1", end="")
                elif self.agent2_pos == [r, c]:
                    print("2", end="")
                elif self.poke_coords1 == [r, c]:
                    print("*", end="")
                elif self.poke_coords2 == [r, c]:
                    print("*", end="")
                elif self.water_coords1 == [r, c]:
                    print(".", end="")
                elif self.water_coords2 == [r, c]:
                    print(".", end="")
                else:
                    print(" ", end="")
            print("|")
        print("‾" * (self.width + 2))
        print(
            f"{'!SyncPoke!' if self.sync_poke == 1 else '!Miss!' if self.miss == 1 else ''}"
        )
        print(
            f"{'!Agent1Poke!' if ('poke' in self.events['agent1']) else '!Agent1Drink!' if 'drink' in self.events['agent1'] else ''}"
        )
        print(
            f"{'!Agent2Poke!' if 'poke' in self.events['agent2'] else '!Agent2Drink!' if 'drink' in self.events['agent2'] else ''}"
        )

        print("R1={: .1f}".format(self.agent1_R))
        print("R2={: .1f}".format(self.agent2_R))
        print()

    def render_image(self):
        # Set up the image size and grid parameters
        image_size = (400, 400)
        increment = 25
        grid_size = (8, 8)
        agent1_area_width = 4

        # Create a blank white image
        image = Image.new("RGB", (image_size[0] + 50, image_size[1] + 50), "white")
        draw = ImageDraw.Draw(image)

        # Calculate cell size
        cell_size = (image_size[0] // grid_size[0], image_size[1] // grid_size[1])

        # Draw grid
        for i in range(grid_size[0] + 1):
            draw.line(
                [
                    (i * cell_size[0] + increment, 0),
                    (i * cell_size[0] + increment, image_size[1]),
                ],
                fill="black",
            )

        for j in range(grid_size[1] + 1):
            draw.line(
                [
                    (0 + increment, j * cell_size[1]),
                    (image_size[0] + increment, j * cell_size[1]),
                ],
                fill="black",
            )

        # Highlight agent areas
        agent1_area = (
            0 + increment,
            0,
            agent1_area_width * cell_size[0] + increment,
            image_size[1],
        )
        agent2_area = (
            agent1_area_width * cell_size[0] + increment,
            0,
            image_size[0] + increment,
            image_size[1],
        )

        draw.rectangle(agent1_area, outline="black", width=2)
        draw.rectangle(agent2_area, outline="black", width=2)

        # Add text information
        new_font_size = 20  # Adjust the size as needed
        font = load_font(new_font_size)

        text_y_position = image_size[1] + 25

        text = (
            f"!SyncPoke!" if self.sync_poke == 1 else "!Miss!" if self.miss == 1 else ""
        )
        draw.text((170, text_y_position - 10), text, font=font, fill="black")
        # Move text information to the bottom
        self.draw_event_text(
            draw, self.events["agent1"], (30, text_y_position), font, "red"
        )
        self.draw_event_text(
            draw, self.events["agent2"], (290, text_y_position), font, "blue"
        )

        # Draw "o" at nose poke coordinates
        self.draw_symbol(
            draw, "N", font, self.poke_coords1, cell_size, increment, "yellow"
        )
        self.draw_symbol(
            draw, "N", font, self.poke_coords2, cell_size, increment, "yellow"
        )

        # Draw star at water coordinates
        self.draw_symbol(
            draw, "W", font, self.water_coords1, cell_size, increment, "green"
        )
        self.draw_symbol(
            draw, "W", font, self.water_coords2, cell_size, increment, "green"
        )
        # Draw agent positions
        self.draw_agent_position(
            draw, self.agent1_pos, increment, cell_size, color="red"
        )
        self.draw_agent_position(
            draw, self.agent2_pos, increment, cell_size, color="blue"
        )
        # Display the updated image
        self.image_list.append(image)
        # If you want to save the image, you can use self.image.save("filename.png")

    def draw_symbol(self, draw, symbol, font, position, cell_size, increment, color):
        # Calculate the center of the cell
        center_x = (position[1] + 0.5) * cell_size[0] + increment
        center_y = (position[0] + 0.5) * cell_size[1]
        left = position[1] * cell_size[0] + increment
        top = position[0] * cell_size[1]
        right = left + cell_size[0]
        bottom = top + cell_size[1]
        # paint the tile
        draw.rectangle([left, top, right, bottom], fill=color)
        # Draw the symbol at the center
        draw.text((center_x, center_y), symbol, font=font, fill="black", anchor="mm")

    def draw_agent_position(self, draw, position, increment, cell_size, color):
        center_x = (position[1] + 0.5) * cell_size[0] + increment
        center_y = (position[0] + 0.5) * cell_size[1]
        radius = (
            min(cell_size) / 4
        )  # Calculate radius as half of the minimum cell dimension

        draw.ellipse(
            [
                center_x - radius,
                center_y - radius,
                center_x + radius,
                center_y + radius,
            ],
            fill=color,
        )

    def draw_event_text(self, draw, events, position, font, color):
        text = (
            "!Agent Poke!"
            if "poke" in events
            else "!Agent Drink!" if "drink" in events else ""
        )
        draw.text(position, text, font=font, fill=color)


### control - multi agent with no obs ###
class MultiAgentSync_noobs(MultiAgentEnv):
    def __init__(self, config=None):
        """Config takes in width, height, and ts"""
        config = config or {}
        # Dimensions of the grid.
        self.randomize = config.get("randomize", True)
        self.randomize_miss = config.get("randomize_miss", False)
        self.width = config.get("width", 8)
        self.height = config.get("height", 8)
        self.poke_coords1 = config.get("Poke1", [0, 2])
        self.poke_coords2 = config.get("Poke2", [0, 6])
        self.water_coords1 = config.get("Water1", [5, 2])
        self.water_coords2 = config.get("Water2", [5, 6])
        self.agent1_pos = config.get("Agent1", [0, 0])
        self.agent2_pos = config.get("Agent2", [0, 6])
        # End an episode after this many timesteps.
        self.timestep_limit = config.get("ts", 200)
        self.movement_reward = config.get("movement_reward", -0.1)
        self.sync_limit = config.get(
            "sync_limit", 2
        )  # default 2 steps but record up to 5
        self.observation_space = Dict(
            {
                "nosepoke1": Discrete(self.width / 2),
                "water1": Discrete(self.width / 2),
                # "otheragent1": Discrete(self.width / 2),
                "self1": Discrete(self.width / 2),
                # "otherpoke1": Discrete(self.width / 2),
                "nosepoke0": Discrete(self.width / 2),
                "water0": Discrete(self.height),
                # "otheragent0": Discrete(self.height),
                "self0": Discrete(self.height),
                # "otherpoke0": Discrete(self.height),
            }
        )
        # 0=up, 1=right, 2=down, 3=left, 4 = nothing
        self.action_space = Discrete(5)

        # Reset env.
        self.reset()

    def reset(self):
        """Returns initial observation of next(!) episode."""
        # Row-major coords.

        if self.randomize:
            self.agent1_pos = [
                random.randint(0, self.height - 1),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.agent2_pos = [
                random.randint(0, self.height - 1),
                random.randint(int(self.width / 2), self.width - 1),
            ]
            self.water_coords1 = [
                random.randint(int(self.height / 2), self.height - 1),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.poke_coords1 = [
                random.randint(0, int(self.height / 2) - 2),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.water_coords2 = [
                random.randint(int(self.height / 2), self.height - 1),
                random.randint(int(self.width / 2), self.width - 1),
            ]
            self.poke_coords2 = [
                random.randint(0, int(self.height / 2) - 2),
                random.randint(int(self.width / 2), self.width - 1),
            ]
        # punishment for movements

        # Accumulated rewards in this episode.
        self.agent1_R = 0.0
        self.agent2_R = 0.0

        # reward availability now
        self.water_available1 = 0
        self.water_available2 = 0
        self.gotwater1 = False
        self.gotwater2 = False
        self.poke1_recorded = False  # only record the first time agent pokes if the agent stays at the nose poke
        self.poke2_recorded = False
        self.sync_poke = 0
        self.nsync = 0
        self.miss = 0
        self.poke_history1 = np.repeat(False, 5)  # poke in the last time point
        self.poke_history2 = np.repeat(False, 5)

        self.freeze1 = 0
        self.freeze2 = 0
        self.timeout = False

        # info dict
        self.ncorrect = 0
        self.ncorrect1 = 0
        self.ncorrect2 = 0
        self.nmiss1 = 0
        self.nmiss2 = 0
        self.npoke1 = 0
        self.npoke2 = 0
        self.ndrink1 = 0
        self.ndrink2 = 0
        # How many timesteps have we done in this episode.
        self.timesteps = 0

        self.image_list = []
        self.grid_size = (self.width, self.height)
        # Return the initial observation in the new episode.
        return self._get_obs()

    def step(self, action: dict):
        """
        Returns (next observation, rewards, dones, infos) after having taken the given actions.

        e.g.
        `action={"agent1": action_for_agent1, "agent2": action_for_agent2}`
        """
        self.sync_poke = 0
        self.miss = 0
        self.gotwater1 = False
        self.gotwater2 = False
        # increase our time steps counter by 1.
        self.timesteps += 1
        # An episode is "done" when we reach the time step limit.
        is_done = self.timesteps >= self.timestep_limit

        # time of drinking is random
        if self.freeze1 > 0:
            self.freeze1 = self.freeze1 - 1  # no action
            r1 = 0
            events1 = []
        else:
            events1 = self._move(self.agent1_pos, action["agent1"], is_agent1=1)

            if self.timeout:
                events1 = []
            if "drink" in events1:
                self.ndrink1 += 1
            elif "poke" in events1:
                self.npoke1 += 1
            if self.water_available1 == 1 and "drink" in events1:
                r1 = 2.0
                self.gotwater1 = True
                # self.drink1_list.append(self.timesteps)
                self.freeze1 = np.random.randint(4)
                self.water_available1 = 0
                if self.randomize:
                    self.water_coords1 = [
                        random.randint(int(self.height / 2), self.height - 1),
                        random.randint(0, int(self.width / 2) - 1),
                    ]  # upper left corner
                    self.poke_coords1 = [
                        random.randint(0, int(self.height / 2) - 2),
                        random.randint(0, int(self.width / 2) - 1),
                    ]  # upper left corner
            else:
                r1 = self.movement_reward
        # if "poke" in events1:
        #     self.poke1_list.append(self.timesteps)

        if self.freeze2 > 0:
            self.freeze2 = self.freeze2 - 1.0  # no action
            r2 = 0
            events2 = []
        else:
            events2 = self._move(self.agent2_pos, action["agent2"], is_agent1=0)

            if self.timeout:
                events2 = []
            if "drink" in events2:
                self.ndrink2 += 1
            elif "poke" in events2:
                self.npoke2 += 1
            if self.water_available2 == 1.0 and "drink" in events2:
                r2 = 2.0
                self.gotwater2 = True
                # self.drink2_list.append(self.timesteps)
                self.freeze2 = np.random.randint(4)
                self.water_available2 = 0
                if self.randomize:
                    self.water_coords2 = [
                        random.randint(int(self.height / 2), self.height - 1),
                        random.randint(int(self.width / 2), self.width - 1),
                    ]
                    self.poke_coords2 = [
                        random.randint(0, int(self.height / 2) - 2),
                        random.randint(int(self.width / 2), self.width - 1),
                    ]
            else:
                r2 = self.movement_reward

        # if "poke" in events2:
        #     self.poke2_list.append(self.timesteps)

        self.timeout = False
        poke_mat = np.array(
            [
                np.append(self.poke_history1[-self.sync_limit :], "poke" in events1),
                np.append(self.poke_history2[-self.sync_limit :], "poke" in events2),
            ]
        )
        # print(poke_mat)
        if np.all(np.any(poke_mat, axis=1)):  # sync poke
            self.sync_poke = 1

            # self.correct_list.append(self.timesteps)
            # reset poking history
            self.poke_history1 = np.repeat(False, 5)
            self.poke_history2 = np.repeat(False, 5)
        # if not in sync, give pushnishment to both
        elif np.any(poke_mat[:, 0]):
            r1 = -0.5
            r2 = -0.5
            self.poke_history1 = np.repeat(False, 5)
            self.poke_history2 = np.repeat(False, 5)
            # self.timeout = True
            self.miss = 1
            if poke_mat[0, 0]:
                self.nmiss1 += 1
                # self.miss1_list.append(self.timesteps)
            elif poke_mat[1, 0]:
                self.nmiss2 += 1
                # self.miss2_list.append(self.timesteps)
            if self.randomize_miss:
                self.water_coords1 = [
                    random.randint(int(self.height / 2), self.height - 1),
                    random.randint(0, int(self.width / 2) - 1),
                ]  # upper left corner
                self.poke_coords1 = [
                    random.randint(0, int(self.height / 2) - 2),
                    random.randint(0, int(self.width / 2) - 1),
                ]  # upper left corner
                self.water_coords2 = [
                    random.randint(int(self.height / 2), self.height - 1),
                    random.randint(int(self.width / 2), self.width - 1),
                ]
                self.poke_coords2 = [
                    random.randint(0, int(self.height / 2) - 2),
                    random.randint(int(self.width / 2), self.width - 1),
                ]
        else:
            self.poke_history1 = np.append(self.poke_history1[1:], "poke" in events1)
            self.poke_history2 = np.append(self.poke_history2[1:], "poke" in events2)

        if (
            self.sync_poke == 1
            and self.water_available1 == 0
            and self.water_available2 == 0
        ):  # cannot get double reward for sync poke
            r1 = 2.0
            r2 = 2.0
            self.ncorrect += 1
        if self.sync_poke == 1:
            self.water_available1 = 1
            self.water_available2 = 1
            self.nsync += 1

        # Get observations (based on new agent positions).
        obs = self._get_obs()

        self.agent1_R += r1
        self.agent2_R += r2

        rewards = {
            "agent1": r1,
            "agent2": r2,
        }

        # Generate a `done` dict (per-agent and total).
        dones = {
            "agent1": is_done,
            "agent2": is_done,
            # special `__all__` key indicates that the episode is done for all agents.
            "__all__": is_done,
        }
        self.events = {
            "agent1": events1,
            "agent2": events2,
        }
        info = {
            "agent1": {
                "ncorrect": self.ncorrect,
                "ncorrect1": self.ncorrect1,
                "nmiss": self.nmiss1,
                "npoke1": self.npoke1,
                "ndrink1": self.ndrink1,
            },
            "agent2": {
                "ncorrect": self.ncorrect,
                "ncorrect2": self.ncorrect2,
                "nmiss": self.nmiss2,
                "npoke2": self.npoke2,
                "ndrink2": self.ndrink2,
            },
        }

        return obs, rewards, dones, info  # <- info dict (not needed here).

    def _get_obs(self):
        """
        Returns obs space for one agent using each
        agent's current x/y-positions.
        """

        return {
            "agent1": {
                "nosepoke0": self.poke_coords1[0],
                "water0": self.water_coords1[0],
                "self0": self.agent1_pos[0],
                # "otheragent0": self.agent2_pos[0],
                # "otherpoke0": self.poke_coords2[0],
                "nosepoke1": self.poke_coords1[1],
                "water1": self.water_coords1[1],
                "self1": self.agent1_pos[1],
                # "otheragent1": self.agent2_pos[1] - 4,
                # otherpoke1": self.poke_coords2[1] - 4,
            },
            "agent2": {
                "nosepoke0": self.poke_coords2[0],
                "water0": self.water_coords2[0],
                "self0": self.agent2_pos[0],
                # "otheragent0": self.agent1_pos[0],
                # "otherpoke0": self.poke_coords1[0],
                "nosepoke1": self.poke_coords2[1] - 4,
                "water1": self.water_coords2[1] - 4,
                "self1": self.agent2_pos[1] - 4,
                # "otheragent1": self.agent1_pos[1],
                # "otherpoke1": self.poke_coords1[1],
            },
        }

    def _move(self, coords, action, is_agent1):
        """
        Moves an agent (agent1 iff is_agent1=True, else agent2) from `coords` (x/y) using the
        given action (0=up, 1=right, etc..) and returns a resulting events dict:
        Agent1: "new" when entering a new field. "bumped" when having been bumped into by agent2.
        Agent2: "bumped" when bumping into agent1 (agent1 then gets -1.0).
        """
        orig_coords = coords[:]
        # Change the row: 0=up (-1), 2=down (+1)
        coords[0] += -1 if action == 0 else 1 if action == 2 else 0
        # Change the column: 1=right (+1), 3=left (-1)
        coords[1] += 1 if action == 1 else -1 if action == 3 else 0

        # check walls.
        # if is_agent1:
        #     bound = self.water_coords1
        # else:
        #     bound = self.water_coords2

        if coords[0] < 0:
            coords[0] = 0
        elif coords[0] >= self.height:
            coords[0] = self.height - 1
        # elif coords[0] >= bound[0]:
        #     coords[0] = bound[0]
        if is_agent1:
            if coords[1] < 0:
                coords[1] = 0
            elif coords[1] >= int(self.width / 2):  # midline
                coords[1] = int(self.width / 2) - 1
        else:
            if coords[1] < self.width / 2:
                coords[1] = int(self.width / 2)
            elif coords[1] >= self.width:
                coords[1] = self.width - 1

        # nose poke
        if is_agent1:
            if coords == self.poke_coords1:
                if not self.poke1_recorded:
                    self.poke1_recorded = True
                    return {"poke"}
            else:
                self.poke1_recorded = False

            if coords == self.water_coords1:
                return {"drink"}
        else:
            if coords == self.poke_coords2:
                if not self.poke2_recorded:
                    self.poke2_recorded = True
                    return {"poke"}
            else:
                self.poke2_recorded = False

            if coords == self.water_coords2:
                return {"drink"}

        # no action
        if action == 4:
            return {"no_action"}

        # No new tile for agent1.
        return set()

    def render(self, mode=None):
        print("_" * (self.width + 2))
        for r in range(self.height):
            print("|", end="")
            for c in range(self.width):
                field = r * self.width + c % self.width
                if self.agent1_pos == [r, c]:
                    print("1", end="")
                elif self.agent2_pos == [r, c]:
                    print("2", end="")
                elif self.poke_coords1 == [r, c]:
                    print("*", end="")
                elif self.poke_coords2 == [r, c]:
                    print("*", end="")
                elif self.water_coords1 == [r, c]:
                    print(".", end="")
                elif self.water_coords2 == [r, c]:
                    print(".", end="")
                else:
                    print(" ", end="")
            print("|")
        print("‾" * (self.width + 2))
        print(
            f"{'!SyncPoke!' if self.sync_poke == 1 else '!Miss!' if self.miss == 1 else ''}"
        )
        print(
            f"{'!Agent1Poke!' if ('poke' in self.events['agent1']) else '!Agent1Drink!' if 'drink' in self.events['agent1'] else ''}"
        )
        print(
            f"{'!Agent2Poke!' if 'poke' in self.events['agent2'] else '!Agent2Drink!' if 'drink' in self.events['agent2'] else ''}"
        )

        print("R1={: .1f}".format(self.agent1_R))
        print("R2={: .1f}".format(self.agent2_R))
        print()

    def render_image(self):
        # Set up the image size and grid parameters
        image_size = (400, 400)
        increment = 25
        grid_size = (8, 8)
        agent1_area_width = 4

        # Create a blank white image
        image = Image.new("RGB", (image_size[0] + 50, image_size[1] + 50), "white")
        draw = ImageDraw.Draw(image)

        # Calculate cell size
        cell_size = (image_size[0] // grid_size[0], image_size[1] // grid_size[1])

        # Draw grid
        for i in range(grid_size[0] + 1):
            draw.line(
                [
                    (i * cell_size[0] + increment, 0),
                    (i * cell_size[0] + increment, image_size[1]),
                ],
                fill="black",
            )

        for j in range(grid_size[1] + 1):
            draw.line(
                [
                    (0 + increment, j * cell_size[1]),
                    (image_size[0] + increment, j * cell_size[1]),
                ],
                fill="black",
            )

        # Highlight agent areas
        agent1_area = (
            0 + increment,
            0,
            agent1_area_width * cell_size[0] + increment,
            image_size[1],
        )
        agent2_area = (
            agent1_area_width * cell_size[0] + increment,
            0,
            image_size[0] + increment,
            image_size[1],
        )

        draw.rectangle(agent1_area, outline="black", width=2)
        draw.rectangle(agent2_area, outline="black", width=2)

        # Add text information
        new_font_size = 20  # Adjust the size as needed
        font = load_font(new_font_size)

        text_y_position = image_size[1] + 25

        text = (
            f"!SyncPoke!" if self.sync_poke == 1 else "!Miss!" if self.miss == 1 else ""
        )
        draw.text((170, text_y_position - 10), text, font=font, fill="black")
        # Move text information to the bottom
        self.draw_event_text(
            draw, self.events["agent1"], (30, text_y_position), font, "red"
        )
        self.draw_event_text(
            draw, self.events["agent2"], (290, text_y_position), font, "blue"
        )

        # Draw "o" at nose poke coordinates
        self.draw_symbol(
            draw, "N", font, self.poke_coords1, cell_size, increment, "yellow"
        )
        self.draw_symbol(
            draw, "N", font, self.poke_coords2, cell_size, increment, "yellow"
        )

        # Draw star at water coordinates
        self.draw_symbol(
            draw, "W", font, self.water_coords1, cell_size, increment, "green"
        )
        self.draw_symbol(
            draw, "W", font, self.water_coords2, cell_size, increment, "green"
        )
        # Draw agent positions
        self.draw_agent_position(
            draw, self.agent1_pos, increment, cell_size, color="red"
        )
        self.draw_agent_position(
            draw, self.agent2_pos, increment, cell_size, color="blue"
        )
        # Display the updated image
        self.image_list.append(image)
        # If you want to save the image, you can use self.image.save("filename.png")

    def draw_symbol(self, draw, symbol, font, position, cell_size, increment, color):
        # Calculate the center of the cell
        center_x = (position[1] + 0.5) * cell_size[0] + increment
        center_y = (position[0] + 0.5) * cell_size[1]
        left = position[1] * cell_size[0] + increment
        top = position[0] * cell_size[1]
        right = left + cell_size[0]
        bottom = top + cell_size[1]
        # paint the tile
        draw.rectangle([left, top, right, bottom], fill=color)
        # Draw the symbol at the center
        draw.text((center_x, center_y), symbol, font=font, fill="black", anchor="mm")

    def draw_agent_position(self, draw, position, increment, cell_size, color):
        center_x = (position[1] + 0.5) * cell_size[0] + increment
        center_y = (position[0] + 0.5) * cell_size[1]
        radius = (
            min(cell_size) / 4
        )  # Calculate radius as half of the minimum cell dimension

        draw.ellipse(
            [
                center_x - radius,
                center_y - radius,
                center_x + radius,
                center_y + radius,
            ],
            fill=color,
        )

    def draw_event_text(self, draw, events, position, font, color):
        text = (
            "!Agent Poke!"
            if "poke" in events
            else "!Agent Drink!" if "drink" in events else ""
        )
        draw.text(position, text, font=font, fill=color)


### single task no obs control ###
class MultiAgentSing_noobs(MultiAgentEnv):
    def __init__(self, config=None):
        """Config takes in width, height, and ts"""
        config = config or {}
        # Dimensions of the grid.
        self.randomize = config.get("randomize", True)
        self.width = config.get("width", 8)
        self.height = config.get("height", 6)
        self.vision = config.get("Vision", [1, 2])
        self.poke_coords1 = config.get("Poke1", [0, 2])
        self.poke_coords2 = config.get("Poke2", [0, 6])
        self.water_coords1 = config.get("Water1", [5, 2])
        self.water_coords2 = config.get("Water2", [5, 6])
        self.agent1_pos = config.get("Agent1", [0, 0])
        self.agent2_pos = config.get("Agent2", [0, 6])
        # End an episode after this many timesteps.
        self.timestep_limit = config.get("ts", 200)
        self.sync_limit = config.get(
            "sync_limit", 2
        )  # default 2 steps but record up to 5
        self.movement_reward = config.get("movement_reward", -0.1)
        self.observation_space = Dict(
            {
                "nosepoke1": Discrete(self.width / 2),
                "water1": Discrete(self.width / 2),
                # "otheragent1": Discrete(self.width / 2),
                "self1": Discrete(self.width / 2),
                # "otherpoke1": Discrete(self.width / 2),
                "nosepoke0": Discrete(self.width / 2),
                "water0": Discrete(self.height),
                # "otheragent0": Discrete(self.height),
                "self0": Discrete(self.height),
                # "otherpoke0": Discrete(self.height),
            }
        )
        # 0=up, 1=right, 2=down, 3=left, 4 = nothing
        self.action_space = Discrete(5)

        # Reset env.
        self.reset()

    def reset(self):
        """Returns initial observation of next(!) episode."""
        # Row-major coords.
        if self.randomize:
            self.agent1_pos = [
                random.randint(0, self.height - 1),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.agent2_pos = [
                random.randint(0, self.height - 1),
                random.randint(int(self.width / 2), self.width - 1),
            ]
            self.water_coords1 = [
                random.randint(int(self.height / 2), self.height - 1),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.poke_coords1 = [
                random.randint(0, int(self.height / 2) - 2),
                random.randint(0, int(self.width / 2) - 1),
            ]
            self.water_coords2 = [
                random.randint(int(self.height / 2), self.height - 1),
                random.randint(int(self.width / 2), self.width - 1),
            ]
            self.poke_coords2 = [
                random.randint(0, int(self.height / 2) - 2),
                random.randint(int(self.width / 2), self.width - 1),
            ]
        # reward availability now
        self.agent1_R = 0.0
        self.agent2_R = 0.0
        self.water_available1 = False
        self.water_available2 = False
        self.gotwater1 = False
        self.gotwater2 = False

        self.ncorrect = 0
        self.ncorrect1 = 0
        self.ncorrect2 = 0
        self.nmiss1 = 0
        self.nmiss2 = 0
        self.npoke1 = 0
        self.npoke2 = 0
        self.ndrink1 = 0
        self.ndrink2 = 0

        self.sync_poke = 0
        self.miss = 0
        self.poke_history1 = np.array([False, False])  # poke in the last time point
        self.poke_history2 = np.array([False, False])
        self.freeze1 = 0
        self.freeze2 = 0
        self.timeout = False

        self.poke1_recorded = False  # only record the first time agent pokes if the agent stays at the nose poke
        self.poke2_recorded = False

        self.timesteps = 0
        self.image_list = []
        self.grid_size = (self.width, self.height)
        # Return the initial observation in the new episode.
        return self._get_obs()

    def step(self, action: dict):
        """
        Returns (next observation, rewards, dones, infos) after having taken the given actions.

        e.g.
        `action={"agent1": action_for_agent1, "agent2": action_for_agent2}`
        """
        self.sync_poke = 0
        self.miss = 0
        self.gotwater1 = False
        self.gotwater2 = False
        # print(self.water_available1)
        # increase our time steps counter by 1.
        self.timesteps += 1
        # An episode is "done" when we reach the time step limit.
        is_done = self.timesteps >= self.timestep_limit
        # print(self.poke2_recorded)
        # time of drinking is random
        if self.freeze1 > 0:
            self.freeze1 = self.freeze1 - 1.0  # no action
            r1 = 0
            events1 = []

        else:
            events1 = self._move(self.agent1_pos, action["agent1"], is_agent1=1)

            if self.timeout:
                events1 = []
            if "drink" in events1:
                self.ndrink1 += 1
            elif "poke" in events1:
                self.npoke1 += 1
            if self.water_available1 and "drink" in events1:
                r1 = 2.0
                self.ncorrect1 += 1
                self.gotwater1 = True
                # self.drink1_list.append(self.timesteps)
                self.freeze1 = np.random.randint(4)
                self.water_available1 = False
                if self.randomize:
                    self.water_coords1 = [
                        random.randint(int(self.height / 2), self.height - 1),
                        random.randint(0, int(self.width / 2) - 1),
                    ]  # upper left corner
                    self.poke_coords1 = [
                        random.randint(0, int(self.height / 2) - 2),
                        random.randint(0, int(self.width / 2) - 1),
                    ]  # upper left corner
            elif (not self.water_available1) and "poke" in events1:
                r1 = 2.0
                self.water_available1 = True
                # self.poke1_list.append(self.timesteps)

            # elif "no_action" in events1:
            #     r1 = -0.1
            else:
                r1 = self.movement_reward

        if self.freeze2 > 0:
            self.freeze2 = self.freeze2 - 1.0  # no action
            r2 = 0
            events2 = []
        else:
            events2 = self._move(self.agent2_pos, action["agent2"], is_agent1=0)

            if self.timeout:
                events2 = []
            if "drink" in events2:
                self.ndrink2 += 1
            elif "poke" in events2:
                self.npoke2 += 1
            if self.water_available2 and "drink" in events2:
                r2 = 2.0
                self.ncorrect2 += 1
                self.gotwater2 = True
                # self.drink2_list.append(self.timesteps)
                self.freeze2 = np.random.randint(4)
                self.water_available2 = False
                if self.randomize:
                    self.water_coords2 = [
                        random.randint(int(self.height / 2), self.height - 1),
                        random.randint(int(self.width / 2), self.width - 1),
                    ]  # upper left corner
                    self.poke_coords2 = [
                        random.randint(0, int(self.height / 2) - 2),
                        random.randint(int(self.width / 2), self.width - 1),
                    ]  # upper left corner
            elif (not self.water_available2) and "poke" in events2:
                r2 = 2.0
                self.water_available2 = True
                # self.poke2_list.append(self.timesteps)
            # elif "no_action" in events2:
            #     r2 = -0.1
            else:
                r2 = self.movement_reward

        poke_mat = np.array(
            [
                np.append(self.poke_history1[-self.sync_limit :], "poke" in events1),
                np.append(self.poke_history2[-self.sync_limit :], "poke" in events2),
            ]
        )
        # print(poke_mat)
        if np.all(np.any(poke_mat, axis=1)):  # sync poke
            self.sync_poke = 1
            self.ncorrect += 1
            # reset poking history
            self.poke_history1 = np.repeat(False, 5)
            self.poke_history2 = np.repeat(False, 5)
        # if not in sync, give pushnishment to both and create time out - any poking in the next time step does not count
        elif np.any(poke_mat[:, 0]):
            self.poke_history1 = np.repeat(False, 5)
            self.poke_history2 = np.repeat(False, 5)
            self.miss = 1
            if poke_mat[0, 0]:
                self.nmiss1 += 1
            elif poke_mat[1, 0]:
                self.nmiss2 += 1
        else:
            self.poke_history1 = np.append(self.poke_history1[1:], "poke" in events1)
            self.poke_history2 = np.append(self.poke_history2[1:], "poke" in events2)

        # Get observations (based on new agent positions).
        obs = self._get_obs()

        self.agent1_R += r1
        self.agent2_R += r2

        rewards = {
            "agent1": r1,
            "agent2": r2,
        }

        # Generate a `done` dict (per-agent and total).
        dones = {
            "agent1": is_done,
            "agent2": is_done,
            # special `__all__` key indicates that the episode is done for all agents.
            "__all__": is_done,
        }
        self.events = {
            "agent1": events1,
            "agent2": events2,
        }

        info = {
            "agent1": {
                "ncorrect": self.ncorrect,
                "ncorrect1": self.ncorrect1,
                "nmiss": self.nmiss1,
                "npoke1": self.npoke1,
                "ndrink1": self.ndrink1,
            },
            "agent2": {
                "ncorrect": self.ncorrect,
                "ncorrect2": self.ncorrect2,
                "nmiss": self.nmiss2,
                "npoke2": self.npoke2,
                "ndrink2": self.ndrink2,
            },
        }
        return obs, rewards, dones, info  # <- info dict (not needed here).

    def _get_obs(self):
        """
        Returns obs space for one agent using each
        agent's current x/y-positions.
        """

        # discrete coordinate of the locations of nose poke water port and
        return {
            "agent1": {
                "nosepoke0": self.poke_coords1[0],
                "water0": self.water_coords1[0],
                "self0": self.agent1_pos[0],
                # "otheragent0": self.agent2_pos[0],
                # "otherpoke0": self.poke_coords2[0],
                "nosepoke1": self.poke_coords1[1],
                "water1": self.water_coords1[1],
                "self1": self.agent1_pos[1],
                # "otheragent1": self.agent2_pos[1] - 4,
                # "otherpoke1": self.poke_coords2[1] - 4,
            },
            "agent2": {
                "nosepoke0": self.poke_coords2[0],
                "water0": self.water_coords2[0],
                "self0": self.agent2_pos[0],
                # "otheragent0": self.agent1_pos[0],
                # "otherpoke0": self.poke_coords1[0],
                "nosepoke1": self.poke_coords2[1] - 4,
                "water1": self.water_coords2[1] - 4,
                "self1": self.agent2_pos[1] - 4,
                # "otheragent1": self.agent1_pos[1],
                # "otherpoke1": self.poke_coords1[1],
            },
        }

    def _move(self, coords, action, is_agent1):
        """
        Moves an agent (agent1 iff is_agent1=True, else agent2) from `coords` (x/y) using the
        given action (0=up, 1=right, etc..) and returns a resulting events dict:
        Agent1: "new" when entering a new field. "bumped" when having been bumped into by agent2.
        Agent2: "bumped" when bumping into agent1 (agent1 then gets -1.0).
        """
        orig_coords = coords[:]
        # Change the row: 0=up (-1), 2=down (+1)
        coords[0] += -1 if action == 0 else 1 if action == 2 else 0
        # Change the column: 1=right (+1), 3=left (-1)
        coords[1] += 1 if action == 1 else -1 if action == 3 else 0

        # check walls.

        if coords[0] < 0:
            coords[0] = 0
        elif coords[0] >= self.height:
            coords[0] = self.height - 1

        if is_agent1:
            if coords[1] < 0:
                coords[1] = 0
            elif coords[1] >= int(self.width / 2):  # midline
                coords[1] = int(self.width / 2) - 1

        else:
            if coords[1] < self.width / 2:
                coords[1] = int(self.width / 2)
            elif coords[1] >= self.width:
                coords[1] = self.width - 1

        # update agent location
        # nose poke
        if is_agent1:
            if coords == self.poke_coords1:
                if not self.poke1_recorded:
                    self.poke1_recorded = True
                    return {"poke"}
            else:
                self.poke1_recorded = False

            if coords == self.water_coords1:
                return {"drink"}
        else:
            if coords == self.poke_coords2:
                if not self.poke2_recorded:
                    self.poke2_recorded = True
                    return {"poke"}
            else:
                self.poke2_recorded = False

            if coords == self.water_coords2:
                return {"drink"}

        # no action
        if action == 4:
            return {"no_action"}
        # No new tile for agent1.
        return set()

    def render(self, mode=None):
        print("_" * (self.width + 2))
        for r in range(self.height):
            print("|", end="")
            for c in range(self.width):
                field = r * self.width + c % self.width
                if self.agent1_pos == [r, c]:
                    print("1", end="")
                elif self.agent2_pos == [r, c]:
                    print("2", end="")
                elif self.poke_coords1 == [r, c]:
                    print("*", end="")
                elif self.poke_coords2 == [r, c]:
                    print("*", end="")
                elif self.water_coords1 == [r, c]:
                    print(".", end="")
                elif self.water_coords2 == [r, c]:
                    print(".", end="")
                else:
                    print(" ", end="")
            print("|")
        print("‾" * (self.width + 2))
        print(
            f"{'!SyncPoke!' if self.sync_poke == 1 else '!Miss!' if self.miss == 1 else ''}"
        )
        print(
            f"{'!Agent1Poke!' if ('poke' in self.events['agent1']) else '!Agent1Drink!' if 'drink' in self.events['agent1'] else ''}"
        )
        print(
            f"{'!Agent2Poke!' if 'poke' in self.events['agent2'] else '!Agent2Drink!' if 'drink' in self.events['agent2'] else ''}"
        )

        print("R1={: .1f}".format(self.agent1_R))
        print("R2={: .1f}".format(self.agent2_R))
        print()

    def render_image(self):
        # Set up the image size and grid parameters
        image_size = (400, 400)
        increment = 25
        grid_size = (8, 8)
        agent1_area_width = 4

        # Create a blank white image
        image = Image.new("RGB", (image_size[0] + 50, image_size[1] + 50), "white")
        draw = ImageDraw.Draw(image)

        # Calculate cell size
        cell_size = (image_size[0] // grid_size[0], image_size[1] // grid_size[1])

        # Draw grid
        for i in range(grid_size[0] + 1):
            draw.line(
                [
                    (i * cell_size[0] + increment, 0),
                    (i * cell_size[0] + increment, image_size[1]),
                ],
                fill="black",
            )

        for j in range(grid_size[1] + 1):
            draw.line(
                [
                    (0 + increment, j * cell_size[1]),
                    (image_size[0] + increment, j * cell_size[1]),
                ],
                fill="black",
            )

        # Highlight agent areas
        agent1_area = (
            0 + increment,
            0,
            agent1_area_width * cell_size[0] + increment,
            image_size[1],
        )
        agent2_area = (
            agent1_area_width * cell_size[0] + increment,
            0,
            image_size[0] + increment,
            image_size[1],
        )

        draw.rectangle(agent1_area, outline="black", width=2)
        draw.rectangle(agent2_area, outline="black", width=2)

        # Add text information
        new_font_size = 20  # Adjust the size as needed
        font = load_font(new_font_size)

        text_y_position = image_size[1] + 25

        text = (
            f"!SyncPoke!" if self.sync_poke == 1 else "!Miss!" if self.miss == 1 else ""
        )
        draw.text((170, text_y_position - 10), text, font=font, fill="black")
        # Move text information to the bottom
        self.draw_event_text(
            draw, self.events["agent1"], (30, text_y_position), font, "red"
        )
        self.draw_event_text(
            draw, self.events["agent2"], (290, text_y_position), font, "blue"
        )

        # Draw "o" at nose poke coordinates
        self.draw_symbol(
            draw, "N", font, self.poke_coords1, cell_size, increment, "yellow"
        )
        self.draw_symbol(
            draw, "N", font, self.poke_coords2, cell_size, increment, "yellow"
        )

        # Draw star at water coordinates
        self.draw_symbol(
            draw, "W", font, self.water_coords1, cell_size, increment, "green"
        )
        self.draw_symbol(
            draw, "W", font, self.water_coords2, cell_size, increment, "green"
        )
        # Draw agent positions
        self.draw_agent_position(
            draw, self.agent1_pos, increment, cell_size, color="red"
        )
        self.draw_agent_position(
            draw, self.agent2_pos, increment, cell_size, color="blue"
        )
        # Display the updated image
        self.image_list.append(image)
        # If you want to save the image, you can use self.image.save("filename.png")

    def draw_symbol(self, draw, symbol, font, position, cell_size, increment, color):
        # Calculate the center of the cell
        center_x = (position[1] + 0.5) * cell_size[0] + increment
        center_y = (position[0] + 0.5) * cell_size[1]
        left = position[1] * cell_size[0] + increment
        top = position[0] * cell_size[1]
        right = left + cell_size[0]
        bottom = top + cell_size[1]
        # paint the tile
        draw.rectangle([left, top, right, bottom], fill=color)
        # Draw the symbol at the center
        draw.text((center_x, center_y), symbol, font=font, fill="black", anchor="mm")

    def draw_agent_position(self, draw, position, increment, cell_size, color):
        center_x = (position[1] + 0.5) * cell_size[0] + increment
        center_y = (position[0] + 0.5) * cell_size[1]
        radius = (
            min(cell_size) / 4
        )  # Calculate radius as half of the minimum cell dimension

        draw.ellipse(
            [
                center_x - radius,
                center_y - radius,
                center_x + radius,
                center_y + radius,
            ],
            fill=color,
        )

    def draw_event_text(self, draw, events, position, font, color):
        text = (
            "!Agent Poke!"
            if "poke" in events
            else "!Agent Drink!" if "drink" in events else ""
        )
        draw.text(position, text, font=font, fill=color)


### social homeostasis task ###

# Isolation conditions, in "days" of prior isolation. One is sampled per
# episode so that every training batch contains a mix of conditions.
ISOLATION_CONDITIONS = (0, 1, 3, 5)


class SocialHomeostasis_fullobs(MultiAgentEnv):
    """One moving agent (agent1) and one stationary social partner (agent2).

    agent2 never moves: its action is ignored entirely by step(), so no policy,
    boundary check or randomization can displace it. It stays in the obs/reward/
    done dicts only so the existing evaluation scripts, which query
    policy2 with obs["agent2"], keep working.

    The moving agent carries one homeostatic variable owned by the environment
    (not by the network): social need, which rises in isolation toward a ceiling
    and falls by a flat decrement in contact. Growth is proportional to the
    remaining headroom, so the drift is dN/dt = -k(N - target) and there is a
    stable interior fixed point at contact fraction f:

        N* = 1 - f * satiation / ((1 - f) * build)

    Read the other way, this is what pins the duty cycle: setting N* to the set
    point and solving for f gives the contact fraction the policy must hold to
    stay regulated - 0.138 at the shipped rates. Nothing else in the environment
    determines it.

    A second, opposing "solitude" need lived here until the social-need-solo
    branch. It did not enter that fixed point, and at f = 0.138 its own
    equilibrium sat below its set point, so at steady state it rewarded contact
    rather than opposing it. Its only real effect was truncating the long
    opening bouts of the deprived conditions. See git history on
    solitude-proportional-recovery for the rates and the sweep behind them.

    The initial social need of each isolation condition is not stipulated: the
    prior isolation period is simulated step by step with the same rule that
    governs need during the episode, so the isolation -> need relationship and
    its saturation at long durations are both consequences of one parameter.
    Reward is the reduction in squared error against that set point, so
    contact only pays while the agent is actually socially deprived. The target
    behavior is: longer prior isolation -> higher initial social need -> faster
    approach -> more contact -> need falls -> eventually leave once satiated.

    Contact is exact cell co-occupancy, matching how the cooperative task
    defines being at the nose poke or the water port.
    """

    def __init__(self, config=None):
        """Config takes in width, height, ts, and the homeostasis parameters."""
        config = config or {}
        # Dimensions of the grid.
        self.randomize = config.get("randomize", True)
        self.width = config.get("width", 8)
        self.height = config.get("height", 8)
        # The stationary partner sits at the middle of the arena by default.
        self.partner_pos = list(
            config.get("Partner", [self.height // 2, self.width // 2])
        )
        self.agent1_pos = list(config.get("Agent1", [0, 0]))
        self.agent2_pos = list(self.partner_pos)
        # End an episode after this many timesteps.
        self.timestep_limit = config.get("ts", 200)

        # --- homeostasis parameters (all overridable from env_config) ---
        self.social_need_min = config.get("social_need_min", 0.0)
        self.social_need_max = config.get("social_need_max", 1.0)
        self.social_set_point = config.get("social_set_point", 0.2)
        # Need builds at the same *rule* whether the agent is alone before the
        # episode or alone during it, but the rate is now separately specified
        # for the two, because they play different roles in the design:
        #
        #   isolation - part of the protocol. It is what "1 day deprived"
        #     means, so it has to be identical across arms or the conditions
        #     are not the same conditions.
        #   reunion   - the independent variable of the slide-44 sweep, k_b.
        #
        # Both default to the legacy single key, so a pre-split env_config
        # reproduces the old behaviour exactly and old checkpoints stay
        # evaluable. See the social_build_rate property below.
        _legacy_build_rate = config.get("social_build_rate", 0.001)
        self.social_build_rate_isolation = config.get(
            "social_build_rate_isolation", _legacy_build_rate
        )
        self.social_build_rate_reunion = config.get(
            "social_build_rate_reunion", _legacy_build_rate
        )
        self.social_satiation_rate = config.get("social_satiation_rate", 0.005)
        # Diminishing satiation during prolonged contact, the slide-57 change:
        #
        #     k_s,eff = k_s * exp(-l_t / K)
        #
        # where l_t is the number of steps already spent in the *current*
        # contact bout and K is this decay scale. None - the default and every
        # run before 2026-08-12 - means the flat decrement, unchanged.
        #
        # Why it should move the termination hazard. Under a flat k_s a bout can
        # remove unlimited need, so one long bout regulates any condition and
        # the only thing that ever pushes the agent out is overshooting the set
        # point. Under decay a single bout can remove at most
        #
        #     k_s / (1 - exp(-1/K))  ~=  k_s * K
        #
        # no matter how long it lasts - 0.26 at K = 25, 0.51 at K = 50, 1.0 at
        # K = 100 for k_s = 0.01. The 5d condition has to shed 0.692, so at the
        # short scales it *cannot* regulate without leaving and returning: the
        # clock resets to zero on any gap, which restores the full rate. That
        # makes withdrawal instrumental rather than merely a response to
        # overshoot, and it should show up as a termination hazard that rises
        # with time in contact instead of the flat one the deck reports.
        self.social_satiation_decay_scale = config.get(
            "social_satiation_decay_scale", None
        )
        # How fast that clock unwinds while apart, as its own time constant R:
        # every gap step multiplies it by exp(-1/R). None - the default, and
        # what the 2026-08-12 K sweep ran - means it resets to zero on any gap.
        #
        # That reset is what the K sweep actually measured. contact_duration
        # returning to zero restores the undecayed rate for the price of two
        # movement costs (~0.02 against ~0.12/step of regulation reward), so the
        # policies stepped off the partner cell and back: 71.5% of 5d gaps were
        # exactly one step at K=25 and 82.2% at K=100, against 4.3% flat, median
        # gap 49 steps -> 1. The k_s*K bout budget the arms were chosen against
        # has a two-step workaround, so nothing was withdrawing.
        #
        # With R a one-step gap buys back only 1 - exp(-1/R) of the clock: 63%
        # at R = 1, 18% at R = 5, 4% at R = 25. Leaving has to last about as
        # long as the contact did before it pays, which is the cost the budget
        # argument assumed all along. R -> 0 is the instantaneous reset, so this
        # is a continuous extension of the old behaviour rather than a new rule.
        #
        # Deliberately NOT observable. The clock is a deterministic function of
        # the contact and gap durations the agent already sees, so a recurrent
        # policy can carry it; adding an observation key would change the
        # observation space and cost the comparison against the R = None arms
        # already trained at this k_s and K.
        self.social_satiation_recovery_scale = config.get(
            "social_satiation_recovery_scale", None
        )
        if (
            self.social_satiation_recovery_scale is not None
            and self.social_satiation_recovery_scale <= 0
        ):
            raise ValueError(
                "social_satiation_recovery_scale is a time constant in steps "
                f"and must be > 0, got {self.social_satiation_recovery_scale!r}."
                " Pass None for the instantaneous reset."
            )
        self._satiation_recovery_factor = (
            0.0
            if self.social_satiation_recovery_scale is None
            else float(np.exp(-1.0 / self.social_satiation_recovery_scale))
        )
        # Graded contact, from the 2026-07-08 JC deck. That design does not
        # treat social contact as binary: it reads the inter-agent distance and
        # sorts it into three zones - contact (<1 cm in an 8 cm field), near
        # (1-3 cm) and alone (>3 cm) - which satiate at -0.12, -0.04 and -0.03
        # per step. Approach is therefore rewarded continuously rather than
        # only on arrival.
        #
        # None, the default, is the binary environment every run so far used:
        # you satiate on the partner's cell and nowhere else. Set a radius (in
        # cells of Manhattan distance, since that is what this grid measures
        # and what get_distance_to_partner returns) and the band from 1 to that
        # radius satiates at social_near_satiation_scale times the contact
        # rate; the shipped scale is the deck's 0.04/0.12.
        #
        # It matters most with two movers. Binary co-occupancy makes rendezvous
        # an all-or-nothing event that two simultaneously moving agents can miss
        # by one cell forever, which is why the TwoDynamic subclass needs a swap
        # rule at all; a near field removes the discontinuity instead of
        # patching it.
        #
        # The known risk, and why this is an arm rather than a default: nothing
        # stops a pair from parking at distance 1 and regulating in the near
        # field without ever registering a contact bout. Every hazard panel is
        # built on those bouts. So the zone changes the need update ONLY - it
        # does not touch is_in_contact, the bout bookkeeping or the contact and
        # gap clocks, and a near-field step is still a gap step. Whether the
        # agents then abandon contact entirely is an empirical question the arm
        # is there to answer.
        self.social_near_field_radius = config.get("social_near_field_radius", None)
        self.social_near_satiation_scale = config.get(
            "social_near_satiation_scale", 1.0 / 3.0
        )
        if (
            self.social_near_field_radius is not None
            and self.social_near_field_radius < 1
        ):
            raise ValueError(
                "social_near_field_radius is a distance in cells and must be "
                f">= 1, got {self.social_near_field_radius!r}. Pass None to "
                "disable the near field and satiate on contact only."
            )
        if (
            self.social_satiation_decay_scale is not None
            and self.social_satiation_decay_scale <= 0
        ):
            raise ValueError(
                "social_satiation_decay_scale is a time constant in steps and "
                f"must be > 0, got {self.social_satiation_decay_scale!r}. Pass "
                "None for the flat satiation rate."
            )
        # Social need after zero isolation, and how many environment steps one
        # "day" of prior isolation corresponds to. Together with the build rate
        # these determine the initial need for every condition - there is no
        # separate isolation -> need table to keep in sync.
        self.baseline_social_need = config.get("baseline_social_need", 0.10)
        self.isolation_steps_per_day = config.get("isolation_steps_per_day", 200)

        self.social_error_weight = config.get("social_error_weight", 1.0)
        # The raw error reduction per step is ~1e-3, which is invisible next to
        # a movement cost. Scale it up so both terms are on the same order.
        self.homeostatic_reward_scale = config.get("homeostatic_reward_scale", 20.0)
        # Grid equivalent of a continuous movement cost: charged for any action
        # other than "stay", so hovering is cheaper than pacing.
        self.movement_cost = config.get("movement_cost", 0.01)

        # How each episode picks its isolation condition.
        #
        #   "random" - random.choice over ISOLATION_CONDITIONS. The shipped
        #     behaviour and the default, so every run before 2026-08-10
        #     reproduces exactly.
        #   "cycle"  - deterministic round robin 0/1/3/5. Same marginal
        #     distribution, but a training batch of 13 episodes then holds
        #     3-4 of each condition instead of a multinomial draw that can
        #     leave a condition out entirely. Pure variance reduction: it
        #     costs nothing and changes no rate.
        #
        # The four conditions have very different return profiles (initial
        # need 0.200 / 0.464 / 0.759 / 0.892), so an unbalanced batch tilts
        # the gradient toward whichever conditions it happened to draw.
        self.isolation_schedule = config.get("isolation_schedule", "random")
        if self.isolation_schedule not in ("random", "cycle"):
            raise ValueError(
                f"isolation_schedule must be 'random' or 'cycle', "
                f"got {self.isolation_schedule!r}"
            )
        # Survives reset() on purpose - the cycle runs across episodes.
        self._isolation_cycle_index = 0

        self.observation_space = Dict(
            {
                # Absolute positions, as Discrete like the cooperative task.
                "self0": Discrete(self.height),
                "self1": Discrete(self.width),
                "otheragent0": Discrete(self.height),
                "otheragent1": Discrete(self.width),
                # Relative position is signed, so it has to be Box - this is
                # what the cooperative task's "- 4" offset was working around.
                "rel0": Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
                "rel1": Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
                "distance": Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
                "in_contact": Discrete(2),
                # Internal state: the agent cannot regulate what it cannot see.
                "social_need": Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
                "social_set_point": Box(
                    low=0.0, high=1.0, shape=(1,), dtype=np.float32
                ),
                "contact_duration": Box(
                    low=0.0, high=1.0, shape=(1,), dtype=np.float32
                ),
                "gap_duration": Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
            }
        )
        # 0=up, 1=right, 2=down, 3=left, 4 = nothing
        self.action_space = Discrete(5)

        # Reset env.
        self.reset()
        # That constructor reset consumed the first slot of the cycle. Rewind
        # it, so the first episode an agent actually trains on is condition 0
        # and episode i is always ISOLATION_CONDITIONS[i % 4]. No effect under
        # the default "random" schedule.
        self._isolation_cycle_index = 0

    # ------------------------------------------------------------------ #
    # reset                                                              #
    # ------------------------------------------------------------------ #

    def reset(self):
        """Returns initial observation of next(!) episode."""
        # The partner is placed once and never touched again.
        self.reset_partner_position()

        if self.randomize:
            # Start anywhere except on top of the partner, so that
            # latency-to-first-contact is never trivially zero.
            self.agent1_pos = self._random_cell()
            while self.agent1_pos == self.agent2_pos:
                self.agent1_pos = self._random_cell()

        self.reset_homeostatic_state()

        # Accumulated reward in this episode.
        self.agent1_R = 0.0
        # The partner never earns anything - it takes no actions.
        self.agent2_R = 0.0

        # Counters for events that only exist in the cooperative task. They are
        # always zero here and carry no meaning; they exist so the shared
        # evaluation scripts (eval_ablation.py, evaluate_save_activation.py)
        # run against this environment instead of raising AttributeError.
        self.sync_poke = 0
        self.miss = 0
        self.ncorrect = 0
        self.nmiss1 = 0
        self.nmiss2 = 0

        # Episode metrics.
        self.total_contact_steps = 0
        self.contact_bout_lengths = []
        self.gap_lengths = []
        self.first_contact_step = None
        self.distance_history = []
        self.social_need_history = []
        self.contact_history = []

        # How many timesteps have we done in this episode.
        self.timesteps = 0
        self.events = {"agent1": set(), "agent2": set()}

        # generate roll out videos
        self.agent1_icon = "assets/agent1.png"
        self.agent2_icon = "assets/agent2.png"
        self.image_list = []
        self.grid_size = (self.width, self.height)
        # Return the initial observation in the new episode.
        return self._get_obs()

    def _random_cell(self):
        return [
            random.randint(0, self.height - 1),
            random.randint(0, self.width - 1),
        ]

    def reset_partner_position(self):
        self.agent2_pos = list(self.partner_pos)

    @property
    def social_build_rate(self):
        """The pre-split single rate, for callers that predate the split.

        Returning it silently when the two rates differ would let a stale call
        site pick one arbitrarily and report a number for dynamics that are not
        running - so it raises instead. Anything that trips this needs to say
        which of the two rates it means.
        """
        if self.social_build_rate_isolation != self.social_build_rate_reunion:
            raise AttributeError(
                "social_build_rate is ambiguous once the rates are split: "
                f"isolation={self.social_build_rate_isolation}, "
                f"reunion={self.social_build_rate_reunion}. Ask for "
                "social_build_rate_isolation or social_build_rate_reunion."
            )
        return self.social_build_rate_reunion

    def accumulate_social_need(self, need, rate=None):
        """One step of being alone.

        Growth is proportional to the remaining headroom, so need approaches
        its ceiling asymptotically rather than rising linearly into a clip.
        This is the discrete form of dN/dt = k(N_max - N), whose solution is a
        saturating exponential - so the plateau at long isolation is a
        consequence of the update rule, not a separate assumption.

        The rate is an explicit argument rather than an attribute read so that
        both call sites have to name which one they mean: the pre-episode
        isolation period and the in-episode gaps share this rule but no longer
        share a rate. Defaulting to the reunion rate is safe because the only
        caller that wants the isolation rate, simulate_isolation, passes it.
        """
        if rate is None:
            rate = self.social_build_rate_reunion
        return need + rate * (self.social_need_max - need)

    def simulate_isolation(self, isolation_duration):
        """Run the prior isolation period rather than looking up its effect.

        Uses exactly the same per-step rule that governs social need during the
        episode, so there is still no second specification of the dynamics that
        could drift out of agreement with the first.

        What it does not share any more is the rate. Until the kb_var branch one
        number did both jobs, which was right while both described one physical
        process - need accumulating in an animal that is alone, whether that
        hour falls before the reunion test or during it. The slide-44 sweep
        breaks that premise: it asks whether a steeper in-episode drive produces
        more re-initiation *holding deprivation fixed*. Fused, every arm would
        also start from a different need (1d would open at 0.71 rather than
        0.464 at k_b = 0.004) and any change in h_g would be unattributable.

        So this uses social_build_rate_isolation, which is protocol and is never
        swept, and the gap branch of update_homeostatic_state uses
        social_build_rate_reunion, which is the independent variable.
        """
        need = self.baseline_social_need
        for _ in range(int(isolation_duration * self.isolation_steps_per_day)):
            need = self.accumulate_social_need(
                need, rate=self.social_build_rate_isolation
            )
        return float(np.clip(need, self.social_need_min, self.social_need_max))

    def get_initial_need(self, isolation_duration):
        """Single point of truth for isolation -> initial social need."""
        return self.simulate_isolation(isolation_duration)

    def reset_homeostatic_state(self):
        if self.isolation_schedule == "cycle":
            self.isolation_duration = ISOLATION_CONDITIONS[
                self._isolation_cycle_index % len(ISOLATION_CONDITIONS)
            ]
            self._isolation_cycle_index += 1
        else:
            self.isolation_duration = random.choice(ISOLATION_CONDITIONS)
        self.initial_social_need = self.get_initial_need(self.isolation_duration)

        self.social_need = float(self.initial_social_need)
        self.contact_duration = 0
        self.gap_duration = 0
        # Separate from contact_duration because it is allowed to survive a
        # gap - see __init__ on the recovery scale.
        self.satiation_clock = 0.0
        self.is_in_contact = False

    # ------------------------------------------------------------------ #
    # step                                                               #
    # ------------------------------------------------------------------ #

    def step(self, action: dict):
        """
        Returns (next observation, rewards, dones, infos) after having taken the given actions.

        Only action["agent1"] is used. action["agent2"] is accepted and ignored:
        the partner is stationary by construction, not by policy.
        """
        # increase our time steps counter by 1.
        self.timesteps += 1
        # An episode is "done" when we reach the time step limit.
        is_done = self.timesteps >= self.timestep_limit

        old_error = self.calculate_homeostatic_error()

        a1 = action["agent1"]
        events1 = self._move(self.agent1_pos, a1)
        # The partner does not move. Re-assert its position so that no future
        # change elsewhere can let it drift.
        self.reset_partner_position()

        self.update_homeostatic_state()
        new_error = self.calculate_homeostatic_error()

        r1 = self.calculate_reward(old_error, new_error, a1)
        self.agent1_R += r1

        self.record_step_metrics()
        if is_done:
            self.finalize_episode_metrics()

        obs = self._get_obs()

        rewards = {
            "agent1": r1,
            "agent2": 0.0,
        }
        dones = {
            "agent1": is_done,
            "agent2": is_done,
            # special `__all__` key indicates that the episode is done for all agents.
            "__all__": is_done,
        }
        self.events = {
            "agent1": events1,
            "agent2": set(),
        }
        info = self.build_info()

        return obs, rewards, dones, info

    def _move(self, coords, action):
        """
        Moves the agent from `coords` (row/col) using the given action
        (0=up, 1=right, 2=down, 3=left, 4=nothing) and returns a resulting
        events set: "contact" when standing on the partner's cell,
        "no_action" when choosing to stay put.

        Unlike the cooperative task there is no midline: the moving agent has
        access to the whole arena, otherwise it could never reach the partner.
        """
        # Change the row: 0=up (-1), 2=down (+1)
        coords[0] += -1 if action == 0 else 1 if action == 2 else 0
        # Change the column: 1=right (+1), 3=left (-1)
        coords[1] += 1 if action == 1 else -1 if action == 3 else 0

        # check walls.
        if coords[0] < 0:
            coords[0] = 0
        elif coords[0] >= self.height:
            coords[0] = self.height - 1
        if coords[1] < 0:
            coords[1] = 0
        elif coords[1] >= self.width:
            coords[1] = self.width - 1

        # contact with the social partner
        if coords == self.agent2_pos:
            return {"contact"}

        # no action
        if action == 4:
            return {"no_action"}

        return set()

    # ------------------------------------------------------------------ #
    # homeostasis                                                        #
    # ------------------------------------------------------------------ #

    def get_distance_to_partner(self):
        """Manhattan distance: with 4-directional movement this is exactly the
        number of steps needed to reach the partner."""
        return float(
            abs(self.agent1_pos[0] - self.agent2_pos[0])
            + abs(self.agent1_pos[1] - self.agent2_pos[1])
        )

    def detect_contact(self):
        """Contact is exact cell co-occupancy - the same test the cooperative
        task uses for the nose poke and the water port."""
        return self.agent1_pos == self.agent2_pos

    def effective_satiation_rate(self):
        """k_s for the contact step about to be taken.

        Driven by satiation_clock, not contact_duration. The two are the same
        number under the default reset (recovery scale None), and differ once
        the clock is allowed to unwind gradually: then it still holds most of
        its value one step after the agent leaves, which is what stops a
        one-step gap from buying back the full rate.

        Read before the clock is advanced, so the first step of a bout from a
        cold clock satiates at the full rate (l = 0) and the decay always
        describes time *already* served.

        Note for anyone combining this with the near field: that branch calls
        this method too, and its "contact_duration is zero here by
        construction" premise does not survive a recovering clock - with R set,
        a near-field step pays the decayed fraction. The two features have
        never been on together; decide it deliberately before they are.
        """
        if self.social_satiation_decay_scale is None:
            return self.social_satiation_rate
        return float(
            self.social_satiation_rate
            * np.exp(-self.satiation_clock / self.social_satiation_decay_scale)
        )

    def in_near_field(self):
        """Inside the graded approach band, but not in contact.

        Off unless social_near_field_radius is set - see __init__ for the zone
        design and for why it deliberately has no say in what counts as a
        contact bout.
        """
        if self.social_near_field_radius is None:
            return False
        distance = self.get_distance_to_partner()
        return 0 < distance <= self.social_near_field_radius

    def update_homeostatic_state(self):
        was_in_contact = self.is_in_contact
        self.is_in_contact = self.detect_contact()

        if self.is_in_contact:
            self.social_need -= self.effective_satiation_rate()

            if not was_in_contact and self.gap_duration > 0:
                self.gap_lengths.append(self.gap_duration)
            if self.first_contact_step is None:
                self.first_contact_step = self.timesteps

            self.contact_duration += 1
            self.satiation_clock += 1.0
            self.gap_duration = 0
            self.total_contact_steps += 1

        else:
            if self.in_near_field():
                # Partial satiation from proximity alone. contact_duration is
                # zero here by construction, so the decay scale never applies
                # and the near band always pays the undecayed fraction: the
                # near field is about distance, not about time served.
                self.social_need -= (
                    self.effective_satiation_rate() * self.social_near_satiation_scale
                )
            else:
                # Same rule as the simulated isolation period before the
                # episode, but the reunion rate: this is k_b, the swept
                # quantity.
                self.social_need = self.accumulate_social_need(
                    self.social_need, rate=self.social_build_rate_reunion
                )

            # Either way this is a gap. A near-field step is not a contact bout
            # and must not be counted as one, or the hazard panels stop
            # measuring what they measure everywhere else.
            if was_in_contact and self.contact_duration > 0:
                self.contact_bout_lengths.append(self.contact_duration)

            self.gap_duration += 1
            self.contact_duration = 0
            # The factor is 0.0 under the default, which reproduces the reset
            # exactly; otherwise the clock keeps exp(-1/R) of itself per step
            # apart, so a brief step off the cell restores almost nothing.
            self.satiation_clock *= self._satiation_recovery_factor

        self.social_need = float(
            np.clip(self.social_need, self.social_need_min, self.social_need_max)
        )

    def calculate_homeostatic_error(self):
        social_error = (self.social_need - self.social_set_point) ** 2

        return float(self.social_error_weight * social_error)

    def calculate_reward(self, old_error, new_error, action):
        """Reward the reduction of homeostatic error, minus a movement cost.

        There is deliberately no unconditional contact bonus: once the social
        need sits at its set point, staying in contact earns nothing, and past
        it contact becomes actively costly. That overshoot is the only force
        driving the agent to leave now that the opposing solitude need is gone.

        It bites because satiation is a flat decrement rather than a decay
        toward the set point, so the need does not asymptote at 0.2 - it keeps
        falling through it. Below the set point each further contact step widens
        the squared error again: at need 0.10 the step costs
        20 * ((n - 0.2)^2 - (n - 0.21)^2) = 0.042, four times the movement cost.

        The one gap is the floor. Clipped at social_need_min the need stops
        moving, the error stops changing, and contact is free again - STAY costs
        nothing. So the pressure to leave is real but finite, and it vanishes in
        the regime the agent reaches by over-staying. Whether that is enough on
        its own is what the social-need-solo branch measures.
        """
        regulation_reward = self.homeostatic_reward_scale * (old_error - new_error)
        movement_cost = 0.0 if action == 4 else self.movement_cost

        return float(regulation_reward - movement_cost)

    # ------------------------------------------------------------------ #
    # observation                                                        #
    # ------------------------------------------------------------------ #

    def normalize_duration(self, duration):
        return np.array(
            [min(duration / self.timestep_limit, 1.0)], dtype=np.float32
        )

    def build_moving_agent_observation(self):
        rel0 = (self.agent2_pos[0] - self.agent1_pos[0]) / self.height
        rel1 = (self.agent2_pos[1] - self.agent1_pos[1]) / self.width
        distance = self.get_distance_to_partner() / (self.height + self.width)

        return {
            "self0": int(self.agent1_pos[0]),
            "self1": int(self.agent1_pos[1]),
            "otheragent0": int(self.agent2_pos[0]),
            "otheragent1": int(self.agent2_pos[1]),
            "rel0": np.array([rel0], dtype=np.float32),
            "rel1": np.array([rel1], dtype=np.float32),
            "distance": np.array([distance], dtype=np.float32),
            "in_contact": int(self.is_in_contact),
            "social_need": np.array([self.social_need], dtype=np.float32),
            "social_set_point": np.array([self.social_set_point], dtype=np.float32),
            "contact_duration": self.normalize_duration(self.contact_duration),
            "gap_duration": self.normalize_duration(self.gap_duration),
        }

    def _partner_observation(self):
        """A constant zero observation for the stationary partner.

        The partner is never trained and its action is discarded, but it has to
        stay in the observation dict for the evaluation scripts.
        """
        return {
            "self0": 0,
            "self1": 0,
            "otheragent0": 0,
            "otheragent1": 0,
            "rel0": np.zeros(1, dtype=np.float32),
            "rel1": np.zeros(1, dtype=np.float32),
            "distance": np.zeros(1, dtype=np.float32),
            "in_contact": 0,
            "social_need": np.zeros(1, dtype=np.float32),
            "social_set_point": np.zeros(1, dtype=np.float32),
            "contact_duration": np.zeros(1, dtype=np.float32),
            "gap_duration": np.zeros(1, dtype=np.float32),
        }

    def _get_obs(self):
        return {
            "agent1": self.build_moving_agent_observation(),
            "agent2": self._partner_observation(),
        }

    # ------------------------------------------------------------------ #
    # metrics                                                            #
    # ------------------------------------------------------------------ #

    def record_step_metrics(self):
        self.distance_history.append(self.get_distance_to_partner())
        self.social_need_history.append(self.social_need)
        self.contact_history.append(int(self.is_in_contact))

    def finalize_episode_metrics(self):
        """Close an open contact bout so a bout that runs to the end of the
        episode is still counted."""
        if self.is_in_contact and self.contact_duration > 0:
            self.contact_bout_lengths.append(self.contact_duration)
            self.contact_duration = 0

    def latency_to_first_contact(self):
        """Steps until the partner was first reached. Defaults to the episode
        length when contact never happened - 0 would read as instant contact."""
        if self.first_contact_step is None:
            return self.timestep_limit
        return self.first_contact_step

    def build_info(self):
        """Per-step info. Scalars only - the step-by-step histories stay on the
        env (env.social_need_history etc.) for the evaluation scripts to read,
        the same way they already read env.agent1_pos."""
        metrics = {
            "isolation_duration": self.isolation_duration,
            "initial_social_need": self.initial_social_need,
            "total_contact_duration": self.total_contact_steps,
            "contact_bout_count": len(self.contact_bout_lengths),
            "mean_contact_bout_duration": (
                float(np.mean(self.contact_bout_lengths))
                if self.contact_bout_lengths
                else 0.0
            ),
            "latency_to_first_contact": self.latency_to_first_contact(),
            "mean_partner_distance": (
                float(np.mean(self.distance_history)) if self.distance_history else 0.0
            ),
            "final_social_need": self.social_need,
            # Mean of N over the episode, not of the endpoints: initial and
            # final need say where a trajectory started and stopped, and two
            # policies with the same endpoints can sit at very different
            # distances from the set point in between. This is the one that
            # moves with how well the need is regulated throughout.
            "mean_social_need": (
                float(np.mean(self.social_need_history))
                if self.social_need_history
                else float(self.social_need)
            ),
        }
        return {"agent1": metrics, "agent2": {}}

    # ------------------------------------------------------------------ #
    # rendering                                                          #
    # ------------------------------------------------------------------ #

    def render(self, mode=None):
        print("_" * (self.width + 2))
        for r in range(self.height):
            print("|", end="")
            for c in range(self.width):
                if self.agent1_pos == [r, c] and self.agent2_pos == [r, c]:
                    print("X", end="")
                elif self.agent1_pos == [r, c]:
                    print("1", end="")
                elif self.agent2_pos == [r, c]:
                    print("2", end="")
                else:
                    print(" ", end="")
            print("|")
        print("‾" * (self.width + 2))
        print(f"{'!Contact!' if self.is_in_contact else ''}")
        print(f"isolation={self.isolation_duration}d")
        print("social  ={: .3f} (set {: .2f})".format(self.social_need, self.social_set_point))
        print("R1={: .1f}".format(self.agent1_R))
        print()

    def render_image(self):
        # Set up the image size and grid parameters
        image_size = (414, 414)
        increment = 25
        grid_size = (self.width, self.height)
        # Extra room at the bottom for the two need bars.
        text_area = 110

        # Create a blank white image
        image = Image.new(
            "RGB", (image_size[0] + 50, image_size[1] + text_area), "white"
        )
        draw = ImageDraw.Draw(image)

        # Calculate cell size
        cell_size = (image_size[0] // grid_size[0], image_size[1] // grid_size[1])

        # Draw grid
        for i in range(grid_size[0] + 1):
            draw.line(
                [
                    (i * cell_size[0] + increment, 0),
                    (i * cell_size[0] + increment, image_size[1]),
                ],
                fill="black",
            )

        for j in range(grid_size[1] + 1):
            draw.line(
                [
                    (0 + increment, j * cell_size[1]),
                    (image_size[0] + increment, j * cell_size[1]),
                ],
                fill="black",
            )

        # Single shared arena - no midline, unlike the cooperative task.
        draw.rectangle(
            (increment, 0, image_size[0] + increment, image_size[1]),
            outline="black",
            width=2,
        )

        # Highlight the partner's cell when the agent is in contact with it.
        if self.is_in_contact:
            self.highlight_cell(draw, self.agent2_pos, cell_size, increment, "red")

        font = load_font(20)

        # Draw the stationary partner first, then the moving agent on top.
        self.draw_symbol(image, self.agent2_icon, self.agent2_pos, cell_size, increment)
        self.draw_symbol(image, self.agent1_icon, self.agent1_pos, cell_size, increment)

        text_y_position = image_size[1] + 8
        draw.text(
            (increment, text_y_position),
            f"isolation {self.isolation_duration}d   t={self.timesteps}",
            font=font,
            fill="black",
        )
        self.draw_event_text(
            draw, self.events["agent1"], (250, text_y_position), font, "red"
        )

        self.draw_need_bar(
            draw,
            "social",
            self.social_need,
            self.social_set_point,
            (increment, text_y_position + 30),
            font,
            "crimson",
        )

        # Display the updated image
        self.image_list.append(image)

    def highlight_cell(self, draw, position, cell_size, increment, color):
        top_left = (position[1] * cell_size[0] + increment, position[0] * cell_size[1])
        bottom_right = (top_left[0] + cell_size[0], top_left[1] + cell_size[1])
        draw.rectangle([top_left, bottom_right], outline=color, width=4)

    def draw_need_bar(self, draw, label, value, set_point, position, font, color):
        """Horizontal bar for one homeostatic variable, with a tick marking the
        set point so it is obvious when the need is satisfied."""
        bar_x = position[0] + 90
        bar_width = 220
        bar_height = 16

        draw.text(position, label, font=font, fill="black")
        draw.rectangle(
            [bar_x, position[1], bar_x + bar_width, position[1] + bar_height],
            outline="black",
            width=1,
        )
        filled = int(bar_width * float(np.clip(value, 0.0, 1.0)))
        if filled > 0:
            draw.rectangle(
                [bar_x, position[1], bar_x + filled, position[1] + bar_height],
                fill=color,
            )
        tick_x = bar_x + int(bar_width * float(np.clip(set_point, 0.0, 1.0)))
        draw.line(
            [(tick_x, position[1] - 3), (tick_x, position[1] + bar_height + 3)],
            fill="black",
            width=2,
        )
        draw.text(
            (bar_x + bar_width + 10, position[1]),
            "{:.2f}".format(value),
            font=font,
            fill="black",
        )

    def draw_symbol(self, image, symbol, position, cell_size, increment):
        # Calculate the center of the cell
        center_x = (position[1] + 0.5) * cell_size[0] + increment
        center_y = (position[0] + 0.5) * cell_size[1]

        icon = Image.open(symbol).convert("RGBA")
        icon_size = (
            int(cell_size[0] * 0.8),
            int(cell_size[1] * 0.8),
        )
        icon.thumbnail(icon_size, Image.LANCZOS)
        top_left_x = int(center_x - icon.width / 2)
        top_left_y = int(center_y - icon.height / 2)
        image.paste(icon, (top_left_x, top_left_y), icon)

    def draw_event_text(self, draw, events, position, font, color):
        text = "!Contact!" if "contact" in events else ""
        draw.text(position, text, font=font, fill=color)


class SocialHomeostasisTwoDynamic_fullobs(SocialHomeostasis_fullobs):
    """Both agents move, and both carry the social need.

    The static-partner environment above asks what a deprived animal does when
    the social target cannot move. Every rate sweep so far - k_s (slide 40),
    k_b,reunion (slide 44), K (slide 57) - was run against that target, so the
    contact fraction each arm settles at is entirely agent1's achievement: it
    approaches, it satiates, it leaves, and the partner's cell is a fixed
    resource that is always exactly where it was left. This class re-runs those
    sweeps against a partner that is itself a regulating agent.

    What changes, concretely:

      * agent2's action is executed rather than discarded, from the same action
        space, and both moves resolve from the pre-step positions so neither
        agent gets to react to the other within a step.
      * agent2 carries its own social need, its own error and its own reward,
        under identical rates. Contact satiates both.
      * agent2 sees a real observation (its own position as "self", agent1 as
        "otheragent", its own need), not the constant zero vector the static
        partner was handed to keep the evaluation scripts running.
      * both agents map to policy1 (see current_config_xy), so there is one
        network playing both roles. Any asymmetry in what they do is emergent,
        not architectural.

    Both agents draw the SAME isolation duration each episode. That is the
    protocol, not a simplification: in the reunion assay both animals sit out
    the isolation period, so "5 days deprived" describes the dyad. It has a
    consequence worth stating plainly - with equal initial need, equal rates
    and a contact history that is necessarily shared, the two needs are equal
    at every step, N1(t) = N2(t). The two-agent version does not introduce
    conflicting drives; it introduces a partner that has to be met halfway and
    that leaves when it is sated, which is when the other one is sated too.
    Drawing a separate duration per agent would break that tie, and would also
    break the per-condition grouping every hazard panel is built on, so it is
    deliberately not done here.

    So the hypotheses this environment can address are about approach and
    termination, not about need conflict:

      * initiation should get cheaper - two agents closing a gap halve the
        expected approach time, so the initiation hazard h_g should rise and
        latency-to-first-contact should fall relative to the static partner at
        matched rates.
      * termination should get sharper - a bout ends when EITHER agent steps
        off, so with both satiating on the same clock the hazard h_c should
        concentrate near the point where the shared need crosses the set point
        rather than spreading over the tail of one agent's decision.

    Reading the metrics across the two conditions. RLlib's
    episode_reward_mean sums the rewards of every agent in the episode, and
    this condition has two earning agents where the static one has one - so it
    roughly doubles on switching conditions and is NOT comparable across them.
    The same applies to SocialCallbacks' episode_reward_<d>d, which is built
    from episode.total_reward. Compare policy_reward_mean instead, or halve.
    Everything else the callbacks emit is read off agent1's info dict and is
    per-agent or per-episode already: contact duration, bout count, latency and
    partner distance all mean exactly what they meant before.

    Contact and the swap problem. Contact is still exact cell co-occupancy,
    but once both agents move a new case appears that cannot arise against a
    static partner: two agents one cell apart, each stepping into the other's
    cell, exchange positions without ever sharing one. Physically they meet -
    they cannot pass through each other in an arena - so a swap counts as
    contact by default (contact_on_swap). Without it a symmetric pair sharing
    one network can oscillate through each other indefinitely and never
    register a bout. The rule is a strict generalization: agent2 never moves in
    the static environment, so no swap is possible there and nothing about the
    existing runs is affected.
    """

    def __init__(self, config=None):
        config = config or {}
        # Read before super().__init__, which ends by calling self.reset().
        self.contact_on_swap = config.get("contact_on_swap", True)
        # No swap has happened before the first step; reset() re-clears it.
        self._swapped_this_step = False
        super().__init__(config)

    # ------------------------------------------------------------------ #
    # reset                                                              #
    # ------------------------------------------------------------------ #

    def reset(self):
        """As the parent, except agent2 is placed like an agent, not a fixture.

        Both agents start at random distinct cells. The parent pinned the
        partner to the arena centre and randomized only agent1, which under two
        movers would hand agent2 a systematically shorter distance to every
        other cell.
        """
        obs = super().reset()

        if self.randomize:
            # Distinct cells, so latency-to-first-contact is never zero and the
            # dyad has to actually close a gap.
            self.agent2_pos = self._random_cell()
            while self.agent2_pos == self.agent1_pos:
                self.agent2_pos = self._random_cell()

        self._swapped_this_step = False
        self.social_need_history_2 = []
        # Recomputed after the repositioning above, so the first observation
        # reports the distance the agents actually start at.
        return self._get_obs()

    def reset_partner_position(self):
        """Deliberately a no-op: agent2's position is now a policy output.

        The parent calls this from reset() and from step() to guarantee the
        partner cannot drift. Here drifting is the point, so any inherited
        caller must not be able to teleport agent2 back to the arena centre.
        """
        return

    def reset_homeostatic_state(self):
        """Both agents start the episode at the same need - see the class
        docstring on why the isolation duration describes the dyad."""
        super().reset_homeostatic_state()
        self.social_need_2 = float(self.initial_social_need)

    # ------------------------------------------------------------------ #
    # step                                                               #
    # ------------------------------------------------------------------ #

    def step(self, action: dict):
        """Both actions are executed, and both agents are rewarded.

        Moves resolve simultaneously: each agent's destination is computed from
        the positions held at the start of the step, so neither can condition
        its move on where the other went. Doing it sequentially would give
        whichever agent moved second a one-step information advantage and break
        the symmetry the shared policy assumes.
        """
        self.timesteps += 1
        is_done = self.timesteps >= self.timestep_limit

        old_error1 = self.calculate_homeostatic_error()
        old_error2 = self.error_for_need(self.social_need_2)

        a1 = action["agent1"]
        a2 = action["agent2"]

        prev1 = list(self.agent1_pos)
        prev2 = list(self.agent2_pos)

        self.agent1_pos = self.destination(prev1, a1)
        self.agent2_pos = self.destination(prev2, a2)

        # They crossed through each other: adjacent, and each ended on the
        # cell the other started from. See the class docstring.
        self._swapped_this_step = (
            self.agent1_pos == prev2 and self.agent2_pos == prev1
        )

        self.update_homeostatic_state()

        new_error1 = self.calculate_homeostatic_error()
        new_error2 = self.error_for_need(self.social_need_2)

        r1 = self.calculate_reward(old_error1, new_error1, a1)
        r2 = self.calculate_reward(old_error2, new_error2, a2)
        self.agent1_R += r1
        self.agent2_R += r2

        self.record_step_metrics()
        if is_done:
            self.finalize_episode_metrics()

        obs = self._get_obs()

        rewards = {"agent1": r1, "agent2": r2}
        dones = {"agent1": is_done, "agent2": is_done, "__all__": is_done}
        self.events = {
            "agent1": self.step_events(a1),
            "agent2": self.step_events(a2),
        }
        info = self.build_info()

        return obs, rewards, dones, info

    def destination(self, coords, action):
        """Where `action` takes an agent standing at `coords`, walls included.

        Split out of the parent's _move because that method both moves the
        agent and reports contact against agent2_pos - a test that is
        meaningless for agent2 itself (it would always be standing on its own
        cell) and premature for agent1 (agent2 has not moved yet). Movement and
        contact are therefore separated here: this returns a position, and
        contact is decided once, jointly, after both agents have moved.
        """
        row, col = coords[0], coords[1]
        row += -1 if action == 0 else 1 if action == 2 else 0
        col += 1 if action == 1 else -1 if action == 3 else 0

        row = min(max(row, 0), self.height - 1)
        col = min(max(col, 0), self.width - 1)
        return [row, col]

    def step_events(self, action):
        """The parent's event vocabulary, decided after both agents moved."""
        if self.is_in_contact:
            return {"contact"}
        if action == 4:
            return {"no_action"}
        return set()

    # ------------------------------------------------------------------ #
    # homeostasis                                                        #
    # ------------------------------------------------------------------ #

    def detect_contact(self):
        """Co-occupancy, or a swap if contact_on_swap is set."""
        if self.agent1_pos == self.agent2_pos:
            return True
        return bool(self.contact_on_swap and self._swapped_this_step)

    def update_homeostatic_state(self):
        """agent1 and the shared contact clocks via the parent; agent2 by the
        same rule, at the same rates, on its own need.

        The satiation rate is read before delegating because the parent
        increments contact_duration, and under a decaying k_s that increment is
        exactly what changes the rate - agent2 must satiate at the rate for the
        step being taken, not the next one.
        """
        rate = self.effective_satiation_rate()
        in_contact = self.detect_contact()
        # Distance is symmetric, so the zone is a property of the dyad: there
        # is no arrangement in which one of them is in the near field and the
        # other is not.
        near = self.in_near_field()

        super().update_homeostatic_state()

        if in_contact:
            self.social_need_2 -= rate
        elif near:
            self.social_need_2 -= rate * self.social_near_satiation_scale
        else:
            self.social_need_2 = self.accumulate_social_need(
                self.social_need_2, rate=self.social_build_rate_reunion
            )
        self.social_need_2 = float(
            np.clip(self.social_need_2, self.social_need_min, self.social_need_max)
        )

    def error_for_need(self, need):
        """The parent's error, for whichever agent's need is passed."""
        return float(self.social_error_weight * (need - self.social_set_point) ** 2)

    def calculate_homeostatic_error(self):
        return self.error_for_need(self.social_need)

    # ------------------------------------------------------------------ #
    # observation                                                        #
    # ------------------------------------------------------------------ #

    def build_agent_observation(self, self_pos, other_pos, need):
        """One agent's egocentric view. The contact clocks are shared, because
        contact is a joint state: there is no bout that one of them is in and
        the other is not."""
        rel0 = (other_pos[0] - self_pos[0]) / self.height
        rel1 = (other_pos[1] - self_pos[1]) / self.width
        distance = (
            abs(self_pos[0] - other_pos[0]) + abs(self_pos[1] - other_pos[1])
        ) / (self.height + self.width)

        return {
            "self0": int(self_pos[0]),
            "self1": int(self_pos[1]),
            "otheragent0": int(other_pos[0]),
            "otheragent1": int(other_pos[1]),
            "rel0": np.array([rel0], dtype=np.float32),
            "rel1": np.array([rel1], dtype=np.float32),
            "distance": np.array([distance], dtype=np.float32),
            "in_contact": int(self.is_in_contact),
            "social_need": np.array([need], dtype=np.float32),
            "social_set_point": np.array([self.social_set_point], dtype=np.float32),
            "contact_duration": self.normalize_duration(self.contact_duration),
            "gap_duration": self.normalize_duration(self.gap_duration),
        }

    def build_moving_agent_observation(self):
        """agent1's observation, unchanged in content from the parent's."""
        return self.build_agent_observation(
            self.agent1_pos, self.agent2_pos, self.social_need
        )

    def _partner_observation(self):
        """agent2's real observation. The parent returned a zero vector here
        because the partner was never trained; now it is the other half of the
        dyad and needs to see the arena to move in it."""
        return self.build_agent_observation(
            self.agent2_pos, self.agent1_pos, self.social_need_2
        )

    # ------------------------------------------------------------------ #
    # metrics                                                            #
    # ------------------------------------------------------------------ #

    def record_step_metrics(self):
        super().record_step_metrics()
        self.social_need_history_2.append(self.social_need_2)

    def build_info(self):
        """agent1's info keeps the parent's keys exactly, so SocialCallbacks
        and every panel script read this environment unchanged. agent2 reports
        the same episode-level quantities against its own final need."""
        info = super().build_info()
        agent2_metrics = dict(info["agent1"])
        agent2_metrics["final_social_need"] = self.social_need_2
        agent2_metrics["mean_social_need"] = (
            float(np.mean(self.social_need_history_2))
            if self.social_need_history_2
            else float(self.social_need_2)
        )
        info["agent2"] = agent2_metrics
        return info

    def render(self, mode=None):
        super().render()
        print("social2 ={: .3f} (set {: .2f})".format(
            self.social_need_2, self.social_set_point))
        print("R2={: .1f}".format(self.agent2_R))
        print()
