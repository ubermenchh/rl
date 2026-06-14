from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from tinker import ModelInput


@dataclass
class StopCondition:
    """
    When the model should stop generating.
    - On new-line char
    - After 10 tokens
    """
    stop_strings: list[str] = field(default_factory=lambda: ["\n"])
    max_tokens: int = 10

@dataclass
class StepResult:
    """Result from a single environment step."""
    reward: float
    episode_done: bool
    next_observation: ModelInput
    next_stop_condition: StopCondition
    metrics: dict = field(default_factory=dict)
    logs: dict = field(default_factory=dict)

class Game2048:
    def __init__(self):
        self.board = np.zeros((4, 4), dtype=np.int32)
        self.score = 0
        self._spawn_tile()
        self._spawn_tile()

    def _spawn_tile(self) -> bool:
        empty = list(zip(*np.where(self.board == 0)))
        if not empty:
            return False
        r, c = empty[np.random.randint(len(empty))]
        self.board[r, c] = 2 if np.random.random() < 0.9 else 4
        return True

    def _slide_row_left(self, row: np.ndarray) -> tuple[np.ndarray, int]:
        non_zero = row[row != 0]
        score_delta = 0
        merged = []
        skip = False

        for i, val in enumerate(non_zero):
            if skip:
                skip = False
                continue
            if i + 1 < len(non_zero) and non_zero[i + 1] == val:
                merged.append(val * 2)
                score_delta += val * 2
                skip = True
            else:
                merged.append(val)

        result = np.zeros(4, dtype=np.int32)
        result[:len(merged)] = merged
        return result, score_delta

    def max_tile(self) -> int:
        return int(self.board.max())

    def move(self, direction: int) -> tuple[bool, int]:
        original = self.board.copy()
        score_delta = 0

        rotations = {0: 1, 1: 3, 2: 0, 3: 2}
        self.board = np.rot90(self.board, rotations[direction])

        for i in range(4):
            self.board[i], delta = self._slide_row_left(self.board[i])
            score_delta += delta

        self.board= np.rot90(self.board, -rotations[direction])

        if np.array_equal(original, self.board):
            return False, 0
        
        self.score += score_delta
        self._spawn_tile()
        return True, score_delta

    def is_game_over(self) -> bool:
        if 0 in self.board:
            return False

        for i in range(4):
            for j in range(4):
                val = self.board[i, j]
                if j + 1 < 4 and self.board[i, j + 1] == val:
                    return False
                if i + 1 < 4 and self.board[i + 1, j] == val:
                    return False
        
        return True

    def render(self) -> str:
        # Few-shot examples showing ONLY single-word outputs
        prompt = """2048 Game. Respond with exactly one word: up, down, left, or right.
    
    Board:
    +------+------+------+------+
    |    2 |      |      |      |
    +------+------+------+------+
    |      |    4 |      |      |
    +------+------+------+------+
    |      |      |      |      |
    +------+------+------+------+
    |      |      |      |    2 |
    +------+------+------+------+
    Move: left
    
    Board:
    +------+------+------+------+
    |    2 |    4 |      |      |
    +------+------+------+------+
    |      |      |      |      |
    +------+------+------+------+
    |      |      |    8 |      |
    +------+------+------+------+
    |      |      |      |      |
    +------+------+------+------+
    Move: up
    
    Board:
    """
        # Now add the actual current board
        lines = [prompt]
        lines.append("+------+------+------+------+")
        for row in self.board:
            cells = []
            for val in row:
                if val == 0:
                    cells.append("      ")
                else:
                    cells.append(f"{val:>5} ")
            lines.append("|" + "|".join(cells) + "|")
            lines.append("+------+------+------+------+")
        lines.append("Move:")  # Model completes with just "left", "right", etc.
        return "\n".join(lines)

class Game2048Env:
    """RL Environment for 2048"""
    VALID_MOVES = {"up": 0, "down": 1, "left": 2, "right": 3}

    def __init__(self, tokenizer, seed: int | None = None):
        self.tokenizer = tokenizer
        self.game = Game2048()
        self.steps = 0
        self.max_steps = 50 # to prevent infinite steps

        if seed is not None:
            np.random.seed(seed)

    async def initial_observation(self) -> tuple[ModelInput, StopCondition]:
        """Return initial board state as tokens"""
        text = self.game.render()
        tokens = self.tokenizer.encode(text, add_special_tokens=True)
        observation = ModelInput.from_ints(tokens=tokens)
        stop_condition = StopCondition(stop_strings=["\n"], max_tokens=10)
        return observation, stop_condition

    async def step(self, action: list[int]) -> StepResult:
        self.steps += 1

        action_text = self.tokenizer.decode(action).strip().lower()

        reward = 0.0
        metrics = {}
        logs = {"raw_action": action_text}

        if action_text in self.VALID_MOVES:
            direction = self.VALID_MOVES[action_text]
            valid, score_delta = self.game.move(direction)

            if valid:
                reward = score_delta / 100.0
                logs["move"] = action_text
                logs["score_delta"] = score_delta
            else:
                reward = -0.1
                logs["move"] = f"{action_text} (no effect)"
        else:
            reward = -0.5
            logs["move"] = f"invalid: {action_text}"

        episode_done = self.game.is_game_over() or self.steps >= self.max_steps
    
        max_tile = self.game.max_tile()
        if max_tile >= 2048:
            reward += 10.0
        elif max_tile >= 1024:
            reward += 3.0
        elif max_tile >= 512:
            reward += 1.0
    
        metrics["max_tile"] = max_tile
        metrics["score"] = self.game.score
        metrics["steps"] = self.steps
    
        text = self.game.render()
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        next_observation = ModelInput.from_ints(tokens=tokens)
    
        return StepResult(
            reward=reward,
            episode_done=episode_done,
            next_observation=next_observation,
            next_stop_condition=StopCondition(stop_strings=["\n"], max_tokens=10),
            metrics=metrics,
            logs=logs,
        )

class Game2048EnvBuilder:
    def __init__(self, tokenizer, group_size: int=4):
        self.tokenizer = tokenizer
        self.group_size = group_size
        self._seed = np.random.randint(0, 2**31)

    async def make_envs(self) -> list[Game2048Env]:
        envs = []
        for _ in range(self.group_size):
            envs.append(Game2048Env(self.tokenizer, seed=self._seed))
        return envs

    def logging_tags(self) -> list[str]:
        return ["2048"]

class Game2048Dataset:
    def __init__(self, tokenizer, batch_size: int = 8, group_size: int = 4):
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.group_size = group_size
    
    def get_batch(self, index: int) -> list[Game2048EnvBuilder]:
        return [
            Game2048EnvBuilder(self.tokenizer, self.group_size)
            for _ in range(self.batch_size)
        ]
    
    def __len__(self) -> int:
        return 10_000_000
