"""Обёртка игры под gymnasium — стандартную «розетку» для обучения.

Ядро игры (`Game`) ничего не знает про награды и наблюдения. Здесь, снаружи,
мы решаем две вещи:
- что видит агент (наблюдение) — `obs_mode`;
- за что он получает очки (награда) — `RewardConfig`.

Обоснование — docs/DESIGN.md, раздел 10.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .game import Direction, Event, Game, GameConfig, Tile, load_level
from .game.render import render_frame

# Каналы наблюдения "grid": по слою 16×16 на каждый вид объекта.
# Танки и пули разложены по направлениям: по одной точке «здесь танк/пуля»
# не понять, куда он выстрелит и куда она летит.
CHANNELS = (
    "brick", "steel", "water", "forest", "ice",
    "base",
    "player_up", "player_down", "player_left", "player_right",
    "enemy_up", "enemy_down", "enemy_left", "enemy_right",
    "player_bullet_up", "player_bullet_down", "player_bullet_left", "player_bullet_right",
    "enemy_bullet_up", "enemy_bullet_down", "enemy_bullet_left", "enemy_bullet_right",
)
_CH = {name: i for i, name in enumerate(CHANNELS)}
_TILE_CHANNEL = {
    Tile.BRICK: _CH["brick"], Tile.STEEL: _CH["steel"], Tile.WATER: _CH["water"],
    Tile.FOREST: _CH["forest"], Tile.ICE: _CH["ice"],
}
_DIR_SUFFIX = {Direction.UP: "up", Direction.DOWN: "down",
               Direction.LEFT: "left", Direction.RIGHT: "right"}


@dataclass(frozen=True)
class RewardConfig:
    """Сколько очков за каждое событие. Награда — сумма за тик."""
    events: dict[Event, float] = field(default_factory=lambda: {
        Event.ENEMY_KILLED: 1.0,
        Event.PLAYER_KILLED: -1.0,
        Event.BASE_DESTROYED: -1.0,
    })
    per_step: float = 0.0  # добавка за каждый тик (минус — «не тяни время»)

    def __call__(self, events: list[Event]) -> float:
        return self.per_step + sum(self.events.get(e, 0.0) for e in events)


class TanksEnv(gym.Env):
    """Танчики как среда gymnasium.

    obs_mode:
      "grid"   — float32 [22, H, W], нули и единицы по каналам `CHANNELS`;
      "pixels" — uint8 [H*cell, W*cell, 3], та же картинка, что `render_frame`
                 (по умолчанию 64×64).
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        level: str = "01",
        obs_mode: str = "grid",
        reward: RewardConfig | None = None,
        game_config: GameConfig | None = None,
        cell: int = 4,
        render_mode: str | None = None,
    ):
        if obs_mode not in ("grid", "pixels"):
            raise ValueError(f"неизвестный obs_mode: {obs_mode!r}")
        self.game = Game(load_level(level), game_config)
        self.obs_mode = obs_mode
        self.reward_fn = reward or RewardConfig()
        self.cell = cell
        self.render_mode = render_mode

        h, w = self.game.level.height, self.game.level.width
        self.action_space = spaces.Discrete(6)
        if obs_mode == "grid":
            self.observation_space = spaces.Box(0.0, 1.0, (len(CHANNELS), h, w), np.float32)
        else:
            self.observation_space = spaces.Box(0, 255, (h * cell, w * cell, 3), np.uint8)

    # ---------------------------------------------------------------- API

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        # Свой seed для игры берём из генератора gymnasium: тот же seed → та же партия.
        self.game.reset(seed=int(self.np_random.integers(2**31)))
        return self._obs(), self._info([])

    def step(self, action):
        events, done = self.game.step(int(action))
        reward = self.reward_fn(events)
        terminated = done and self.game.outcome in ("win", "lose")
        truncated = done and self.game.outcome == "timeout"
        return self._obs(), reward, terminated, truncated, self._info(events)

    def render(self):
        if self.render_mode == "rgb_array":
            return render_frame(self.game, self.cell)
        return None

    # ---------------------------------------------------------- наблюдения

    def _obs(self) -> np.ndarray:
        if self.obs_mode == "pixels":
            return render_frame(self.game, self.cell)
        return grid_observation(self.game)

    def _info(self, events: list[Event]) -> dict[str, Any]:
        # События отдаём как есть: по ним можно пересчитать награду по другим правилам.
        return {"events": events, "tick": self.game.tick, "outcome": self.game.outcome}


def grid_observation(game: Game) -> np.ndarray:
    """Состояние игры как стопка слоёв 16×16 (см. `CHANNELS`)."""
    h, w = game.level.height, game.level.width
    obs = np.zeros((len(CHANNELS), h, w), dtype=np.float32)

    for tile, ch in _TILE_CHANNEL.items():
        obs[ch][game.tiles == tile] = 1.0
    if game.base_alive:
        bx, by = game.level.base
        obs[_CH["base"], by, bx] = 1.0

    if game.player.alive:
        p = game.player
        obs[_CH[f"player_{_DIR_SUFFIX[p.dir]}"], p.y, p.x] = 1.0
    for e in game.enemies:
        obs[_CH[f"enemy_{_DIR_SUFFIX[e.dir]}"], e.y, e.x] = 1.0
    for b in game.bullets:
        owner = "player" if b.owner.is_player else "enemy"
        obs[_CH[f"{owner}_bullet_{_DIR_SUFFIX[b.dir]}"], b.y, b.x] = 1.0
    return obs
