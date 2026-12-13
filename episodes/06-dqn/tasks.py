"""Выпуск 6: во что играем, за что даём баллы и как меряем победы. Сети здесь нет.

Карт две:
    SMALL — карта 6×6 из выпуска 5, враг стоит. Верные цены ходов известны точно: на ней проверяем код.
    BIG   — настоящая карта 01: шесть врагов, ездят и стреляют.
Баллы и вход у них одинаковые, поэтому проверка на маленькой карте проверяет тот же самый код.
"""

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from distances import sheet
from neurotanks.env import CHANNELS
from neurotanks.game import Event, Game, GameConfig, load_level

EPISODES = Path(__file__).parent.parent
sys.path.append(str(EPISODES / "03-clone"))
sys.path.append(str(EPISODES / "05-qlearning"))
from data import EGO_SIZE, observe  # noqa: E402
from small_map import CONFIG as STILL_ENEMY  # noqa: E402

SHAPE = (len(CHANNELS), EGO_SIZE, EGO_SIZE)  # вход сети: 22 листа 31×31, мой танк всегда в центре
BUTTONS = 6


@dataclass(frozen=True)
class Points:
    """Почему такие — docs/06-dqn-scout.md. За ход ничего: спешить заставляет скидка (Settings.future)."""
    enemy: float = 1.0
    win: float = 5.0
    lose: float = -5.0


@dataclass(frozen=True)
class Task:
    level: str
    config: GameConfig = field(default_factory=GameConfig)
    points: Points = Points()
    distances: bool = False     # дать сети 23-й лист, distances.py

    def new_game(self, seed: int) -> Game:
        return Game(load_level(self.level), self.config, seed=seed)

    def move(self, game: Game, button: int) -> float:
        """Нажать кнопку и получить баллы за этот ход."""
        events, _ = game.step(button)
        at_end = {"win": self.points.win, "lose": self.points.lose}.get(game.outcome, 0.0)
        return self.points.enemy * events.count(Event.ENEMY_KILLED) + at_end


SMALL = Task("small", STILL_ENEMY)
BIG = Task("01")
BIG_DISTANCES = Task("01", distances=True)


def view(game: Game, distances: bool = False) -> np.ndarray:
    """Что видит сеть: вход «от первого лица» из выпуска 3, нули и единицы. С distances — ещё один лист, с числами."""
    sheets = observe(game, ego=True).reshape(SHAPE).astype(np.uint8)
    return np.concatenate([sheets, sheet(game, EGO_SIZE)[None]]) if distances else sheets


def how_ended(game: Game) -> str:
    if game.outcome == "lose":
        return "база разбита" if not game.base_alive else "танк погиб"
    return {"win": "победа", "timeout": "время вышло"}[game.outcome]


@dataclass
class Exam:
    """Итог проверки: сколько партий чем кончилось."""
    ends: Counter
    kills: float   # сбито врагов за партию в среднем
    moves: float   # ходов за партию в среднем

    @property
    def wins(self) -> float:
        return self.ends["победа"] / self.ends.total()

    def __str__(self) -> str:
        ends = ", ".join(f"{e} {self.ends[e] / self.ends.total():.1%}"
                         for e in ("победа", "танк погиб", "база разбита", "время вышло"))
        return f"{ends}; сбито {self.kills:.2f}; ходов {self.moves:.0f}"


def exam(choose: Callable[[np.ndarray], np.ndarray], task: Task, seeds: range, together: int = 64) -> Exam:
    """Сыграть по одной партии на каждый seed. choose: пачка входов → номера кнопок.

    Партии идут пачкой (сети так дешевле). Считаем все до конца: если остановиться раньше, в итог попали бы
    только короткие партии, а это чаще поражения.
    """
    ends, kills, moves = Counter(), 0, 0
    waiting = iter(seeds)
    games = [task.new_game(s) for _, s in zip(range(together), waiting)]
    while games:
        buttons = choose(np.stack([view(g, task.distances) for g in games]))
        for game, button in zip(games, buttons.tolist()):
            events, _ = game.step(button)
            kills += events.count(Event.ENEMY_KILLED)
            if game.done:
                ends[how_ended(game)] += 1
                moves += game.tick
        games = [g for g in games if not g.done]
        games += [task.new_game(s) for _, s in zip(range(together - len(games)), waiting)]
    return Exam(ends, kills / len(seeds), moves / len(seeds))
