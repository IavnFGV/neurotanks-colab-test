"""Ядро игры без графики: тики, танки, пули, события.

Обоснование решений — в docs/DESIGN.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum

import numpy as np

from .level import TILE_TO_CHAR, Level, Pos, Tile


class Direction(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3

    @property
    def delta(self) -> Pos:
        return _DELTAS[self]


_DELTAS = {
    Direction.UP: (0, -1),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0),
    Direction.RIGHT: (1, 0),
}


class Action(IntEnum):
    NOOP = 0
    UP = 1
    DOWN = 2
    LEFT = 3
    RIGHT = 4
    FIRE = 5


ACTION_TO_DIR = {
    Action.UP: Direction.UP,
    Action.DOWN: Direction.DOWN,
    Action.LEFT: Direction.LEFT,
    Action.RIGHT: Direction.RIGHT,
}
DIR_TO_ACTION = {d: a for a, d in ACTION_TO_DIR.items()}


class Event(Enum):
    ENEMY_KILLED = "enemy_killed"        # игрок убил врага
    PLAYER_KILLED = "player_killed"
    BASE_DESTROYED = "base_destroyed"    # кем угодно, в т.ч. самим игроком
    BRICK_DESTROYED = "brick_destroyed"  # только пулей игрока
    SHOT_FIRED = "shot_fired"            # только игрок
    ENEMY_SPAWNED = "enemy_spawned"
    LEVEL_CLEARED = "level_cleared"


# Клетки, по которым может ездить танк. Лёд и лес пока ведут себя как пустота.
TANK_PASSABLE = frozenset({Tile.EMPTY, Tile.FOREST, Tile.ICE})


@dataclass(frozen=True)
class GameConfig:
    enemies_total: int = 6       # сколько врагов всего на уровень
    enemies_on_field: int = 3    # сколько одновременно
    spawn_interval: int = 10     # тиков между появлениями врагов
    bullet_speed: int = 2        # клеток за тик (подшагов с проверкой)
    max_steps: int = 1000        # таймаут партии
    enemy_turn_prob: float = 0.2
    enemy_fire_prob: float = 0.1
    # Версия правил (docs/DESIGN.md, «Версии правил»). Записи партий хранят свою версию
    # и проигрываются по своим правилам. Записи без пометки — версия 1.
    #   1 — пули двигаются по очереди и сразу бьют танки; встреча пуль проверяется после всех,
    #       поэтому пуля, только что вылетевшая из подбитого танка, может уцелеть (2026-11-28).
    #   2 — на каждом подшаге сначала двигаются все пули, потом встречные пули гасят друг
    #       друга, и только потом уцелевшие бьют танки и стены (2026-11-30).
    rules: int = 2
    # False — враг стоит на месте (стреляет ли он, решает enemy_fire_prob). Для маленькой карты
    # выпуска 5. В старых записях поля нет: открываются со значением по умолчанию, враги ездят.
    enemy_moves: bool = True


@dataclass
class Tank:
    x: int
    y: int
    dir: Direction
    is_player: bool
    alive: bool = True

    @property
    def pos(self) -> Pos:
        return (self.x, self.y)


@dataclass
class Bullet:
    x: int
    y: int
    dir: Direction
    owner: Tank
    alive: bool = True
    prev: Pos | None = None  # позиция до последнего подшага (для встречных пуль)

    @property
    def pos(self) -> Pos:
        return (self.x, self.y)


class Game:
    def __init__(self, level: Level, config: GameConfig | None = None, seed: int | None = None):
        self.level = level
        self.config = config or GameConfig()
        self.reset(seed)

    # ---------------------------------------------------------------- API

    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.tiles = self.level.tiles.copy()
        self.base_alive = True
        self.player = Tank(*self.level.player_spawn, Direction.UP, is_player=True)
        self.enemies: list[Tank] = []
        self.bullets: list[Bullet] = []
        self.spent_bullets: list[Bullet] = []  # погибшие за последний тик (только для отрисовки)
        self.enemies_to_spawn = self.config.enemies_total
        self.spawn_cooldown = 0
        self.tick = 0
        self.done = False
        self.outcome: str | None = None  # "win" | "lose" | "timeout"

    def step(self, action: Action | int) -> tuple[list[Event], bool]:
        if self.done:
            raise RuntimeError("партия окончена, вызовите reset()")
        action = Action(action)
        events: list[Event] = []

        # Порядок внутри тика фиксирован — это часть детерминизма.
        self._act(self.player, action, events)
        for enemy in self.enemies:
            self._act(enemy, self._enemy_policy(enemy), events)
        self._move_bullets(events)
        self.enemies = [e for e in self.enemies if e.alive]
        self._spawn_enemy(events)

        self.tick += 1
        self._check_done(events)
        return events, self.done

    def render_text(self) -> str:
        """Кадр в виде текста — для отладки, тестов и постов."""
        grid = [[TILE_TO_CHAR[Tile(t)] for t in row] for row in self.tiles]
        bx, by = self.level.base
        grid[by][bx] = "B" if self.base_alive else "x"
        for b in self.bullets:
            grid[b.y][b.x] = "*"
        for e in self.enemies:
            grid[e.y][e.x] = "E"
        if self.player.alive:
            grid[self.player.y][self.player.x] = "^v<>"[self.player.dir]
        return "\n".join("".join(row) for row in grid)

    # ---------------------------------------------------------- движение

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.level.width and 0 <= y < self.level.height

    def _tanks(self) -> list[Tank]:
        return [self.player, *self.enemies]

    def _tank_can_enter(self, x: int, y: int) -> bool:
        if not self._in_bounds(x, y):
            return False
        if Tile(self.tiles[y, x]) not in TANK_PASSABLE:
            return False
        if (x, y) == self.level.base:
            return False
        return not any(t.alive and t.pos == (x, y) for t in self._tanks())

    def _act(self, tank: Tank, action: Action, events: list[Event]) -> None:
        if not tank.alive or action == Action.NOOP:
            return
        if action == Action.FIRE:
            self._fire(tank, events)
            return
        # Направление: повернуться и, если свободно, сдвинуться на клетку.
        tank.dir = ACTION_TO_DIR[action]
        dx, dy = tank.dir.delta
        if self._tank_can_enter(tank.x + dx, tank.y + dy):
            tank.x += dx
            tank.y += dy

    def _fire(self, tank: Tank, events: list[Event]) -> None:
        if any(b.alive and b.owner is tank for b in self.bullets):
            return  # не больше одной своей пули на поле
        # Пуля появляется в клетке танка и улетает на этом же тике.
        self.bullets.append(Bullet(tank.x, tank.y, tank.dir, owner=tank))
        if tank.is_player:
            events.append(Event.SHOT_FIRED)

    # -------------------------------------------------------------- пули

    def _move_bullets(self, events: list[Event]) -> None:
        # Танк мог въехать в клетку, где висит пуля, — проверяем до полёта.
        for b in self.bullets:
            self._resolve_bullet(b, events)
        # Пуля летит подшагами по одной клетке и проверяется на каждом:
        # иначе она «перепрыгнет» танк (тот самый баг 2015 года).
        for _ in range(self.config.bullet_speed):
            if self.config.rules >= 2:
                # v2: сначала все пули сдвинулись, встречные погасили друг друга, потом попадания.
                for b in self.bullets:
                    if b.alive:
                        b.prev = b.pos
                        dx, dy = b.dir.delta
                        b.x += dx
                        b.y += dy
                self._bullets_vs_bullets()
                for b in self.bullets:
                    self._resolve_bullet(b, events)
                continue
            # v1: каждая пуля сразу бьёт, встреча пуль — после всех (см. GameConfig.rules).
            for b in self.bullets:
                if b.alive:
                    b.prev = b.pos
                    dx, dy = b.dir.delta
                    b.x += dx
                    b.y += dy
                    self._resolve_bullet(b, events)
            self._bullets_vs_bullets()
        # Пуля, выпущенная в упор, рождается и гибнет за один тик. Логике она уже
        # не нужна, а отрисовке нужна: иначе цель взрывается «без пули».
        self.spent_bullets = [b for b in self.bullets if not b.alive]
        self.bullets = [b for b in self.bullets if b.alive]

    def _resolve_bullet(self, b: Bullet, events: list[Event]) -> None:
        if not b.alive:
            return
        if not self._in_bounds(b.x, b.y):
            b.alive = False
            return
        by_player = b.owner.is_player
        tile = Tile(self.tiles[b.y, b.x])
        if tile == Tile.BRICK:
            self.tiles[b.y, b.x] = Tile.EMPTY
            b.alive = False
            if by_player:
                events.append(Event.BRICK_DESTROYED)
            return
        if tile == Tile.STEEL:
            b.alive = False
            return
        if b.pos == self.level.base and self.base_alive:
            self.base_alive = False
            b.alive = False
            events.append(Event.BASE_DESTROYED)
            return
        for t in self._tanks():
            if t.alive and t is not b.owner and t.pos == b.pos:
                b.alive = False
                if t.is_player != by_player:  # по своим урона нет
                    t.alive = False
                    events.append(Event.PLAYER_KILLED if t.is_player else Event.ENEMY_KILLED)
                return

    def _bullets_vs_bullets(self) -> None:
        alive = [b for b in self.bullets if b.alive]
        for i, a in enumerate(alive):
            for b in alive[i + 1:]:
                if a.owner.is_player == b.owner.is_player:
                    continue
                same_cell = a.pos == b.pos
                swapped = a.pos == b.prev and b.pos == a.prev
                if same_cell or swapped:
                    a.alive = b.alive = False

    # ------------------------------------------------------------- враги

    def _enemy_policy(self, tank: Tank) -> Action:
        """Случайный враг: едет прямо, иногда поворачивает, иногда стреляет."""
        if self.rng.random() < self.config.enemy_fire_prob:
            return Action.FIRE
        if not self.config.enemy_moves:
            return Action.NOOP
        dx, dy = tank.dir.delta
        blocked = not self._tank_can_enter(tank.x + dx, tank.y + dy)
        if blocked or self.rng.random() < self.config.enemy_turn_prob:
            return DIR_TO_ACTION[Direction(int(self.rng.integers(4)))]
        return DIR_TO_ACTION[tank.dir]

    def _spawn_enemy(self, events: list[Event]) -> None:
        if self.spawn_cooldown > 0:
            self.spawn_cooldown -= 1
            return
        if self.enemies_to_spawn == 0 or len(self.enemies) >= self.config.enemies_on_field:
            return
        free = [p for p in self.level.enemy_spawns if self._tank_can_enter(*p)]
        if not free:
            return
        x, y = free[int(self.rng.integers(len(free)))]
        self.enemies.append(Tank(x, y, Direction.DOWN, is_player=False))
        self.enemies_to_spawn -= 1
        self.spawn_cooldown = self.config.spawn_interval
        events.append(Event.ENEMY_SPAWNED)

    # -------------------------------------------------------- конец игры

    def _check_done(self, events: list[Event]) -> None:
        if not self.player.alive or not self.base_alive:
            self.outcome = "lose"
        elif self.enemies_to_spawn == 0 and not self.enemies:
            self.outcome = "win"
            events.append(Event.LEVEL_CLEARED)
        elif self.tick >= self.config.max_steps:
            self.outcome = "timeout"
        self.done = self.outcome is not None
