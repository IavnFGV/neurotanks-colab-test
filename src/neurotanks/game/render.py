"""Отрисовка кадра в массив пикселей (numpy, без pygame).

Один рисовальщик на всё: окно для игры руками (крупные клетки), GIF и кадры
64×64 для world model (клетка 4 px). Графика своя, рисуется примитивами.
"""

from __future__ import annotations

import numpy as np

from .core import Direction, Game, Tank
from .level import Tile

Color = tuple[int, int, int]

BACKGROUND: Color = (24, 26, 31)
TILE_COLORS: dict[Tile, Color] = {
    Tile.BRICK: (178, 84, 46),
    Tile.STEEL: (150, 160, 172),
    Tile.WATER: (40, 100, 175),
    Tile.FOREST: (44, 112, 52),
    Tile.ICE: (196, 226, 238),
}
MORTAR: Color = (110, 50, 28)
STEEL_SHINE: Color = (205, 212, 222)
BASE: Color = (232, 184, 32)
BASE_DEAD: Color = (90, 90, 90)
PLAYER: Color = (80, 196, 110)
ENEMY: Color = (214, 70, 70)
BARREL: Color = (235, 235, 225)
BULLET: Color = (255, 250, 210)


def render_frame(game: Game, cell: int = 4) -> np.ndarray:
    """Кадр игры: массив uint8 [H*cell, W*cell, 3] (RGB)."""
    h, w = game.level.height, game.level.width
    frame = np.empty((h * cell, w * cell, 3), dtype=np.uint8)
    frame[:] = BACKGROUND

    for y in range(h):
        for x in range(w):
            tile = Tile(game.tiles[y, x])
            if tile != Tile.EMPTY:
                _draw_tile(frame, x, y, cell, tile)

    bx, by = game.level.base
    _draw_base(frame, bx, by, cell, game.base_alive)

    for enemy in game.enemies:
        _draw_tank(frame, enemy, cell, ENEMY)
    if game.player.alive:
        _draw_tank(frame, game.player, cell, PLAYER)

    for b in game.bullets:
        size = max(1, cell // 4)
        cx, cy = b.x * cell + cell // 2, b.y * cell + cell // 2
        _fill(frame, cx - size // 2, cy - size // 2, size, size, BULLET)
    return frame


def _fill(frame: np.ndarray, x: int, y: int, w: int, h: int, color: Color) -> None:
    frame[y:y + h, x:x + w] = color


def _draw_tile(frame: np.ndarray, x: int, y: int, cell: int, tile: Tile) -> None:
    px, py = x * cell, y * cell
    _fill(frame, px, py, cell, cell, TILE_COLORS[tile])
    if cell < 8:
        return  # на маленьких кадрах — только цвет
    line = max(1, cell // 16)
    if tile == Tile.BRICK:
        # Кладка: горизонтальный шов посередине и вертикальные со смещением.
        _fill(frame, px, py + cell // 2 - line // 2, cell, line, MORTAR)
        _fill(frame, px + cell // 2, py, line, cell // 2, MORTAR)
        _fill(frame, px + cell // 4, py + cell // 2, line, cell // 2, MORTAR)
        _fill(frame, px + 3 * cell // 4, py + cell // 2, line, cell // 2, MORTAR)
    elif tile == Tile.STEEL:
        m = cell // 4
        _fill(frame, px + m, py + m, cell - 2 * m, cell - 2 * m, STEEL_SHINE)
    elif tile == Tile.FOREST:
        # Шахматные «кроны» потемнее.
        q = cell // 4
        for i in range(4):
            for j in range(4):
                if (i + j) % 2 == 0:
                    _fill(frame, px + i * q, py + j * q, q, q, (30, 82, 38))


def _draw_base(frame: np.ndarray, x: int, y: int, cell: int, alive: bool) -> None:
    px, py = x * cell, y * cell
    color = BASE if alive else BASE_DEAD
    # Ромб: в каждой строке заливаем полосу, ширина которой растёт к середине.
    for row in range(cell):
        half = min(row, cell - 1 - row) + 1
        start = cell // 2 - half
        _fill(frame, px + max(0, start), py + row, min(cell, 2 * half), 1, color)


def _draw_tank(frame: np.ndarray, tank: Tank, cell: int, color: Color) -> None:
    px, py = tank.x * cell, tank.y * cell
    m = cell // 8
    _fill(frame, px + m, py + m, cell - 2 * m, cell - 2 * m, color)
    # Ствол: от центра к краю клетки в сторону взгляда.
    bw = max(1, cell // 5)
    c = cell // 2
    half = bw // 2
    if tank.dir == Direction.UP:
        _fill(frame, px + c - half, py, bw, c, BARREL)
    elif tank.dir == Direction.DOWN:
        _fill(frame, px + c - half, py + c, bw, cell - c, BARREL)
    elif tank.dir == Direction.LEFT:
        _fill(frame, px, py + c - half, c, bw, BARREL)
    else:
        _fill(frame, px + c, py + c - half, cell - c, bw, BARREL)
