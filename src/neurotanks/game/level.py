"""Уровни: текстовый формат карты (из проекта 2015 года + база и точки спавна)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np

LEVELS_DIR = Path(__file__).parent / "levels"


class Tile(IntEnum):
    EMPTY = 0
    BRICK = 1
    STEEL = 2
    WATER = 3
    FOREST = 4
    ICE = 5


CHAR_TO_TILE = {
    ".": Tile.EMPTY,
    "#": Tile.BRICK,
    "@": Tile.STEEL,
    "~": Tile.WATER,
    "%": Tile.FOREST,
    "-": Tile.ICE,
}
TILE_TO_CHAR = {tile: char for char, tile in CHAR_TO_TILE.items()}

# Специальные символы: сами по себе — пустая клетка, но задают позиции.
BASE_CHAR = "B"
PLAYER_CHAR = "P"
ENEMY_SPAWN_CHAR = "E"

Pos = tuple[int, int]  # (x, y): x — столбец, y — строка (растёт вниз)


@dataclass(frozen=True)
class Level:
    name: str
    tiles: np.ndarray  # uint8 [H, W], значения Tile; индексация tiles[y, x]
    base: Pos
    player_spawn: Pos
    enemy_spawns: tuple[Pos, ...]

    @property
    def width(self) -> int:
        return self.tiles.shape[1]

    @property
    def height(self) -> int:
        return self.tiles.shape[0]


def parse_level(text: str, name: str = "") -> Level:
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("пустой уровень")
    width = len(lines[0])
    if any(len(line) != width for line in lines):
        raise ValueError("все строки уровня должны быть одной длины")

    tiles = np.zeros((len(lines), width), dtype=np.uint8)
    base: list[Pos] = []
    player: list[Pos] = []
    spawns: list[Pos] = []

    for y, line in enumerate(lines):
        for x, char in enumerate(line):
            if char in CHAR_TO_TILE:
                tiles[y, x] = CHAR_TO_TILE[char]
            elif char == BASE_CHAR:
                base.append((x, y))
            elif char == PLAYER_CHAR:
                player.append((x, y))
            elif char == ENEMY_SPAWN_CHAR:
                spawns.append((x, y))
            else:
                raise ValueError(f"неизвестный символ {char!r} в строке {y + 1}, столбце {x + 1}")

    if len(base) != 1:
        raise ValueError(f"на уровне должна быть ровно одна база '{BASE_CHAR}', найдено {len(base)}")
    if len(player) != 1:
        raise ValueError(f"на уровне должен быть ровно один старт игрока '{PLAYER_CHAR}', найдено {len(player)}")
    if not spawns:
        raise ValueError(f"на уровне нужна хотя бы одна точка появления врагов '{ENEMY_SPAWN_CHAR}'")

    return Level(name, tiles, base[0], player[0], tuple(spawns))


def load_level(name_or_path: str | Path) -> Level:
    """Загрузить уровень по имени из встроенной папки (`"01"`) или по пути к файлу."""
    path = Path(name_or_path)
    if not path.exists():
        path = LEVELS_DIR / f"{name_or_path}.txt"
    return parse_level(path.read_text(encoding="utf-8"), name=path.stem)
