"""Выпуск 6, раздел «подсказка на входе»: лист с расстояниями до ближайшего врага. Считает Дейкстра, не сеть.

    uv run --group rl python episodes/06-dqn/distances.py     → показать лист в начале партии

Число в клетке — на сколько ходов от неё ближе к врагу, чем от моего танка:
    +3 — ближе на три хода, −3 — дальше на три, 0 — так же (или сюда не попасть: сталь, вода, край карты).
Поэтому куда ехать, видно прямо вокруг танка: туда, где плюс. А в клетке врага стоит весь путь до него.
Кирпич стоит 4 хода, как у бота на if/else. Пуль и засад расстояние не знает.

Понятный вариант — slow_distances. В учёбе лист нужен на каждом ходу, поэтому там работает fast_distances.c; что ответы
одинаковые, проверяет tests/test_dqn.py. Нужен gcc, библиотека собирается сама в out/.
"""

from __future__ import annotations

import ctypes as C
import os
import subprocess
from heapq import heappop, heappush
from pathlib import Path

import numpy as np

from neurotanks.game import Game, Tile

BRICK_COST = 4
SAME = 128            # вход храним байтами, без минуса: 128 — это ноль, 131 — это +3
COST = {Tile.EMPTY: 1, Tile.FOREST: 1, Tile.ICE: 1, Tile.BRICK: BRICK_COST}
PRICE = [COST.get(Tile(t), 0) for t in range(len(Tile))]      # 0 — не проехать
PRICES = np.array(PRICE, np.uint8)
SOURCE = Path(__file__).with_name("fast_distances.c")
LIBRARY = SOURCE.parent / "out" / "fast_distances.so"


def slow_distances(game: Game) -> np.ndarray:
    """[высота, ширина] — цена пути из каждой клетки до ближайшего врага. −1 — пути нет."""
    h, w = game.tiles.shape
    price = [PRICE[t] for t in game.tiles.ravel().tolist()]
    bx, by = game.level.base
    price[by * w + bx] = 0
    # Идём от врагов назад: шаг из соседа в клетку стоит столько, сколько въезд в неё.
    best, queue = [-1] * (h * w), [(0, e.y * w + e.x) for e in game.enemies]
    queue.sort()
    while queue:
        cost, cell = heappop(queue)
        if best[cell] >= 0:
            continue
        best[cell] = cost
        ahead, x = cost + price[cell], cell % w
        for other, inside in ((cell - w, cell >= w), (cell + w, cell < (h - 1) * w), (cell - 1, x), (cell + 1, x < w - 1)):
            if inside and price[other] and best[other] < 0:
                heappush(queue, (ahead, other))
    return np.array(best).reshape(h, w)


def library() -> C.CDLL:
    if not LIBRARY.exists() or LIBRARY.stat().st_mtime < SOURCE.stat().st_mtime:
        LIBRARY.parent.mkdir(exist_ok=True)
        fresh = LIBRARY.with_suffix(f".{os.getpid()}.so")     # несколько обучений могут собирать сразу
        subprocess.run(["gcc", "-O2", "-Wall", "-shared", "-fPIC", "-o", fresh, SOURCE], check=True)
        fresh.replace(LIBRARY)
    lib = C.CDLL(str(LIBRARY))
    lib.distances.argtypes = [C.c_int, C.c_int, C.c_char_p, C.c_int, C.POINTER(C.c_int32), C.c_void_p]
    lib.distances.restype = None
    return lib


LIB = library()


def distances(game: Game) -> np.ndarray:
    """То же, что slow_distances, на C."""
    h, w = game.tiles.shape
    if h * w > 1024:
        raise ValueError("карта больше, чем рассчитано в fast_distances.c")
    price = PRICES[game.tiles]
    price[game.level.base[1], game.level.base[0]] = 0
    best, enemies = np.empty((h, w), np.int32), [e.y * w + e.x for e in game.enemies]
    LIB.distances(h, w, price.tobytes(), len(enemies), (C.c_int32 * len(enemies))(*enemies), best.ctypes.data)
    return best


def sheet(game: Game, size: int) -> np.ndarray:
    """Лист size×size «от первого лица», байты: SAME + на сколько ближе."""
    big = np.full((size, size), SAME, np.uint8)
    far, me = distances(game), game.player
    if far[me.y, me.x] >= 0:
        closer = np.where(far >= 0, far[me.y, me.x] - far, 0).clip(-SAME, SAME - 1)
        y, x = size // 2 - me.y, size // 2 - me.x
        big[y:y + far.shape[0], x:x + far.shape[1]] = closer + SAME
    return big


if __name__ == "__main__":
    from tasks import BIG

    game = BIG.new_game(0)
    for _ in range(12):
        game.step(0)
    print(game.render_text())
    print("\n".join(" ".join(f"{v:>3}" if v >= 0 else "  ·" for v in row) for row in distances(game).tolist()))
