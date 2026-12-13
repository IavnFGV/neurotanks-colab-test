"""Выпуск 3, шаг 3.1: данные для сети, которая играет целиком.

Из каждой партии автора — пары «что было на поле перед нажатием → какую кнопку нажал».
Партии и разбиение 20/5 — те же, что в выпусках 1–2 и в затравке, чтобы сравнивать честно.

Это обвязка (не ядро): ядро выпуска — сеть автора (шаг 3.3).

    uv run python episodes/03-clone/data.py            # сводка по данным
    uv run python episodes/03-clone/data.py --ego      # то же «от первого лица»

В коде:
    from data import load_split, ACTIONS
    X_train, y_train, X_test, y_test = load_split()          # всё поле
    X_train, y_train, X_test, y_test = load_split(ego=True)  # игрок в центре (опыт 3.6)
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from neurotanks.env import CHANNELS, grid_observation
from neurotanks.game import Game
from neurotanks.record import HUMAN_DIR, Recording, replay

HERE = Path(__file__).parent
DATASET = HERE.parent / "01-neuron" / "dataset_v1.txt"  # закреплённый список: 25 партий, правила v1
ACTIONS = ["стоять", "вверх", "вниз", "влево", "вправо", "огонь"]  # номер кнопки = номер в списке
EGO_SIZE = 31  # «от первого лица»: окно 31×31, игрок в центре видит любой угол карты 16×16


def observe(game: Game, ego: bool = False) -> np.ndarray:
    """Что видит сеть — одна строка чисел 0/1.

    ego=False: всё поле, 22 слоя 16×16 = 5632 числа (слои — `CHANNELS`: кирпич, сталь, …,
               мой танк смотрит вверх, …, вражеская пуля летит вправо).
    ego=True:  то же поле, сдвинутое так, что игрок всегда в центре окна 31×31; за краем карты —
               сталь. Тогда «враг прямо надо мной» — всегда одни и те же входы, где бы я ни стоял.
    """
    g = grid_observation(game)
    if not ego:
        return g.ravel()
    c = EGO_SIZE // 2
    big = np.zeros((g.shape[0], EGO_SIZE, EGO_SIZE), np.float32)
    big[CHANNELS.index("steel")] = 1.0
    ox, oy = c - game.player.x, c - game.player.y
    big[:, oy:oy + g.shape[1], ox:ox + g.shape[2]] = g
    return big.ravel()


def dataset(recs: list[Recording], ego: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Все тики партий: X — [примеров, чисел], y — [примеров] номера кнопок 0…5."""
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for rec in recs:
        for _, action, _ in replay(rec, before_step=lambda g: xs.append(observe(g, ego))):
            ys.append(int(action))
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.int64)


def split_recordings() -> tuple[list[Recording], list[Recording]]:
    """Те же 20/5 партий, что в выпусках 1–2 и в затравке (тот же порядок перемешивания)."""
    names = DATASET.read_text(encoding="utf-8").split()
    recs = [Recording.load(HUMAN_DIR / n) for n in names]
    order = np.random.default_rng(0).permutation(len(recs))
    return [recs[i] for i in order[5:]], [recs[i] for i in order[:5]]


def load_split(ego: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """X_train, y_train, X_test, y_test. Проверка — на целых партиях, которых сеть не видела."""
    train, test = split_recordings()
    return (*dataset(train, ego), *dataset(test, ego))


def main() -> None:
    ego = "--ego" in sys.argv
    t0 = time.time()
    train, test = split_recordings()
    print(f"[1/2] партии: {len(train)} на обучение, {len(test)} на проверку — переигрываю…", flush=True)
    X_train, y_train, _, y_test = load_split(ego)
    print(f"[2/2] готово за {time.time() - t0:.1f} с\n")

    view = f"«от первого лица», {len(CHANNELS)} слоя {EGO_SIZE}×{EGO_SIZE}" if ego else \
        f"всё поле, {len(CHANNELS)} слоя 16×16"
    print(f"Вход ({view}): {X_train.shape[1]} чисел на пример, все 0 или 1")
    print(f"Обучение: {len(y_train)} примеров   Проверка: {len(y_test)} примеров")
    print(f"Единиц в среднем на пример: {X_train.sum(1).mean():.0f} из {X_train.shape[1]} "
          f"({X_train.mean():.1%}) — поле почти пустое\n")

    print("Как часто автор жал каждую кнопку (обучение / проверка):")
    ctr, cte = Counter(y_train.tolist()), Counter(y_test.tolist())
    for k, name in enumerate(ACTIONS):
        a, b = ctr[k] / len(y_train), cte[k] / len(y_test)
        print(f"  {k} {name:<7} {a:5.1%}  {b:5.1%}  {'█' * round(a * 60)}")
    top = ctr.most_common(1)[0][0]
    print(f"\nПланка «без сети»: всегда жать «{ACTIONS[top]}» — угадывает {np.mean(y_test == top):.0%} "
          f"кнопок на проверке; наугад — {1 / len(ACTIONS):.0%}.")
    n = X_train.shape[1] * 32
    print(f"Масштаб: у каждого скрытого нейрона {X_train.shape[1]} весов — при 32 скрытых это "
          f"{n:_} весов на {len(y_train):_} примеров. Весов больше, чем примеров, — жди зубрёжки."
          .replace("_", " "))


if __name__ == "__main__":
    main()
