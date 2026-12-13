"""Выпуск 6: на что уходит время обучения. Каждая часть отдельно, в миллисекундах на один ход игры.

    uv run --group rl python episodes/06-dqn/bench_parts.py        одно обучение на машине
    uv run --group rl python episodes/06-dqn/bench_parts.py 3      три сразу, как в Colab: ядер на всех не хватает

Пачка из памяти и поправка весов делаются раз в 16 ходов, поэтому их время делим на 16.
"""

from __future__ import annotations

import sys
import time
from copy import deepcopy
from multiprocessing import get_context

import numpy as np
import torch

from distances import distances, slow_distances
from dqn import DEVICE, Memory, correct, new_net, prices
from tasks import BIG, BIG_DISTANCES, view

TOGETHER, BATCH, ROWS = 16, 128, 20_000


def measure(number: int, start) -> dict[str, float]:
    torch.set_num_threads(1)
    rng, out = np.random.default_rng(number), {}
    games = []
    for seed in range(200):                                   # положения из середины партий
        game = BIG.new_game(seed)
        for _ in range(30):
            if not game.done:
                game.step(int(rng.integers(6)))
        if not game.done:
            games.append(game)
    ready = {}
    for name, task in (("", BIG), (", с листом", BIG_DISTANCES)):
        views = [view(g, task.distances) for g in games]
        memory = Memory(ROWS, task.distances)
        for i in range(ROWS):
            memory.add(views[i % len(views)], i % 6, 0.0, views[(i + 1) % len(views)], False)
        net = new_net("distances" if task.distances else "windows").to(DEVICE)
        ready[name] = (task, views, memory, net, deepcopy(net), torch.optim.Adam(net.parameters(), 1e-4))
    start.wait()

    def clock(name: str, work, repeat: int, moves: int = 1) -> None:
        work()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        begin = time.perf_counter()
        for _ in range(repeat):
            work()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        out[name] = 1000 * (time.perf_counter() - begin) / repeat / moves

    def steps() -> None:
        for g in games:
            if not g.done:
                g.step(0)

    for name, (task, views, memory, net, old, adam) in ready.items():
        clock("вход сети" + name, lambda: [view(g, task.distances) for g in games], 20, len(games))
        clock("запись в память" + name, lambda: memory.add(views[0], 0, 0.0, views[1], False), 2000)
        clock("выбор кнопки" + name, lambda: prices(net, np.stack(views[:TOGETHER])), 200, TOGETHER)
        clock("пачка из памяти" + name, lambda: memory.sample(BATCH, rng), 100, TOGETHER)
        batch = memory.sample(BATCH, rng)
        clock("поправка весов" + name, lambda: correct(net, old, adam, batch, .97), 60, TOGETHER)
    clock("расстояния, Python", lambda: [slow_distances(g) for g in games], 10, len(games))
    clock("расстояния, C", lambda: [distances(g) for g in games], 50, len(games))
    clock("ход игры", steps, 10, len(games))                  # последним: партии при этом идут дальше
    return out


def worker(number: int, start, answers) -> None:
    answers.put(measure(number, start))


def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    context = get_context("spawn")
    start, answers = context.Barrier(count), context.Queue()
    people = [context.Process(target=worker, args=(i, start, answers)) for i in range(count)]
    for p in people:
        p.start()
    results = [answers.get() for _ in people]
    print(f"{DEVICE}, обучений сразу {count}; мс на ход")
    for name in results[0]:
        print(f"  {name:<28}{np.mean([r[name] for r in results]):7.3f}")


if __name__ == "__main__":
    main()
