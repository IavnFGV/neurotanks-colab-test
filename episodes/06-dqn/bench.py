"""Сколько ходов обучения в секунду даёт эта машина. Сеть после замера выбрасывается.

    python episodes/06-dqn/bench.py
"""

from __future__ import annotations

import os
import time

import torch

from dqn import DEVICE, Settings, learn
from tasks import BIG

FROM, TO = 4_000, 24_000   # до FROM — разогрев: память копится, видеокарта просыпается


def main() -> None:
    name = torch.cuda.get_device_name() if DEVICE == "cuda" else f"процессор, {torch.get_num_threads()} потоков"
    marks: dict[int, float] = {}
    settings = Settings(moves=TO, warmup=1_000, memory=TO, curious_moves=TO)
    learn(BIG, 0, settings, FROM, lambda move, net, error: marks.__setitem__(move, time.perf_counter()))
    first, last = min(marks), max(marks)
    speed = (last - first) / (marks[last] - marks[first])
    print(f"{name}; ядер {os.cpu_count()}: {speed:.0f} ходов/с, 1 млн ходов за {1e6 / speed / 60:.0f} мин")


if __name__ == "__main__":
    main()
