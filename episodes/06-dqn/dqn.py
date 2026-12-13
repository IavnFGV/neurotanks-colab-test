"""Выпуск 6: ядро. Таблица из выпуска 5, которую заменили нейросетью (DQN).

    net = learn(BIG, seed=0)

Было:   prices = table[place]      — 6 цен лежат готовые, по одной на кнопку
Стало:  prices = net(view)         — 6 цен сеть вычисляет, в том числе для полей, которых не видела

Главное правило то же, что в выпуске 5 (функция correct):
    цена кнопки = баллы за этот ход + скидка · цена лучшей кнопки там, куда попал

Нового два, и оба нужны только потому, что это сеть, а не таблица:
    Memory — память старых ходов. Соседние ходы одной партии почти одинаковы. В таблице правка трогает одну клетку,
             а у сети — все веса сразу: поучившись подряд на похожем, она забыла бы остальное. Поэтому учим на
             случайной пачке из памяти.
    old    — отставшая копия сети. «Цену лучшей кнопки там» говорит сама сеть: поправили веса — сдвинулся и
             правильный ответ. Чтобы не гнаться за собственным хвостом, цену спрашиваем у копии, а её обновляем редко.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import nn

from distances import SAME
from tasks import BUTTONS, SHAPE, Task, view


# Сеть считает на видеокарте, если она есть. Игра и память ходов — всегда на процессоре.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass(frozen=True)
class Settings:
    net: str = "windows"          # устройство сети, см. new_net
    moves: int = 1_000_000        # сколько ходов сыграть за всё обучение
    future: float = 0.99          # скидка: каждый следующий ход дешевле на 1% (gamma)
    step: float = 1e-4            # длина шага обучения (learning rate)
    together: int = 16            # партий идёт одновременно: сети дешевле отвечать пачкой
    batch: int = 128              # на скольких ходах из памяти учимся за раз; раз в together ходов
    memory: int = 300_000         # сколько последних ходов помним (5,3 КБ на ход: поле до и поле после)
    warmup: int = 10_000          # сначала только играем наугад и копим память
    # Раз в сколько поправок обновлять отставшую копию. Награда уходит назад на один ход за одно обновление,
    # поэтому редко нельзя: на маленькой карте при 250 (14 обновлений за всё обучение) плюс до старта не дошёл.
    copy_every: int = 250
    curious_from: float = 1.0     # доля ходов наугад в начале…
    curious_to: float = 0.05      # …и потом (epsilon)
    curious_moves: int = 200_000  # за сколько ходов она опускается


class Distances(nn.Module):
    """Последний лист: байты → числа порядка единицы, как у остальных листов. Весов нет."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x[:, :-1], (x[:, -1:] - SAME) / 8], 1)


def new_net(kind: str = "windows") -> nn.Sequential:
    """Лесенка сетей: вход и выход одинаковые, меняется только середина.

    linear  — без скрытого слоя: шесть нейронов выпуска 1, по одному на кнопку. 127 тыс. весов
    hidden  — 128 скрытых нейронов, как в выпусках 2–3. 2,7 млн весов: каждый нейрон смотрит на всё поле
    windows — 16 и 32 окошка 3×3 через клетку → 128 скрытых, как в выпуске 4. 209 тыс. весов
    distances — те же окошки, но листов 23: последний — расстояния до врага (distances.py). Плюс 144 веса
    """
    if kind == "distances":
        rest = list(new_net("windows"))[1:]
        return nn.Sequential(Distances(), nn.Conv2d(SHAPE[0] + 1, 16, 3, stride=2), *rest)
    inputs = int(np.prod(SHAPE))
    if kind == "linear":
        return nn.Sequential(nn.Flatten(), nn.Linear(inputs, BUTTONS))
    if kind == "hidden":
        return nn.Sequential(nn.Flatten(), nn.Linear(inputs, 128), nn.ReLU(), nn.Linear(128, BUTTONS))
    if kind != "windows":
        raise ValueError(f"неизвестная сеть: {kind!r}")
    return nn.Sequential(
        nn.Conv2d(SHAPE[0], 16, 3, stride=2), nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 128), nn.ReLU(),
        nn.Linear(128, BUTTONS),              # без сигмоиды: цена — любое число, не вероятность
    )


def prices(net: nn.Module, views: np.ndarray) -> np.ndarray:
    """Пачка входов → [партий, 6] цен."""
    with torch.inference_mode():
        return net(torch.from_numpy(views).to(DEVICE).float()).cpu().numpy()


def best_buttons(net: nn.Module) -> Callable[[np.ndarray], np.ndarray]:
    """Игрок без любопытства: всегда самая дорогая кнопка. Так сдаём экзамен (tasks.exam)."""
    return lambda views: prices(net, views).argmax(1)


def clone_buttons(clone: nn.Module, rng: np.random.Generator) -> Callable[[np.ndarray], np.ndarray]:
    """Игрок-копия (clone.py): жмёт кнопку по вероятностям, как в выпуске 3. Самая вероятная — чаще всего «стоять»."""
    def choose(views: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            chance = torch.softmax(clone(torch.from_numpy(views).to(DEVICE).float()), 1).cpu().numpy()
        return (chance.cumsum(1) < rng.random((len(views), 1))).sum(1).clip(max=BUTTONS - 1)
    return choose


def start_from(net: nn.Sequential, clone: nn.Sequential) -> None:
    """Взять у копии всё, кроме последнего слоя: её числа — про кнопки автора, а нам нужны баллы."""
    for mine, ready in list(zip(net, clone))[:-1]:
        mine.load_state_dict(ready.state_dict())


@dataclass
class Batch:
    """Пачка ходов из памяти, по строке на ход."""
    now: torch.Tensor      # что видел
    button: torch.Tensor   # что нажал
    points: torch.Tensor   # сколько баллов получил
    then: torch.Tensor     # что увидел после
    ended: torch.Tensor    # 1 — партия на этом кончилась, дальше ничего нет


def unpack_bits(rows: torch.Tensor) -> torch.Tensor:
    """Обратно к np.packbits: [пачка, байты] → [пачка, *SHAPE] из нулей и единиц. На видеокарте, если она есть.

    Раньше распаковывал процессор, и в Colab это занимало больше времени, чем сама игра (bench_parts.py).
    """
    if rows.device.type == "cpu":
        return torch.from_numpy(np.unpackbits(rows.numpy(), axis=1, count=int(np.prod(SHAPE)))).reshape(-1, *SHAPE)
    return unpack_by_shifts(rows)


def unpack_by_shifts(rows: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=rows.device)
    return ((rows[:, :, None] >> shifts) & 1).flatten(1)[:, :int(np.prod(SHAPE))].reshape(-1, *SHAPE)


class Memory:
    """Последние size ходов. Вход из нулей и единиц, поэтому храним 8 клеток в одном байте.

    distances — есть 23-й лист, с числами: его так не сжать, храним отдельно, по байту на клетку.
    """

    def __init__(self, size: int, distances: bool = False):
        width = -(-int(np.prod(SHAPE)) // 8)
        self.now, self.then = np.zeros((size, width), np.uint8), np.zeros((size, width), np.uint8)
        self.sheets = np.zeros((2, size, *SHAPE[1:]), np.uint8) if distances else None
        self.button = np.zeros(size, np.int64)
        self.points, self.ended = np.zeros(size, np.float32), np.zeros(size, np.float32)
        self.size, self.count = size, 0

    def add(self, now: np.ndarray, button: int, points: float, then: np.ndarray, ended: bool) -> None:
        i = self.count % self.size            # место кончилось — пишем поверх самых старых
        if self.sheets is not None:
            self.sheets[0, i], self.sheets[1, i] = now[-1], then[-1]
            now, then = now[:-1], then[:-1]
        self.now[i], self.then[i] = np.packbits(now), np.packbits(then)
        self.button[i], self.points[i], self.ended[i] = button, points, ended
        self.count += 1

    def sample(self, batch: int, rng: np.random.Generator) -> Batch:
        i = rng.integers(min(self.count, self.size), size=batch)

        def unpack(rows: np.ndarray, part: int) -> torch.Tensor:
            fields = unpack_bits(torch.from_numpy(rows).to(DEVICE)).float()
            if self.sheets is None:
                return fields
            return torch.cat([fields, torch.from_numpy(self.sheets[part][i][:, None]).to(DEVICE).float()], 1)

        button, points, ended = (torch.from_numpy(a[i]).to(DEVICE) for a in (self.button, self.points, self.ended))
        return Batch(unpack(self.now[i], 0), button, points, unpack(self.then[i], 1), ended)


def seen_prices(net: nn.Module, old: nn.Module, b: Batch, future: float) -> torch.Tensor:
    """Сколько ходы стоят по новым сведениям: то же, что seen в выпуске 5."""
    with torch.no_grad():
        # Кнопку выбирает свежая сеть, а цену ей называет копия. Если и то и другое поручить одной сети,
        # она выбирала бы там, где сама же завысила, и цены раздувались бы (приём называется Double DQN).
        choice = net(b.then).argmax(1, keepdim=True)
        ahead = old(b.then).gather(1, choice)[:, 0]
        return b.points + future * (1 - b.ended) * ahead


def correct(net: nn.Module, old: nn.Module, adam: torch.optim.Optimizer, b: Batch, future: float) -> float:
    """Одна поправка весов. Возвращает ошибку. Учим только нажатую кнопку: про остальные ничего не узнали."""
    said = net(b.now).gather(1, b.button[:, None])[:, 0]
    # smooth_l1: маленький промах — в квадрате, как раньше, большой — просто по модулю, чтобы один
    # странный ход не дёргал веса слишком сильно.
    loss = nn.functional.smooth_l1_loss(said, seen_prices(net, old, b, future))
    adam.zero_grad()
    loss.backward()
    adam.step()
    return loss.item()


def curiosity(move: int, s: Settings) -> float:
    """Доля ходов наугад: плавно опускается от curious_from до curious_to."""
    part = min(move / s.curious_moves, 1.0)
    return s.curious_from + part * (s.curious_to - s.curious_from)


def learn(task: Task, seed: int, settings: Settings = Settings(), report_every: int = 0,
          report: Callable[[int, nn.Module, float], None] | None = None,
          clone: nn.Sequential | None = None) -> nn.Module:
    """Сыграть settings.moves ходов, учась по дороге. report(ход, сеть, средняя ошибка) — раз в report_every ходов.

    clone — начать не с нуля, а с копии автора: взять её слои и в начале учёбы жать её кнопки вместо случайных.
    Случайных при этом всегда curious_to, а доля копии убывает так же, как без неё убывала доля случайных.
    """
    s = settings
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = new_net(s.net).to(DEVICE)
    if clone is not None:
        start_from(net, clone)
        by_clone = clone_buttons(clone, np.random.default_rng([seed, 1]))
    old = deepcopy(net)
    adam = torch.optim.Adam(net.parameters(), s.step)
    memory = Memory(s.memory, task.distances)
    next_seed = 1_000_000 * (seed + 1)        # партии для учёбы; экзамены берут seed меньше миллиона
    games = [task.new_game(next_seed + i) for i in range(s.together)]
    next_seed += s.together
    views = np.stack([view(g, task.distances) for g in games])
    fixes, errors = 0, []

    for move in range(s.together, s.moves + 1, s.together):
        buttons = prices(net, views).argmax(1)
        part = curiosity(move, s)
        if clone is not None and part > s.curious_to:
            buttons = np.where(rng.random(s.together) < part - s.curious_to, by_clone(views), buttons)
            part = s.curious_to
        curious = rng.random(s.together) < part
        buttons = np.where(curious, rng.integers(BUTTONS, size=s.together), buttons)

        for i, game in enumerate(games):
            points = task.move(game, int(buttons[i]))
            then = view(game, task.distances)
            # «Время вышло» не запоминаем, как в выпуске 5: сеть не видит номера хода, и это не вина последнего.
            if game.outcome != "timeout":
                memory.add(views[i], int(buttons[i]), points, then, game.done)
            if game.done:
                game.reset(seed=next_seed)
                next_seed += 1
                then = view(game, task.distances)
            views[i] = then

        if move >= s.warmup:
            errors.append(correct(net, old, adam, memory.sample(s.batch, rng), s.future))
            fixes += 1
            if fixes % s.copy_every == 0:
                old.load_state_dict(net.state_dict())
        if report and move % report_every < s.together:
            report(move, net, float(np.mean(errors)) if errors else 0.0)
            errors = []
    return net
