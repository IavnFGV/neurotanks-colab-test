"""Выпуск 6: обучение на настоящей карте. Печатает ход обучения, сохраняет сеть по дороге.

    uv run --group rl python episodes/06-dqn/train.py --name proba --moves 1000000

out/train_<имя>.txt      — раз в 50 тысяч ходов: сколько побед в 200 партиях без случайных кнопок
out/<имя>_<ход>.pt       — веса сети в этот момент (для GIF «в начале, в середине, в конце»)

Последняя строка — итоговый экзамен: 1000 партий, которых не было ни в учёбе, ни в промежуточных проверках.
Сдаёт последняя сеть, а не лучшая по дороге: выбрать лучшую из двадцати проверок — значит приписать ей везение.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn

from dqn import DEVICE, Settings, best_buttons, learn, new_net
from tasks import BIG, BIG_DISTANCES, exam

OUT = Path(__file__).parent / "out"
CHECK, FINAL = range(200), range(10_000, 11_000)


def main() -> None:
    parser = argparse.ArgumentParser(description="DQN на карте 01")
    parser.add_argument("--name", required=True)
    parser.add_argument("--net", default=Settings.net, choices=("linear", "hidden", "windows", "distances"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--moves", type=int, default=Settings.moves)
    parser.add_argument("--future", type=float, default=Settings.future)
    parser.add_argument("--clone", type=Path, help="веса копии автора (clone.py): начать с них, а не с нуля")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--every", type=int, default=50_000)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    settings = Settings(net=args.net, moves=args.moves, future=args.future)
    task = BIG_DISTANCES if args.net == "distances" else BIG
    if args.clone and args.net != "windows":
        parser.error("копия автора (clone.py) есть только для сети windows")
    log, start = OUT / f"train_{args.name}.txt", time.time()
    log.write_text("", encoding="utf-8")

    def put(text: str) -> None:
        print(text, flush=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(text + "\n")

    def report(move: int, net: nn.Module, error: float) -> None:
        torch.save(net.state_dict(), OUT / f"{args.name}_{move}.pt")
        put(f"ход {move:>8}: {exam(best_buttons(net), task, CHECK)}; ошибка {error:.4f}; "
            f"{(time.time() - start) / 60:.0f} мин")

    clone = None
    if args.clone:
        clone = new_net().to(DEVICE)
        clone.load_state_dict(torch.load(args.clone, map_location=DEVICE))
    put(f"старт {args.seed}, {'с копии автора' if clone else 'с нуля'}, {settings}")
    net = learn(task, args.seed, settings, args.every, report, clone)
    put(f"ИТОГ, {len(FINAL)} новых партий: {exam(best_buttons(net), task, FINAL)}")


if __name__ == "__main__":
    main()
