"""Запись партий в файл и воспроизведение.

Игра детерминирована (docs/DESIGN.md, раздел 5): уровень + настройки + seed +
список действий однозначно задают всю партию. Поэтому кадры и наблюдения не
храним — их можно получить заново, проиграв действия (`replay`). События храним
тоже: это «как было на самом деле», даже если правила игры потом поменяются,
и по ним можно пересчитать награду.

Формат — один JSON-файл на партию (несколько килобайт). Обоснование — DESIGN.md, раздел 11.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator

from .game import Action, Event, Game, GameConfig, load_level

FORMAT_VERSION = 1
# Абсолютный путь от корня репозитория: скрипты можно запускать из любой папки.
HUMAN_DIR = Path(__file__).resolve().parents[2] / "data" / "human"


@dataclass
class Recording:
    level: str
    seed: int
    config: GameConfig
    player: str = "human"           # кто играл: "human", "bot:<имя>", ...
    actions: list[int] = field(default_factory=list)
    events: dict[int, list[str]] = field(default_factory=dict)  # тик → события (только непустые)
    outcome: str | None = None
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    meta: dict = field(default_factory=dict)  # что угодно ещё: tps, версия кода...

    # ------------------------------------------------------------ запись

    def add(self, action: Action | int, events: list[Event]) -> None:
        if events:
            self.events[len(self.actions)] = [e.value for e in events]
        self.actions.append(int(action))

    @property
    def ticks(self) -> int:
        return len(self.actions)

    def count(self, event: Event) -> int:
        return sum(evs.count(event.value) for evs in self.events.values())

    # ------------------------------------------------------- файлы

    def to_json(self) -> str:
        d = asdict(self)
        d["format"] = FORMAT_VERSION
        d["config"] = asdict(self.config)
        d["events"] = {str(k): v for k, v in self.events.items()}
        return json.dumps(d, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> Recording:
        d = json.loads(text)
        if d.pop("format") != FORMAT_VERSION:
            raise ValueError("неизвестная версия формата записи")
        d["config"].setdefault("rules", 1)  # записи до версий правил — правила v1
        d["config"] = GameConfig(**d["config"])
        d["events"] = {int(k): v for k, v in d["events"].items()}
        return cls(**d)

    def save(self, directory: Path = HUMAN_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = self.created.replace(":", "").replace("-", "")
        path = directory / f"{stamp}_lvl{self.level}_seed{self.seed}.json"
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> Recording:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    # ------------------------------------------------------ воспроизведение

    def new_game(self) -> Game:
        return Game(load_level(self.level), self.config, seed=self.seed)


def replay(rec: Recording, game: Game | None = None,
           before_step: Callable[[Game], None] | None = None,
           ) -> Iterator[tuple[Game, Action, list[Event]]]:
    """Проиграть запись заново. Отдаёт игру *после* каждого шага, действие и события.
    `game` — своя игра (уже созданная `rec.new_game()`), если её надо рисовать.
    `before_step(game)` вызывается перед каждым шагом (нужно красивой отрисовке).

    Если события расходятся с записанными, значит, правила игры поменялись
    после записи — бросаем ошибку, а не показываем «другую» партию.
    """
    game = game or rec.new_game()
    for tick, action in enumerate(rec.actions):
        if before_step:
            before_step(game)
        events, _ = game.step(action)
        if [e.value for e in events] != rec.events.get(tick, []):
            raise ValueError(f"партия разошлась с записью на тике {tick}: правила игры изменились?")
        yield game, Action(action), events
