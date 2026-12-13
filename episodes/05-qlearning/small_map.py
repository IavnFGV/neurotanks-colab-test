"""Выпуск 5: маленькая карта, настройки партии и баллы. Отсюда их берут все остальные скрипты выпуска.

Игра настоящая (src/neurotanks/game), только карта 6×6 и один враг, который стоит и не стреляет.
Одна партия выглядит так:

    game = new_game()
    done = False
    while not done:
        points, done = move(game, button)     # один ход → баллы за него и «партия кончилась?»
    print(outcome(game))                      # победа / база разбита / время вышло
"""

from __future__ import annotations

from dataclasses import dataclass

from neurotanks.game import Action, Direction, Game, GameConfig, load_level

LEVEL = "small"  # src/neurotanks/game/levels/small.txt

# 100 ходов — раз в 12 больше, чем нужно (кратчайшая победа — 8 ходов, см. shortest.py): игроку наугад
# хватает времени иногда победить. И победа на последнем ходу (10 − 0,1·100 = 0) всё ещё лучше любого поражения.
CONFIG = GameConfig(enemies_total=1, enemies_on_field=1, enemy_moves=False, enemy_fire_prob=0.0, max_steps=100)

BUTTONS = tuple(Action)  # 6 кнопок: стоять, вверх, вниз, влево, вправо, огонь
BUTTON_NAMES = {Action.NOOP: "стоять", Action.UP: "вверх", Action.DOWN: "вниз",
                Action.LEFT: "влево", Action.RIGHT: "вправо", Action.FIRE: "огонь"}
OUTCOMES = ("победа", "база разбита", "танк подбит", "время вышло")


@dataclass(frozen=True)
class Points:
    """Сколько баллов за что. Другие баллы — другой объект: Points(step=-5)."""
    win: float = 10.0
    lose: float = -10.0      # разбита своя база (или подбит танк, но этот враг не стреляет)
    timeout: float = -10.0   # вышло время
    step: float = -0.1       # за каждый ход, в том числе за последний


POINTS = Points()


def new_game() -> Game:
    """Новая партия. Случайности в ней нет: одни и те же кнопки всегда дают одну и ту же партию."""
    return Game(load_level(LEVEL), CONFIG, seed=0)


def move(game: Game, button: int, points: Points = POINTS) -> tuple[float, bool]:
    """Один ход: нажать кнопку. Возвращает баллы за этот ход и признак «партия кончилась».

    Баллы считаем по исходу, а не по событиям: «время вышло» — это исход, события для него в игре нет.
    Враг один, поэтому «подбил врага» и «победил» — одно и то же.
    """
    _, done = game.step(button)
    at_end = {"win": points.win, "lose": points.lose, "timeout": points.timeout, None: 0.0}
    return points.step + at_end[game.outcome], done


def outcome(game: Game) -> str | None:
    """Чем кончилась партия — одно из OUTCOMES; None, если она ещё идёт."""
    if game.outcome == "lose":
        return "танк подбит" if game.base_alive else "база разбита"
    return {"win": "победа", "timeout": "время вышло", None: None}[game.outcome]


Place = tuple[int, int, Direction]


def place(game: Game) -> Place:
    """«Место» — строка будущей таблицы: в какой клетке мой танк и куда он смотрит.

    Враг и база стоят, стенки стальные, поэтому их записывать незачем. Пулю в полёте тоже: на этой карте до врага
    и до базы она долетает за тот же ход, а пуля, которая летит дольше, всегда попадёт в сталь или за край.
    Это не на глаз: shortest.py обходит все положения и проверяет, что место и кнопка однозначно дают будущее.
    """
    return game.player.x, game.player.y, game.player.dir
