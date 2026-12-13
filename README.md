# NeuroTanks в Google Colab

Проба: нейросеть учится играть в простые танчики на баллах (DQN) на видеокарте Colab.
Часть серии «Танчики учат ИИ». Это тестовый репозиторий, код может меняться и исчезнуть.
Код написал Claude.

```bash
git clone https://github.com/IavnFGV/neurotanks-colab-test.git
cd neurotanks-colab-test
pip install gymnasium
export PYTHONPATH=src
python episodes/06-dqn/bench.py                                      # скорость этой машины
python episodes/06-dqn/train.py --name colab --moves 1000000         # обучение
```

- `src/neurotanks/` — игра (numpy, без графики)
- `episodes/06-dqn/dqn.py` — сеть и обучение
- `episodes/06-dqn/tasks.py` — карты, баллы, проверка побед
