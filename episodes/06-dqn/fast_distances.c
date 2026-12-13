// Выпуск 6: те же расстояния, что distances.slow_distances, только быстро. Собирает и вызывает distances.py.
// Очередь здесь обычная, без кучи: клетку проверяем заново, если к ней нашёлся путь дешевле. Итог тот же.
#include <stdint.h>

enum { MOST = 1024 };

// price: во что обходится въезд в клетку, 0 — не проехать. starts: клетки врагов. best: ответ, −1 — пути нет.
void distances(int h, int w, const uint8_t *price, int count, const int32_t *starts, int32_t *best) {
    int queue[MOST + 1], head = 0, tail = 0;
    uint8_t waiting[MOST] = {0};
    for (int i = 0; i < h * w; i++) best[i] = -1;
    for (int i = 0; i < count; i++) {
        if (best[starts[i]] == 0) continue;
        best[starts[i]] = 0;
        waiting[starts[i]] = 1;
        queue[tail++] = starts[i];
    }
    while (head != tail) {
        int cell = queue[head], x = cell % w, ahead = best[cell] + price[cell];
        head = (head + 1) % (MOST + 1);
        waiting[cell] = 0;
        int other[4] = {cell >= w ? cell - w : -1, cell < (h - 1) * w ? cell + w : -1, x ? cell - 1 : -1, x < w - 1 ? cell + 1 : -1};
        for (int k = 0; k < 4; k++) {
            int o = other[k];
            if (o < 0 || !price[o] || (best[o] >= 0 && best[o] <= ahead)) continue;
            best[o] = ahead;
            if (!waiting[o]) {
                waiting[o] = 1;
                queue[tail] = o;
                tail = (tail + 1) % (MOST + 1);
            }
        }
    }
}
