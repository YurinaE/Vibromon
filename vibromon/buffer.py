"""Кольцевой буфер принятого сигнала."""
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Sample:
    seq: int        # порядковый номер отсчёта
    t: float        # время отсчёта, с
    code: int       # код АЦП
    value: float    # значение в физических единицах, мм/с


class RingBuffer:
    """Буфер фиксированной ёмкости: при переполнении вытесняются старые отсчёты.

    Счётчик dropped позволяет понять, что потребитель не успевает
    забирать данные (в реальной системе — повод увеличить буфер).
    """

    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("capacity > 0")
        self.capacity = capacity
        self._q = deque(maxlen=capacity)
        self.dropped = 0

    def push(self, sample):
        if len(self._q) == self.capacity:
            self.dropped += 1
        self._q.append(sample)

    def pop_all(self):
        """Забрать все накопленные отсчёты (буфер очищается)."""
        items = list(self._q)
        self._q.clear()
        return items

    def snapshot(self):
        return list(self._q)

    def __len__(self):
        return len(self._q)
