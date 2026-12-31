"""Sample a full PUCT visit target using only a prefix of one search."""
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Block:
    stop: int
    counts: tuple[int, ...]
    q: float
    # None means draw proportionally to counts. Otherwise play the locked leader.
    leader: int | None

    @property
    def size(self):
        return sum(self.counts)


def blocks(snapshots: Iterable[tuple[Sequence[int], float]], budget: int, greedy: bool):
    """Consume (cumulative root visits, cumulative root value SUM) in order.

    Checkpoint times and the search itself must be independent of the ticket.
    Stable ties use the lowest action index, as in ChessAlpha's serial PUCT.
    """
    last = base = None
    start = previous = 0
    base_value = last_value = 0.
    for visits, total in snapshots:
        visits = tuple(visits)
        if last is None:
            last = base = (0,) * len(visits)
        end = sum(visits)
        if (not previous < end <= budget or
                any(n < old for n, old in zip(visits, last, strict=True)) or
                not abs(total - last_value) <= end - previous + 1e-6):
            raise ValueError("invalid search prefix")
        last, previous, last_value = visits, end, total
        leader = None
        if greedy:
            leader = max(range(len(visits)), key=visits.__getitem__)
            # Could a rival win by receiving every remaining visit?
            if any((n + budget - end, -i) > (visits[leader], -leader)
                   for i, n in enumerate(visits) if i != leader):
                continue
        delta = tuple(n - old for n, old in zip(visits, base))
        yield Block(end, delta, (total - base_value) / (end - start), leader)
        base, start, base_value = visits, end, total
        if end == budget:
            return
    raise ValueError("search ended before the required checkpoint")


def draw(snapshots, budget: int, ticket: int, greedy=False) -> Block:
    """Pass an independent, uniform integer from range(budget). Stop the iterator early."""
    if not 0 <= ticket < budget:
        raise ValueError("ticket outside budget")
    return next(b for b in blocks(snapshots, budget, greedy) if ticket < b.stop)
