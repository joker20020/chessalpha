"""Conservative life and death for area scoring after two passes."""

from functools import lru_cache


def _regions(board, neighbors, wall):
    """Connected components after removing the wall colour, with their boundary."""
    unseen = {i for i, p in enumerate(board) if p != wall}
    while unseen:
        stack, boundary, interior = [unseen.pop()], set(), set()
        while stack:
            i = stack.pop()
            interior.add(i)
            for j in neighbors[i]:
                if board[j] == wall:
                    boundary.add(j)
                elif j in unseen:
                    unseen.remove(j)
                    stack.append(j)
        yield interior, boundary


def _benson(board, regions, chains, color):
    # Benson fixed point. Losing a boundary block invalidates the entire region.
    blocks = {min(stones): (stones, libs) for i, (stones, libs) in chains.items()
              if board[i] == color and i == min(stones)}
    vital = []
    for cells, border in regions:
        empty = {i for i in cells if board[i] == "."}
        if not empty or not border:
            continue
        adjacent = {min(chains[j][0]) for j in border}
        owners = {k for k in adjacent if empty <= blocks[k][1]}
        if owners:
            vital.append((adjacent, owners))
    while blocks:
        weak = {k for k in blocks if sum(k in owners for _, owners in vital) < 2}
        if not weak:
            break
        for k in weak:
            del blocks[k]
        vital = [(border, owners) for border, owners in vital if not border & weak]
    return {i for stones, _ in blocks.values() for i in stones}


def _capturable(board, neighbors, cells, wall, seen):
    """Local capture proof, defender first, with an intact enclosing wall.

    Use local bit sets. Outside liberties are not played here. Ko, repetition,
    budget exhaustion and a possible escape all fail the proof.
    """
    points = sorted(cells)
    bits = {j: 1 << i for i, j in enumerate(points)}
    adjacent = [sum(bits.get(j, 0) for j in neighbors[i]) for i in points]
    rim = sum(bits[i] for i in points if any(j not in cells for j in neighbors[i]))
    full = (1 << len(points)) - 1
    original = sum(bits[i] for i in points if board[i] != ".")
    forbidden = set()
    for old in seen:
        if old == board:
            continue
        if all(old[j] == board[j] for j in range(len(board)) if j not in cells):
            forbidden.add((sum(bits[j] for j in points if old[j] not in (wall, ".")),
                           sum(bits[j] for j in points if old[j] == wall)))

    def group_set(stones, liberties, safe):
        connected = stones & safe
        for i, mask in enumerate(adjacent):
            if mask & liberties:
                connected |= stones & (1 << i)
        previous = -1
        while previous != connected:
            previous = connected
            for i, mask in enumerate(adjacent):
                if mask & connected:
                    connected |= stones & (1 << i)
        return connected

    def play(a, b, bit, defend):
        mine, enemy = (a, b) if defend else (b, a)
        mine |= bit
        remaining = group_set(enemy, full ^ (mine | enemy), rim if defend else 0)
        if group_set(mine, full ^ (mine | remaining), 0 if defend else rim) != mine:
            return None
        return (mine, remaining) if defend else (remaining, mine)

    @lru_cache(None)
    def solve(a, b, defend, depth):
        if not a:
            return True
        if not depth or solve.cache_info().misses > 512:
            return False
        if defend and not solve(a, b, False, depth - 1):  # pass
            return False
        empty = full ^ (a | b)
        while empty:
            bit = empty & -empty
            empty ^= bit
            next_state = play(a, b, bit, defend)
            if next_state is None:
                continue
            # Do not depend on an internal capture exchange or a ko threat.
            if next_state in forbidden or (defend and next_state[1] != b):
                if defend:
                    return False
                continue
            if not defend and next_state[0] != a:
                lost = a ^ next_state[0]
                if lost.bit_count() == 1 and play(*next_state, lost, True) == (a, b):
                    continue
            if solve(*next_state, not defend, depth-1) != defend:
                return not defend
        return defend

    return solve(original, 0, True, 2*len(points)+2)


def adjudicate(board, neighbors, chains, seen):
    regions = {p: list(_regions(board, neighbors, p)) for p in "Xx"}
    alive = set().union(*(_benson(board, regions[p], chains, p) for p in "Xx"))
    dead = set()
    for wall, areas in regions.items():
        for cells, border in areas:
            if len(cells) > 12 or not border or cells & alive:
                continue
            stones = {i for i in cells if board[i] != "."}
            if not stones or len(cells - stones) > 7:
                continue
            # Never assume a shared-liberty boundary is safe in a capturing race.
            if any(j not in alive and len(chains[j][1] - cells) < 2 for j in border):
                continue
            if _capturable(board, neighbors, cells, wall, seen):
                dead.update(stones)
    return alive, dead
