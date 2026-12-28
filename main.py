"""Optimal 15-puzzle solver: IDA* guided by additive pattern databases.

Three disjoint groups of five tiles each carry a precomputed table
(tables.txt, base85 + lzma) giving, for every placement of the group
tiles plus the blank, how many moves beyond the group's Manhattan sum
an exact abstract search needs.  Summing the three corrections over
the board's Manhattan distance is an admissible lower bound, so the
iterative-deepening search below only stops once no shorter solution
can exist: every printed number is proven optimal.
"""

import base64
import lzma
import os
import sys

# Goal rows split into three clustered groups of five tiles.
SLIDING_GROUPS = ((1, 2, 5, 6, 3), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15))
TABLE_ENTRY_BYTES = 5765760  # placements of 5 tiles + blank: P(16, 6)
RANK_WEIGHTS = (360360, 24024, 1716, 132, 11, 1)

NEIGHBOUR_CELLS = []
for _cell in range(16):
    _row, _col = divmod(_cell, 4)
    _near = []
    for _dr, _dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        _nr, _nc = _row + _dr, _col + _dc
        if 0 <= _nr < 4 and 0 <= _nc < 4:
            _near.append(_nr * 4 + _nc)
    NEIGHBOUR_CELLS.append(tuple(_near))
NEIGHBOUR_CELLS = tuple(NEIGHBOUR_CELLS)

TILE_MANHATTAN = [[0] * 16 for _ in range(16)]
for _tile in range(1, 16):
    for _cell in range(16):
        TILE_MANHATTAN[_tile][_cell] = (
            abs(_cell // 4 - (_tile - 1) // 4) + abs(_cell % 4 - (_tile - 1) % 4)
        )

# tile -> (group index, nibble shift of the tile inside the group key)
TILE_GROUP_SLOT = [None] * 16
for _gid, _group in enumerate(SLIDING_GROUPS):
    for _slot, _tile in enumerate(_group):
        TILE_GROUP_SLOT[_tile] = (_gid, 4 * _slot)


def load_correction_tables():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "tables.txt"), "rb") as handle:
        packed_text = handle.read().strip()
    raw = lzma.decompress(base64.b85decode(packed_text))
    return tuple(
        raw[i * TABLE_ENTRY_BYTES:(i + 1) * TABLE_ENTRY_BYTES] for i in range(3)
    )


CORRECTION_TABLES = load_correction_tables()


def placement_rank(packed_key):
    """Rank of six distinct cells packed one per nibble (blank last)."""
    rank = 0
    used_mask = 0
    cell = packed_key & 15
    rank += cell * RANK_WEIGHTS[0]
    used_mask = 1 << cell
    cell = (packed_key >> 4) & 15
    rank += ((~used_mask) & ((1 << cell) - 1)).bit_count() * RANK_WEIGHTS[1]
    used_mask |= 1 << cell
    cell = (packed_key >> 8) & 15
    rank += ((~used_mask) & ((1 << cell) - 1)).bit_count() * RANK_WEIGHTS[2]
    used_mask |= 1 << cell
    cell = (packed_key >> 12) & 15
    rank += ((~used_mask) & ((1 << cell) - 1)).bit_count() * RANK_WEIGHTS[3]
    used_mask |= 1 << cell
    cell = (packed_key >> 16) & 15
    rank += ((~used_mask) & ((1 << cell) - 1)).bit_count() * RANK_WEIGHTS[4]
    used_mask |= 1 << cell
    cell = (packed_key >> 20) & 15
    rank += ((~used_mask) & ((1 << cell) - 1)).bit_count()
    return rank


def solve_board(board):
    position_of = [0] * 16
    for cell, tile in enumerate(board):
        position_of[tile] = cell
    manhattan_total = sum(
        TILE_MANHATTAN[tile][position_of[tile]] for tile in range(1, 16)
    )
    group_keys = [0, 0, 0]
    group_corrections = [0, 0, 0]
    # The same group placement recurs across many boards of the search
    # tree; caching its correction skips the rank computation.
    correction_cache = [{}, {}, {}]
    for gid, group in enumerate(SLIDING_GROUPS):
        key = position_of[0] << 20
        for slot, tile in enumerate(group):
            key |= position_of[tile] << (4 * slot)
        group_keys[gid] = key
        group_corrections[gid] = CORRECTION_TABLES[gid][placement_rank(key)]
        correction_cache[gid][key] = group_corrections[gid]

    cells = list(board)
    bound = manhattan_total + sum(group_corrections)
    sys.setrecursionlimit(10000)
    # Transposition table for one deepening round: packed board -> the
    # shallowest depth it was reached at.  Reaching the same board no
    # shallower can never lead to a better solution, so prune it.
    visited_depth = {}
    packed_board = 0
    for cell, tile in enumerate(board):
        packed_board |= tile << (4 * cell)

    def search(blank, depth, manhattan, previous_blank, correction_sum, packed):
        heuristic = manhattan + correction_sum
        estimate = depth + heuristic
        if estimate > bound:
            return estimate
        if heuristic == 0:
            return -1
        seen_depth = visited_depth.get(packed)
        if seen_depth is not None and seen_depth <= depth:
            return 999
        visited_depth[packed] = depth
        next_bound = 999
        for cell in NEIGHBOUR_CELLS[blank]:
            if cell == previous_blank:
                continue
            tile = cells[cell]
            swap_mask = cell ^ blank
            tile_gid, tile_shift = TILE_GROUP_SLOT[tile]
            new_correction_sum = correction_sum
            saved = []
            for gid in range(3):
                old_value = group_corrections[gid]
                key = group_keys[gid] ^ (swap_mask << 20)
                if gid == tile_gid:
                    key ^= swap_mask << tile_shift
                group_keys[gid] = key
                cache = correction_cache[gid]
                new_value = cache.get(key)
                if new_value is None:
                    new_value = CORRECTION_TABLES[gid][placement_rank(key)]
                    cache[key] = new_value
                group_corrections[gid] = new_value
                new_correction_sum += new_value - old_value
                saved.append((gid, old_value))
            cells[blank] = tile
            cells[cell] = 0
            outcome = search(
                cell,
                depth + 1,
                manhattan + TILE_MANHATTAN[tile][blank] - TILE_MANHATTAN[tile][cell],
                blank,
                new_correction_sum,
                packed ^ (tile << (4 * blank)) ^ (tile << (4 * cell)),
            )
            cells[cell] = tile
            cells[blank] = 0
            for gid, old_value in saved:
                key = group_keys[gid] ^ (swap_mask << 20)
                if gid == tile_gid:
                    key ^= swap_mask << tile_shift
                group_keys[gid] = key
                group_corrections[gid] = old_value
            if outcome == -1:
                return -1
            if outcome < next_bound:
                next_bound = outcome
        return next_bound

    while True:
        visited_depth.clear()
        outcome = search(
            position_of[0],
            0,
            manhattan_total,
            -1,
            sum(group_corrections),
            packed_board,
        )
        if outcome == -1:
            return bound
        bound = outcome


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(name for name in os.listdir(input_dir) if name.endswith(".in"))
    if not names:
        raise SystemExit("no input file found")
    case_name = names[0]
    with open(os.path.join(input_dir, case_name), "r", encoding="utf-8") as handle:
        numbers = [int(token) for token in handle.read().split()]
    if len(numbers) % 16 != 0:
        raise SystemExit("input is not a whole number of boards")
    boards = [numbers[start:start + 16] for start in range(0, len(numbers), 16)]
    # Boards are independent, so solve them across worker processes
    # when there is more than one; the correction tables are shared
    # copy-on-write after fork.  Any multiprocessing failure falls
    # back to the plain sequential loop, with identical answers.
    solved = None
    if len(boards) > 1:
        try:
            import multiprocessing

            workers = min(4, len(boards), os.cpu_count() or 1)
            if workers > 1:
                with multiprocessing.Pool(workers) as pool:
                    solved = pool.map(solve_board, boards)
        except Exception:
            solved = None
    if solved is None:
        solved = [solve_board(board) for board in boards]
    answers = [str(value) for value in solved]
    os.makedirs(output_dir, exist_ok=True)
    output_name = case_name[:-3] + ".out"
    with open(os.path.join(output_dir, output_name), "w", encoding="utf-8") as handle:
        handle.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
