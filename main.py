import os
import sys

# Structures that depend only on N, reused across the whole batch.
_CACHE = {}
# Candidate masks use bits 1..8, so every mask fits in 512 entries:
# smallest/largest candidate and candidate count become table lookups.
_LO = [0] * 512
_HI = [0] * 512
_POP = [0] * 512
for _d in range(1, 512):
    _LO[_d] = (_d & -_d).bit_length() - 1
    _HI[_d] = _d.bit_length() - 1
    _POP[_d] = _d.bit_count()


def structures(n):
    got = _CACHE.get(n)
    if got is not None:
        return got
    cells = n * n
    peers = []
    units = []
    for r in range(n):
        units.append([r * n + c for c in range(n)])
    for c in range(n):
        units.append([r * n + c for r in range(n)])
    for i in range(cells):
        r, c = divmod(i, n)
        peers.append([r * n + k for k in range(n) if k != c] +
                     [k * n + c for k in range(n) if k != r])
    # below[m]: bits for values < m ; above[m]: bits for values > m
    # (value v is bit 1 << v).
    below = [(1 << m) - 2 if m > 1 else 0 for m in range(n + 2)]
    above = [((1 << (n + 1)) - 2) & ~((1 << (m + 1)) - 1)
             for m in range(n + 2)]
    got = (peers, units, below, above, (1 << (n + 1)) - 2)
    _CACHE[n] = got
    return got


def propagate(dom, n, greater, smaller, peers, units, below, above, queue):
    """Arc consistency for inequalities, singleton elimination for rows
    and columns, and hidden singles. Mutates dom; False if impossible."""
    in_queue = bytearray(n * n)
    stack = []
    for i in queue:
        if not in_queue[i]:
            in_queue[i] = 1
            stack.append(i)
    while True:
        while stack:
            i = stack.pop()
            in_queue[i] = 0
            d = dom[i]
            if d == 0:
                return False
            if d & (d - 1) == 0:  # singleton: peers cannot take it
                for p in peers[i]:
                    if dom[p] & d:
                        nd = dom[p] & ~d
                        if nd == 0:
                            return False
                        dom[p] = nd
                        if not in_queue[p]:
                            in_queue[p] = 1
                            stack.append(p)
            lo = _LO[d]   # smallest candidate
            hi = _HI[d]   # largest candidate
            for g in greater[i]:             # i < g, so g > lo
                nd = dom[g] & above[lo]
                if nd != dom[g]:
                    if nd == 0:
                        return False
                    dom[g] = nd
                    if not in_queue[g]:
                        in_queue[g] = 1
                        stack.append(g)
            for s in smaller[i]:             # s < i, so s < hi
                nd = dom[s] & below[hi]
                if nd != dom[s]:
                    if nd == 0:
                        return False
                    dom[s] = nd
                    if not in_queue[s]:
                        in_queue[s] = 1
                        stack.append(s)
        # Hidden singles: a value with only one home in a row/column.
        # ones/twos accumulate which values appear once / at least twice
        # across the unit, so the scan is one pass per unit.
        changed = False
        for unit in units:
            placed = 0
            ones = 0
            twos = 0
            for i in unit:
                d = dom[i]
                if d & (d - 1) == 0:
                    placed |= d
                twos |= ones & d
                ones |= d
            # A value missing from the unit entirely is impossible.
            if ones != ((1 << (n + 1)) - 2):
                return False
            singles = ones & ~twos & ~placed
            while singles:
                bit = singles & -singles
                singles ^= bit
                for i in unit:
                    if dom[i] & bit:
                        dom[i] = bit
                        changed = True
                        if not in_queue[i]:
                            in_queue[i] = 1
                            stack.append(i)
                        break
        if not changed:
            return True


def solve(dom, n, greater, smaller, peers, units, below, above):
    # MRV: branch on the undecided cell with fewest candidates.
    best = -1
    best_count = n + 1
    for i, d in enumerate(dom):
        c = _POP[d]
        if 1 < c < best_count:
            best = i
            best_count = c
            if c == 2:
                break
    if best < 0:
        return dom
    d = dom[best]
    while d:
        bit = d & -d
        d ^= bit
        trial = dom[:]
        trial[best] = bit
        if propagate(trial, n, greater, smaller, peers, units,
                     below, above, [best]):
            got = solve(trial, n, greater, smaller, peers, units,
                        below, above)
            if got is not None:
                return got
    return None


def solve_puzzle(n, givens, ineqs):
    peers, units, below, above, full = structures(n)
    cells = n * n
    greater = [[] for _ in range(cells)]
    smaller = [[] for _ in range(cells)]
    # Longest inequality chain through each cell bounds its value:
    # a cell with a chain of L cells below it is at least L + 1, etc.
    lo_bound = [1] * cells
    hi_bound = [n] * cells
    for a, b in ineqs:
        greater[a].append(b)
        smaller[b].append(a)
    for _ in range(cells):
        moved = False
        for a, b in ineqs:
            if lo_bound[b] < lo_bound[a] + 1:
                lo_bound[b] = lo_bound[a] + 1
                moved = True
            if hi_bound[a] > hi_bound[b] - 1:
                hi_bound[a] = hi_bound[b] - 1
                moved = True
        if not moved:
            break
    dom = []
    for i in range(cells):
        g = givens[i]
        if g:
            dom.append(1 << g)
        else:
            dom.append(full & above[lo_bound[i] - 1] & below[hi_bound[i] + 1])
    if not propagate(dom, n, greater, smaller, peers, units,
                     below, above, range(cells)):
        return dom
    return solve(dom, n, greater, smaller, peers, units, below, above)


def run(data):
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        cells = n * n
        givens = nums[pos:pos + cells]
        pos += cells
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        dom = solve_puzzle(n, givens, ineqs)
        for r in range(n):
            out_lines.append(" ".join(
                str(dom[r * n + c].bit_length() - 1) for c in range(n)))
    return "\n".join(out_lines) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    try:
        for entry in os.listdir(in_dir):
            if entry.endswith(".in"):
                name = entry
                break
    except OSError:
        pass
    if name is None:
        sys.stdout.write(run(sys.stdin.read()))
        return
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
        f.write(run(data))


if __name__ == "__main__":
    main()
