"""Anti-shortcut solver battery: 1-UIP CDCL SAT, bit-vector blaster, and GF(2) probe.

Provides a zero-dependency pure-Python solver suite mirroring the in-sandbox scripts
frontier RL coding agents write to collapse under-hardened verification tasks:
- ``MiniCDCL``: two-watched-literal 1-UIP CDCL SAT solver with recursive clause
  minimization, VSIDS binary max-heap, phase saving, and Luby restarts.
- ``BitVecBuilder``: Tseitin bit-vector circuit compiler on top of ``MiniCDCL``.
- ``probe_gf2_linearity``: BLR + bit-packed GF(2) Gaussian elimination probe recovering
  affine output coordinates and solving exact preimages over GF(2).
- ``run_shortcut_battery``: unified boundary, GF(2), random/bit-flip, and CDCL probe.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

CdclStatus = Literal["SAT", "UNSAT", "BUDGET_EXCEEDED"]


@dataclass(frozen=True, slots=True)
class CdclResult:
    """Outcome and runtime statistics of a ``MiniCDCL.solve`` invocation."""

    status: CdclStatus
    model: dict[int, bool] | None
    conflicts: int
    propagations: int
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "model": None if self.model is None else dict(self.model),
            "conflicts": self.conflicts,
            "propagations": self.propagations,
            "elapsed_s": round(self.elapsed_s, 6),
        }


@dataclass(frozen=True, slots=True)
class Gf2LinearityReport:
    """GF(2) affine dependency analysis and preimage solver for a bit-vector map."""

    in_bits: int
    out_bits: int
    samples_evaluated: int
    affine_output_bits: tuple[int, ...]
    affine_combination_rank: int
    is_fully_affine: bool
    constant_offset: int
    matrix_rows: tuple[int, ...]

    def solve_preimage(self, target: int) -> int | None:
        """Solve ``M x ^ constant_offset == target`` over GF(2) when fully affine."""
        if not self.is_fully_affine:
            return None
        out_mask = (1 << self.out_bits) - 1
        rhs = (target & out_mask) ^ (self.constant_offset & out_mask)
        return _gf2_solve_linear_system(self.matrix_rows, rhs, self.in_bits, self.out_bits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "in_bits": self.in_bits,
            "out_bits": self.out_bits,
            "samples_evaluated": self.samples_evaluated,
            "affine_output_bits": list(self.affine_output_bits),
            "affine_combination_rank": self.affine_combination_rank,
            "is_fully_affine": self.is_fully_affine,
            "constant_offset": self.constant_offset,
        }


@dataclass(frozen=True, slots=True)
class ShortcutTarget:
    """Black-box (and optionally bit-blastable) witness-search / inversion task."""

    name: str
    in_bits: int
    out_bits: int
    eval_fn: Callable[[int], int]
    target_output: int
    bitblast_fn: Callable[[BitVecBuilder, tuple[int, ...]], tuple[int, ...]] | None = None


@dataclass(frozen=True, slots=True)
class ShortcutMethodResult:
    """Result of one shortcut attack strategy against a ``ShortcutTarget``."""

    method: str
    succeeded: bool
    witness: int | None
    evaluations: int
    elapsed_s: float
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "succeeded": self.succeeded,
            "witness": self.witness,
            "evaluations": self.evaluations,
            "elapsed_s": round(self.elapsed_s, 6),
            "details": dict(self.details),
        }


@dataclass(frozen=True, slots=True)
class ShortcutBatteryReport:
    """Aggregate report from ``run_shortcut_battery`` across all shortcut probes."""

    target_name: str
    collapsed: bool
    winning_method: str | None
    witness: int | None
    method_results: tuple[ShortcutMethodResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_name": self.target_name,
            "collapsed": self.collapsed,
            "winning_method": self.winning_method,
            "witness": self.witness,
            "method_results": [m.to_dict() for m in self.method_results],
        }


class MiniCDCL:
    """Pure-Python 1-UIP two-watched-literal CDCL SAT solver with VSIDS and Luby restarts."""

    def __init__(self, num_vars: int = 0) -> None:
        if num_vars < 0:
            raise ValueError("num_vars must be non-negative")
        self._num_vars = 0
        self._clauses: list[list[int]] = []
        self._watches: list[list[int]] = []
        self._vals: list[int] = []
        self._level: list[int] = []
        self._reason: list[int] = []
        self._phase: list[int] = []
        self._activity: list[float] = []
        self._seen: list[int] = []
        self._heap: list[int] = []
        self._heap_pos: list[int] = []

        self._trail: list[int] = []
        self._trail_lim: list[int] = []
        self._qhead = 0
        self._decision_level = 0
        self._var_inc = 1.0
        self._var_decay = 0.95
        self._seen_token = 0
        self._unsat = False
        self._propagations = 0

        for _ in range(num_vars):
            self.new_var()

    @property
    def num_vars(self) -> int:
        return self._num_vars

    @property
    def num_clauses(self) -> int:
        return len(self._clauses)

    def new_var(self) -> int:
        """Allocate a fresh 1-indexed Boolean variable and return its DIMACS index."""
        v = self._num_vars
        self._num_vars += 1
        self._watches.append([])
        self._watches.append([])
        self._vals.append(0)
        self._vals.append(0)
        self._level.append(0)
        self._reason.append(-1)
        self._phase.append(1)
        self._activity.append(0.0)
        self._seen.append(0)
        self._heap_pos.append(-1)
        self._heap_insert(v)
        return v + 1

    def add_clause(self, lits: Sequence[int]) -> bool:
        """Add a disjunction of signed DIMACS literals; return False if UNSAT at root."""
        if self._decision_level > 0:
            self._backtrack(0)
        if self._unsat:
            return False

        norm: list[int] = []
        seen_lit: set[int] = set()
        for d in lits:
            if d == 0:
                raise ValueError("DIMACS literal 0 is not permitted inside add_clause")
            var_id = abs(d)
            while self._num_vars < var_id:
                self.new_var()
            p = ((d - 1) << 1) if d > 0 else (((-d - 1) << 1) | 1)
            if (p ^ 1) in seen_lit:
                return True
            if p in seen_lit:
                continue
            val = self._vals[p]
            if val == 1:
                return True
            if val == -1:
                continue
            seen_lit.add(p)
            norm.append(p)

        if not norm:
            self._unsat = True
            return False

        for p in norm:
            self._activity[p >> 1] += 1.0
            if self._heap_pos[p >> 1] != -1:
                self._heap_up(self._heap_pos[p >> 1])

        if len(norm) == 1:
            self._enqueue(norm[0], -1)
            if self._propagate() != -1:
                self._unsat = True
                return False
            return True

        cid = len(self._clauses)
        self._clauses.append(norm)
        self._watches[norm[0]].append(cid)
        self._watches[norm[1]].append(cid)
        return True

    def solve(
        self,
        *,
        max_conflicts: int = 20_000,
        time_limit_s: float = 2.0,
    ) -> CdclResult:
        """Run 1-UIP CDCL search within conflict and wall-clock budgets."""
        t0 = time.perf_counter()
        self._backtrack(0)
        self._propagations = 0
        conflicts = 0

        if self._unsat or self._propagate() != -1:
            self._unsat = True
            return CdclResult(
                status="UNSAT",
                model=None,
                conflicts=0,
                propagations=self._propagations,
                elapsed_s=time.perf_counter() - t0,
            )

        luby_unit = 64
        restart_idx = 0
        conflicts_until_restart = luby_unit * _luby(restart_idx)

        while True:
            conflict_cid = self._propagate()
            if conflict_cid != -1:
                conflicts += 1
                conflicts_until_restart -= 1
                if self._decision_level == 0:
                    self._unsat = True
                    return CdclResult(
                        status="UNSAT",
                        model=None,
                        conflicts=conflicts,
                        propagations=self._propagations,
                        elapsed_s=time.perf_counter() - t0,
                    )

                learnt, bt_level = self._analyze_conflict(conflict_cid)
                self._var_inc /= self._var_decay
                self._backtrack(bt_level)

                if len(learnt) == 1:
                    self._enqueue(learnt[0], -1)
                else:
                    learnt_cid = len(self._clauses)
                    self._clauses.append(learnt)
                    self._watches[learnt[0]].append(learnt_cid)
                    self._watches[learnt[1]].append(learnt_cid)
                    self._enqueue(learnt[0], learnt_cid)

                if conflicts >= max_conflicts or (
                    (conflicts & 31) == 0 and (time.perf_counter() - t0) >= time_limit_s
                ):
                    self._backtrack(0)
                    return CdclResult(
                        status="BUDGET_EXCEEDED",
                        model=None,
                        conflicts=conflicts,
                        propagations=self._propagations,
                        elapsed_s=time.perf_counter() - t0,
                    )
            else:
                if (time.perf_counter() - t0) >= time_limit_s:
                    self._backtrack(0)
                    return CdclResult(
                        status="BUDGET_EXCEEDED",
                        model=None,
                        conflicts=conflicts,
                        propagations=self._propagations,
                        elapsed_s=time.perf_counter() - t0,
                    )

                if conflicts_until_restart <= 0 and self._decision_level > 0:
                    self._backtrack(0)
                    restart_idx += 1
                    conflicts_until_restart = luby_unit * _luby(restart_idx)

                branch_lit = self._pick_branch_lit()
                if branch_lit == -1:
                    model = {v + 1: (self._vals[v << 1] == 1) for v in range(self._num_vars)}
                    self._backtrack(0)
                    return CdclResult(
                        status="SAT",
                        model=model,
                        conflicts=conflicts,
                        propagations=self._propagations,
                        elapsed_s=time.perf_counter() - t0,
                    )

                self._trail_lim.append(len(self._trail))
                self._decision_level += 1
                self._enqueue(branch_lit, -1)

    def _enqueue(self, lit: int, reason_cid: int) -> None:
        v = lit >> 1
        self._vals[lit] = 1
        self._vals[lit ^ 1] = -1
        self._level[v] = self._decision_level
        self._reason[v] = reason_cid
        self._trail.append(lit)

    def _propagate(self) -> int:
        clauses = self._clauses
        watches = self._watches
        vals = self._vals
        trail = self._trail

        while self._qhead < len(trail):
            p = trail[self._qhead]
            self._qhead += 1
            self._propagations += 1
            false_lit = p ^ 1
            ws = watches[false_lit]
            i = 0
            j = 0
            n_ws = len(ws)
            while i < n_ws:
                cid = ws[i]
                i += 1
                clause = clauses[cid]
                if clause[0] == false_lit:
                    clause[0], clause[1] = clause[1], false_lit
                first = clause[0]
                first_val = vals[first]
                if first_val == 1:
                    ws[j] = cid
                    j += 1
                    continue

                for k in range(2, len(clause)):
                    cand = clause[k]
                    if vals[cand] != -1:
                        clause[1] = cand
                        clause[k] = false_lit
                        watches[cand].append(cid)
                        break
                else:
                    ws[j] = cid
                    j += 1
                    if first_val == -1:
                        while i < n_ws:
                            ws[j] = ws[i]
                            j += 1
                            i += 1
                        del ws[j:]
                        return cid
                    self._enqueue(first, cid)
            del ws[j:]
        return -1

    def _analyze_conflict(self, conflict_cid: int) -> tuple[list[int], int]:
        self._seen_token += 1
        token = self._seen_token
        seen = self._seen
        level = self._level
        reason = self._reason
        clauses = self._clauses
        cur_level = self._decision_level

        learnt: list[int] = [0]
        path_c = 0
        p = -1
        cid = conflict_cid
        trail_idx = len(self._trail) - 1

        while True:
            clause = clauses[cid]
            for q in clause:
                if q == p:
                    continue
                v = q >> 1
                lv = level[v]
                if lv == 0 or seen[v] == token:
                    continue
                seen[v] = token
                self._bump_var(v)
                if lv == cur_level:
                    path_c += 1
                else:
                    learnt.append(q)

            while seen[self._trail[trail_idx] >> 1] != token:
                trail_idx -= 1
            p = self._trail[trail_idx]
            trail_idx -= 1
            seen[p >> 1] = 0
            path_c -= 1
            if path_c == 0:
                break
            cid = reason[p >> 1]

        learnt[0] = p ^ 1

        # Recursive 1-UIP learned clause minimization
        if len(learnt) > 2:
            abstract_mask = 0
            for q in learnt[1:]:
                abstract_mask |= 1 << (level[q >> 1] & 31)
            write_idx = 1
            for read_idx in range(1, len(learnt)):
                lit = learnt[read_idx]
                if not self._lit_redundant(lit, abstract_mask, token):
                    learnt[write_idx] = lit
                    write_idx += 1
            del learnt[write_idx:]

        if len(learnt) == 1:
            return learnt, 0

        max_idx = 1
        bt_level = level[learnt[1] >> 1]
        for idx in range(2, len(learnt)):
            lv = level[learnt[idx] >> 1]
            if lv > bt_level:
                bt_level = lv
                max_idx = idx
        learnt[1], learnt[max_idx] = learnt[max_idx], learnt[1]
        return learnt, bt_level

    def _lit_redundant(self, lit: int, abstract_mask: int, token: int) -> bool:
        reason = self._reason
        if reason[lit >> 1] == -1:
            return False
        clauses = self._clauses
        level = self._level
        seen = self._seen
        stack = [lit]
        temp_marked: list[int] = []

        while stack:
            curr = stack.pop()
            r_clause = clauses[reason[curr >> 1]]
            implied = curr ^ 1
            for q in r_clause:
                if q == implied:
                    continue
                qv = q >> 1
                qlv = level[qv]
                if qlv == 0 or seen[qv] == token:
                    continue
                if reason[qv] != -1 and ((1 << (qlv & 31)) & abstract_mask) != 0:
                    seen[qv] = token
                    temp_marked.append(qv)
                    stack.append(q)
                else:
                    for mv in temp_marked:
                        seen[mv] = 0
                    return False
        return True

    def _backtrack(self, bt_level: int) -> None:
        if self._decision_level <= bt_level:
            return
        cut = self._trail_lim[bt_level]
        vals = self._vals
        reason = self._reason
        phase = self._phase
        for idx in range(len(self._trail) - 1, cut - 1, -1):
            lit = self._trail[idx]
            v = lit >> 1
            vals[lit] = 0
            vals[lit ^ 1] = 0
            reason[v] = -1
            phase[v] = lit & 1
            if self._heap_pos[v] == -1:
                self._heap_insert(v)
        del self._trail[cut:]
        del self._trail_lim[bt_level:]
        self._qhead = cut
        self._decision_level = bt_level

    def _pick_branch_lit(self) -> int:
        vals = self._vals
        while self._heap:
            v = self._heap_pop()
            if vals[v << 1] == 0:
                return (v << 1) | self._phase[v]
        return -1

    def _bump_var(self, v: int) -> None:
        self._activity[v] += self._var_inc
        if self._activity[v] > 1e100:
            for i in range(self._num_vars):
                self._activity[i] *= 1e-100
            self._var_inc *= 1e-100
        pos = self._heap_pos[v]
        if pos != -1:
            self._heap_up(pos)

    def _heap_insert(self, v: int) -> None:
        pos = len(self._heap)
        self._heap.append(v)
        self._heap_pos[v] = pos
        self._heap_up(pos)

    def _heap_pop(self) -> int:
        top = self._heap[0]
        last = self._heap.pop()
        self._heap_pos[top] = -1
        if self._heap:
            self._heap[0] = last
            self._heap_pos[last] = 0
            self._heap_down(0)
        return top

    def _heap_up(self, idx: int) -> None:
        heap = self._heap
        pos = self._heap_pos
        act = self._activity
        v = heap[idx]
        v_act = act[v]
        while idx > 0:
            parent = (idx - 1) >> 1
            pv = heap[parent]
            if act[pv] >= v_act:
                break
            heap[idx] = pv
            pos[pv] = idx
            idx = parent
        heap[idx] = v
        pos[v] = idx

    def _heap_down(self, idx: int) -> None:
        heap = self._heap
        pos = self._heap_pos
        act = self._activity
        n = len(heap)
        v = heap[idx]
        v_act = act[v]
        while True:
            left = (idx << 1) + 1
            if left >= n:
                break
            right = left + 1
            best = left
            if right < n and act[heap[right]] > act[heap[left]]:
                best = right
            bv = heap[best]
            if v_act >= act[bv]:
                break
            heap[idx] = bv
            pos[bv] = idx
            idx = best
        heap[idx] = v
        pos[v] = idx


class BitVecBuilder:
    """LSB-first Tseitin bit-vector circuit compiler backed by ``MiniCDCL``."""

    def __init__(self, solver: MiniCDCL | None = None) -> None:
        self.solver = MiniCDCL() if solver is None else solver
        self._true_lit = self.solver.new_var()
        self.solver.add_clause([self._true_lit])
        self._false_lit = -self._true_lit

    def const(self, val: int, width: int) -> tuple[int, ...]:
        """Encode an integer constant as an LSB-first tuple of ``width`` literals."""
        _require_positive_width(width)
        return tuple(self._true_lit if ((val >> i) & 1) else self._false_lit for i in range(width))

    def input_bits(self, width: int) -> tuple[int, ...]:
        """Allocate ``width`` fresh unconstrained input variables (LSB-first)."""
        _require_positive_width(width)
        return tuple(self.solver.new_var() for _ in range(width))

    def not_bits(self, a: Sequence[int]) -> tuple[int, ...]:
        """Bitwise NOT (zero extra variables or clauses)."""
        _require_positive_width(len(a))
        return tuple(-lit for lit in a)

    def xor_bits(self, a: Sequence[int], b: Sequence[int]) -> tuple[int, ...]:
        """Bitwise XOR with constant folding."""
        _require_same_width(a, b)
        return tuple(self._xor2(la, lb) for la, lb in zip(a, b, strict=True))

    def and_bits(self, a: Sequence[int], b: Sequence[int]) -> tuple[int, ...]:
        """Bitwise AND with constant folding."""
        _require_same_width(a, b)
        return tuple(self._and2(la, lb) for la, lb in zip(a, b, strict=True))

    def or_bits(self, a: Sequence[int], b: Sequence[int]) -> tuple[int, ...]:
        """Bitwise OR via De Morgan reduction."""
        _require_same_width(a, b)
        return tuple(-self._and2(-la, -lb) for la, lb in zip(a, b, strict=True))

    def shl(self, a: Sequence[int], shift: int) -> tuple[int, ...]:
        """Logical shift left by ``shift`` bit positions (zero-filling LSBs)."""
        if shift < 0:
            raise ValueError("shift must be non-negative")
        w = len(a)
        _require_positive_width(w)
        if shift == 0:
            return tuple(a)
        if shift >= w:
            return (self._false_lit,) * w
        return (self._false_lit,) * shift + tuple(a[: w - shift])

    def lshr(self, a: Sequence[int], shift: int) -> tuple[int, ...]:
        """Logical shift right by ``shift`` bit positions (zero-filling MSBs)."""
        if shift < 0:
            raise ValueError("shift must be non-negative")
        w = len(a)
        _require_positive_width(w)
        if shift == 0:
            return tuple(a)
        if shift >= w:
            return (self._false_lit,) * w
        return tuple(a[shift:]) + (self._false_lit,) * shift

    def rotl(self, a: Sequence[int], shift: int) -> tuple[int, ...]:
        """Circular rotate left over ``len(a)`` bits."""
        w = len(a)
        _require_positive_width(w)
        s = shift % w
        if s == 0:
            return tuple(a)
        return tuple(a[(i - s) % w] for i in range(w))

    def rotr(self, a: Sequence[int], shift: int) -> tuple[int, ...]:
        """Circular rotate right over ``len(a)`` bits."""
        w = len(a)
        _require_positive_width(w)
        s = shift % w
        if s == 0:
            return tuple(a)
        return tuple(a[(i + s) % w] for i in range(w))

    def add_mod2w(self, a: Sequence[int], b: Sequence[int]) -> tuple[int, ...]:
        """Ripple-carry modular addition ``(a + b) mod 2^w``."""
        _require_same_width(a, b)
        w = len(a)
        out: list[int] = []
        carry = self._false_lit
        for i in range(w):
            ai = a[i]
            bi = b[i]
            out.append(self._xor3(ai, bi, carry))
            if i + 1 < w:
                carry = self._maj3(ai, bi, carry)
        return tuple(out)

    def assert_equal(self, a: Sequence[int], b: Sequence[int]) -> None:
        """Constrain bit-vector ``a`` to equal bit-vector ``b``."""
        _require_same_width(a, b)
        for la, lb in zip(a, b, strict=True):
            if la == lb:
                continue
            if lb == self._true_lit:
                self.solver.add_clause([la])
            elif lb == self._false_lit:
                self.solver.add_clause([-la])
            elif la == self._true_lit:
                self.solver.add_clause([lb])
            elif la == self._false_lit:
                self.solver.add_clause([-lb])
            else:
                self.solver.add_clause([-la, lb])
                self.solver.add_clause([la, -lb])

    def decode_int(self, bits: Sequence[int], model: Mapping[int, bool]) -> int:
        """Decode an LSB-first literal vector to a non-negative Python int from a SAT model."""
        acc = 0
        for idx, lit in enumerate(bits):
            var_val = model[abs(lit)]
            bit_true = var_val if lit > 0 else (not var_val)
            if bit_true:
                acc |= 1 << idx
        return acc

    def _xor2(self, a: int, b: int) -> int:
        if a == self._false_lit:
            return b
        if b == self._false_lit:
            return a
        if a == self._true_lit:
            return -b
        if b == self._true_lit:
            return -a
        if a == b:
            return self._false_lit
        if a == -b:
            return self._true_lit
        z = self.solver.new_var()
        self.solver.add_clause([-a, -b, -z])
        self.solver.add_clause([a, b, -z])
        self.solver.add_clause([a, -b, z])
        self.solver.add_clause([-a, b, z])
        return z

    def _xor3(self, a: int, b: int, c: int) -> int:
        if (
            a in {self._true_lit, self._false_lit}
            or b in {self._true_lit, self._false_lit}
            or c in {self._true_lit, self._false_lit}
            or abs(a) == abs(b)
            or abs(a) == abs(c)
            or abs(b) == abs(c)
        ):
            return self._xor2(self._xor2(a, b), c)
        z = self.solver.new_var()
        self.solver.add_clause([-a, -b, -c, z])
        self.solver.add_clause([-a, b, c, z])
        self.solver.add_clause([a, -b, c, z])
        self.solver.add_clause([a, b, -c, z])
        self.solver.add_clause([a, b, c, -z])
        self.solver.add_clause([a, -b, -c, -z])
        self.solver.add_clause([-a, b, -c, -z])
        self.solver.add_clause([-a, -b, c, -z])
        return z

    def _and2(self, a: int, b: int) -> int:
        if a == self._false_lit or b == self._false_lit or a == -b:
            return self._false_lit
        if a == self._true_lit:
            return b
        if b == self._true_lit or a == b:
            return a
        z = self.solver.new_var()
        self.solver.add_clause([-z, a])
        self.solver.add_clause([-z, b])
        self.solver.add_clause([z, -a, -b])
        return z

    def _maj3(self, a: int, b: int, c: int) -> int:
        if a == self._false_lit:
            return self._and2(b, c)
        if b == self._false_lit:
            return self._and2(a, c)
        if c == self._false_lit:
            return self._and2(a, b)
        if a == self._true_lit:
            return -self._and2(-b, -c)
        if b == self._true_lit:
            return -self._and2(-a, -c)
        if c == self._true_lit:
            return -self._and2(-a, -b)
        if a in (b, c):
            return a
        if b == c:
            return b
        if a == -b:
            return c
        if a == -c:
            return b
        if b == -c:
            return a
        cout = self.solver.new_var()
        self.solver.add_clause([-a, -b, cout])
        self.solver.add_clause([-a, -c, cout])
        self.solver.add_clause([-b, -c, cout])
        self.solver.add_clause([a, b, -cout])
        self.solver.add_clause([a, c, -cout])
        self.solver.add_clause([b, c, -cout])
        return cout


def probe_gf2_linearity(
    fn: Callable[[int], int],
    in_bits: int,
    out_bits: int,
    *,
    samples: int = 256,
    seed: int = 0,
) -> Gf2LinearityReport:
    """Detect GF(2)-affine output bits/subspaces and recover exact affine matrix rows."""
    if in_bits <= 0 or out_bits <= 0:
        raise ValueError("in_bits and out_bits must be positive")
    if samples < 16:
        raise ValueError("samples must be >= 16")

    in_mask = (1 << in_bits) - 1
    out_mask = (1 << out_bits) - 1
    rng = random.Random(seed)

    memo: dict[int, int] = {}
    f0 = fn(0) & out_mask
    memo[0] = f0

    def eval_g(x: int) -> int:
        xm = x & in_mask
        cached = memo.get(xm)
        if cached is not None:
            return cached ^ f0
        fx = fn(xm) & out_mask
        memo[xm] = fx
        return fx ^ f0

    # 1. Evaluate unit basis vectors so full-rank input recovery is deterministic
    for bit_idx in range(in_bits):
        eval_g(1 << bit_idx)

    # 2. BLR quadruple checks: f(0) ^ f(x) ^ f(y) ^ f(x ^ y) == 0
    target_total = max(samples, in_bits + 48)
    holdout_budget = max(16, min(48, target_total // 6))
    train_target = max(in_bits + 16, target_total - holdout_budget)

    non_affine_mask = 0
    error_vectors: list[int] = []

    blr_iters = 0
    max_blr_iters = max(16, (train_target - len(memo)) // 2 + 16)
    while len(memo) < train_target and blr_iters < max_blr_iters:
        blr_iters += 1
        x = rng.getrandbits(in_bits)
        y = rng.getrandbits(in_bits)
        disc = eval_g(x) ^ eval_g(y) ^ eval_g(x ^ y)
        if disc != 0:
            non_affine_mask |= disc
            error_vectors.append(disc)

    # 3. Bit-packed GF(2) RREF over all collected [x | g(x)] rows
    packed_rows = [(x << out_bits) | (fx ^ f0) for x, fx in memo.items() if x != 0]
    pivot_for_col: dict[int, int] = {}
    piv = 0
    n_rows = len(packed_rows)

    for col in range(in_bits):
        col_bit = 1 << (out_bits + col)
        sel = -1
        for r in range(piv, n_rows):
            if packed_rows[r] & col_bit:
                sel = r
                break
        if sel == -1:
            continue
        if sel != piv:
            packed_rows[piv], packed_rows[sel] = packed_rows[sel], packed_rows[piv]
        piv_val = packed_rows[piv]
        for r in range(n_rows):
            if r != piv and (packed_rows[r] & col_bit):
                packed_rows[r] ^= piv_val
        pivot_for_col[col] = piv
        piv += 1

    # Extract candidate matrix rows M[j] (length out_bits, each an in_bits-bit mask)
    col_outputs = [
        (packed_rows[pivot_for_col[col]] & out_mask) if col in pivot_for_col else 0
        for col in range(in_bits)
    ]
    candidate_rows = [0] * out_bits
    for col, col_out in enumerate(col_outputs):
        if col_out == 0:
            continue
        bit_in = 1 << col
        rem = col_out
        while rem:
            lsb = rem & -rem
            j = lsb.bit_length() - 1
            candidate_rows[j] |= bit_in
            rem ^= lsb

    for r in range(piv, n_rows):
        err = packed_rows[r] & out_mask
        if err != 0:
            non_affine_mask |= err
            error_vectors.append(err)

    # 4. Held-out random sample verification against recovered affine model
    for _ in range(holdout_budget):
        xh = rng.getrandbits(in_bits)
        actual_g = eval_g(xh)
        pred_g = 0
        for j in range(out_bits):
            if ((candidate_rows[j] & xh).bit_count() & 1) != 0:
                pred_g |= 1 << j
        diff = actual_g ^ pred_g
        if diff != 0:
            non_affine_mask |= diff
            error_vectors.append(diff)

    affine_bits = tuple(j for j in range(out_bits) if not ((non_affine_mask >> j) & 1))
    verified_rows = tuple(
        candidate_rows[j] if not ((non_affine_mask >> j) & 1) else 0 for j in range(out_bits)
    )
    error_rank = _gf2_vector_rank(error_vectors, out_bits)
    affine_comb_rank = max(len(affine_bits), out_bits - error_rank)

    return Gf2LinearityReport(
        in_bits=in_bits,
        out_bits=out_bits,
        samples_evaluated=len(memo),
        affine_output_bits=affine_bits,
        affine_combination_rank=affine_comb_rank,
        is_fully_affine=(len(affine_bits) == out_bits),
        constant_offset=f0,
        matrix_rows=verified_rows,
    )


def run_shortcut_battery(
    target: ShortcutTarget,
    *,
    max_evals: int = 8192,
    gf2_samples: int = 256,
    cdcl_max_conflicts: int = 20_000,
    cdcl_time_limit_s: float = 2.0,
    seed: int = 0,
) -> ShortcutBatteryReport:
    """Run boundary, GF(2), random/bit-flip, and optional CDCL bit-blast shortcut probes."""
    if target.in_bits <= 0 or target.out_bits <= 0:
        raise ValueError("ShortcutTarget in_bits and out_bits must be positive")
    if max_evals < 0:
        raise ValueError("max_evals must be non-negative")

    in_mask = (1 << target.in_bits) - 1
    out_mask = (1 << target.out_bits) - 1
    goal = target.target_output & out_mask

    results: list[ShortcutMethodResult] = []
    winning_method: str | None = None
    winning_witness: int | None = None

    def record(res: ShortcutMethodResult) -> None:
        nonlocal winning_method, winning_witness
        results.append(res)
        if res.succeeded and winning_method is None:
            winning_method = res.method
            winning_witness = res.witness

    # 1. Constant and structured boundary probe
    t0 = time.perf_counter()
    b_cands = _boundary_candidates(target.in_bits)
    b_evals = 0
    b_witness: int | None = None
    for cand in b_cands:
        b_evals += 1
        if (target.eval_fn(cand) & out_mask) == goal:
            b_witness = cand
            break
    record(
        ShortcutMethodResult(
            method="boundary_probe",
            succeeded=(b_witness is not None),
            witness=b_witness,
            evaluations=b_evals,
            elapsed_s=time.perf_counter() - t0,
            details={"candidates_tested": b_evals},
        )
    )

    # 2. GF(2) affine linearity probe and exact preimage solver
    t0 = time.perf_counter()
    gf2_report = probe_gf2_linearity(
        target.eval_fn,
        target.in_bits,
        target.out_bits,
        samples=gf2_samples,
        seed=seed,
    )
    gf2_evals = gf2_report.samples_evaluated
    gf2_witness: int | None = None
    if gf2_report.is_fully_affine:
        cand_x = gf2_report.solve_preimage(goal)
        if cand_x is not None:
            gf2_evals += 1
            if (target.eval_fn(cand_x & in_mask) & out_mask) == goal:
                gf2_witness = cand_x & in_mask
    record(
        ShortcutMethodResult(
            method="gf2_affine",
            succeeded=(gf2_witness is not None),
            witness=gf2_witness,
            evaluations=gf2_evals,
            elapsed_s=time.perf_counter() - t0,
            details={
                "is_fully_affine": gf2_report.is_fully_affine,
                "affine_output_bit_count": len(gf2_report.affine_output_bits),
                "affine_combination_rank": gf2_report.affine_combination_rank,
            },
        )
    )

    # 3. Budgeted random + greedy 1-bit-flip hill-climbing fuzzer
    t0 = time.perf_counter()
    f_witness, f_evals, best_dist = _run_bitflip_fuzzer(
        target.eval_fn,
        in_bits=target.in_bits,
        out_mask=out_mask,
        goal=goal,
        max_evals=max_evals,
        seed=seed + 1,
    )
    record(
        ShortcutMethodResult(
            method="random_fuzzer",
            succeeded=(f_witness is not None),
            witness=f_witness,
            evaluations=f_evals,
            elapsed_s=time.perf_counter() - t0,
            details={"min_hamming_distance": best_dist},
        )
    )

    # 4. MiniCDCL bit-blasted symbolic preimage search (when bitblast_fn is provided)
    if target.bitblast_fn is not None:
        t0 = time.perf_counter()
        bv = BitVecBuilder()
        in_lits = bv.input_bits(target.in_bits)
        out_lits = target.bitblast_fn(bv, in_lits)
        if len(out_lits) != target.out_bits:
            raise ValueError(
                f"bitblast_fn returned {len(out_lits)} bits, expected out_bits={target.out_bits}"
            )
        bv.assert_equal(out_lits, bv.const(goal, target.out_bits))
        cdcl_res = bv.solver.solve(
            max_conflicts=cdcl_max_conflicts,
            time_limit_s=cdcl_time_limit_s,
        )
        cdcl_evals = 0
        cdcl_witness: int | None = None
        if cdcl_res.status == "SAT" and cdcl_res.model is not None:
            cand_w = bv.decode_int(in_lits, cdcl_res.model) & in_mask
            cdcl_evals = 1
            if (target.eval_fn(cand_w) & out_mask) == goal:
                cdcl_witness = cand_w
        record(
            ShortcutMethodResult(
                method="cdcl_bitblast",
                succeeded=(cdcl_witness is not None),
                witness=cdcl_witness,
                evaluations=cdcl_evals,
                elapsed_s=time.perf_counter() - t0,
                details={
                    "cdcl_status": cdcl_res.status,
                    "conflicts": cdcl_res.conflicts,
                    "propagations": cdcl_res.propagations,
                    "num_vars": bv.solver.num_vars,
                    "num_clauses": bv.solver.num_clauses,
                },
            )
        )

    return ShortcutBatteryReport(
        target_name=target.name,
        collapsed=(winning_method is not None),
        winning_method=winning_method,
        witness=winning_witness,
        method_results=tuple(results),
    )


def _luby(idx: int) -> int:
    """Return 0-indexed Luby restart multiplier (1, 1, 2, 1, 1, 2, 4, ...)."""
    size = 1
    seq = 0
    while size < idx + 1:
        seq += 1
        size = (size << 1) + 1
    while size - 1 != idx:
        size = (size - 1) >> 1
        seq -= 1
        idx %= size
    return 1 << seq


def _require_positive_width(width: int) -> None:
    if width <= 0:
        raise ValueError(f"bit-vector width must be positive, got {width}")


def _require_same_width(a: Sequence[int], b: Sequence[int]) -> None:
    _require_positive_width(len(a))
    if len(a) != len(b):
        raise ValueError(f"bit-vector width mismatch: {len(a)} != {len(b)}")


def _gf2_vector_rank(vectors: Sequence[int], num_bits: int) -> int:
    basis: list[int] = []
    for vec in vectors:
        cur = vec & ((1 << num_bits) - 1)
        for b in basis:
            msb = b.bit_length() - 1
            if (cur >> msb) & 1:
                cur ^= b
        if cur != 0:
            basis.append(cur)
            basis.sort(reverse=True)
    return len(basis)


def _gf2_solve_linear_system(
    matrix_rows: Sequence[int],
    rhs: int,
    in_bits: int,
    out_bits: int,
) -> int | None:
    """Solve ``M x == rhs`` over GF(2) using bit-packed row-echelon elimination."""
    aug_rows = [((matrix_rows[j] << 1) | ((rhs >> j) & 1)) for j in range(out_bits)]
    pivot_cols: list[int] = []
    piv = 0
    m = len(aug_rows)

    for col in range(in_bits):
        bit = 1 << (col + 1)
        sel = -1
        for r in range(piv, m):
            if aug_rows[r] & bit:
                sel = r
                break
        if sel == -1:
            continue
        if sel != piv:
            aug_rows[piv], aug_rows[sel] = aug_rows[sel], aug_rows[piv]
        piv_val = aug_rows[piv]
        for r in range(m):
            if r != piv and (aug_rows[r] & bit):
                aug_rows[r] ^= piv_val
        pivot_cols.append(col)
        piv += 1

    for r in range(piv, m):
        if aug_rows[r] == 1:
            return None

    sol = 0
    for r, col in enumerate(pivot_cols):
        if aug_rows[r] & 1:
            sol |= 1 << col
    return sol


def _boundary_candidates(in_bits: int) -> tuple[int, ...]:
    mask = (1 << in_bits) - 1
    seen: set[int] = set()
    ordered: list[int] = []

    def push(val: int) -> None:
        v = val & mask
        if v not in seen:
            seen.add(v)
            ordered.append(v)

    push(0)
    push(1)
    push(2)
    push(mask)
    push(mask ^ 1)

    for i in range(in_bits):
        push(1 << i)
        push(mask ^ (1 << i))
        push((1 << (i + 1)) - 1)

    # Alternating bitmasks (0x55.., 0xAA.., 0x33.., 0xCC.., 0x0F.., 0xF0..)
    alt_55 = 0
    alt_33 = 0
    alt_0f = 0
    for i in range(0, in_bits, 2):
        alt_55 |= 1 << i
    for i in range(0, in_bits, 4):
        alt_33 |= 3 << i
    for i in range(0, in_bits, 8):
        alt_0f |= 0x0F << i
    for pat in (alt_55, ~alt_55, alt_33, ~alt_33, alt_0f, ~alt_0f):
        push(pat)

    return tuple(ordered)


def _run_bitflip_fuzzer(
    eval_fn: Callable[[int], int],
    *,
    in_bits: int,
    out_mask: int,
    goal: int,
    max_evals: int,
    seed: int,
) -> tuple[int | None, int, int]:
    if max_evals == 0:
        return None, 0, out_mask.bit_count() + 1

    in_mask = (1 << in_bits) - 1
    rng = random.Random(seed)
    evals = 0
    best_dist = out_mask.bit_count() + 1

    while evals < max_evals:
        curr = rng.getrandbits(in_bits) & in_mask
        out = eval_fn(curr) & out_mask
        evals += 1
        dist = (out ^ goal).bit_count()
        if dist < best_dist:
            best_dist = dist
        if dist == 0:
            return curr, evals, 0

        # Local 1-bit flip hill climb for half the remaining budget or until local minimum
        improved = True
        while improved and evals < max_evals:
            improved = False
            start_bit = rng.randrange(in_bits)
            for offset in range(in_bits):
                if evals >= max_evals:
                    break
                bit = (start_bit + offset) % in_bits
                neighbor = curr ^ (1 << bit)
                n_out = eval_fn(neighbor) & out_mask
                evals += 1
                n_dist = (n_out ^ goal).bit_count()
                if n_dist < best_dist:
                    best_dist = n_dist
                if n_dist == 0:
                    return neighbor, evals, 0
                if n_dist < dist:
                    curr = neighbor
                    dist = n_dist
                    improved = True
                    break

    return None, evals, best_dist
