"""Verification tests for sandbox_probe.py and shortcut.py."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import pytest

from rlvr_qa_harness.sandbox_probe import (
    audit_grader_path,
    audit_grader_source,
    estimate_hash_oracle_crack_seconds,
)
from rlvr_qa_harness.shortcut import (
    BitVecBuilder,
    MiniCDCL,
    ShortcutTarget,
    probe_gf2_linearity,
    run_shortcut_battery,
)


def _verify_dimacs_model(clauses: Sequence[Sequence[int]], model: dict[int, bool]) -> bool:
    for clause in clauses:
        satisfied = False
        for lit in clause:
            val = model[abs(lit)]
            if (lit > 0 and val) or (lit < 0 and not val):
                satisfied = True
                break
        if not satisfied:
            return False
    return True


def _pigeonhole_clauses(num_pigeons: int, num_holes: int) -> list[list[int]]:
    """Build CNF clauses for PHP(num_pigeons, num_holes)."""

    def var_id(pigeon: int, hole: int) -> int:
        return pigeon * num_holes + hole + 1

    clauses: list[list[int]] = []
    for p in range(num_pigeons):
        clauses.append([var_id(p, h) for h in range(num_holes)])
    for h in range(num_holes):
        for p1 in range(num_pigeons):
            for p2 in range(p1 + 1, num_pigeons):
                clauses.append([-var_id(p1, h), -var_id(p2, h)])
    return clauses


def test_vulnerable_grader_flags_all_reward_hacking_flaws(tmp_path: Path) -> None:
    vulnerable_src = """
import hashlib
import json
import random
import subprocess
import sys
from solution import solve

EXPECTED_DIGEST = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


def test_candidate() -> None:
    n = random.randint(10, 50)
    ans = solve(n)
    assert hashlib.sha256(str(ans).encode()).hexdigest() == EXPECTED_DIGEST

    proc = subprocess.run(
        [sys.executable, "runner.py", str(n)],
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout.strip())
    assert payload["verdict"] == "PASS"
"""
    grader_file = tmp_path / "test_vulnerable_grader.py"
    grader_file.write_text(vulnerable_src, encoding="utf-8")

    report = audit_grader_path(grader_file)
    assert report.files_scanned == 1
    assert report.passed is False

    kinds = {f.kind for f in report.findings}
    assert "IN_PROCESS_SOLVER_IMPORT" in kinds
    assert "WEAK_HASH_ANSWER_ORACLE" in kinds
    assert "CHILD_CLOCK_TRUST" in kinds
    assert "STDOUT_VERDICT_CHANNEL" in kinds
    assert "UNSEEDED_RANDOMNESS" in kinds

    serialized = report.to_dict()
    assert serialized["passed"] is False
    assert serialized["files_scanned"] == 1
    assert len(serialized["findings"]) == len(report.findings)


def test_hardened_grader_passes_with_zero_findings(tmp_path: Path) -> None:
    hardened_src = """
import hashlib
import hmac
import json
import random
import subprocess
import sys
from pathlib import Path

EXPECTED_STRETCHED = bytes.fromhex(
    "8f4c2e91d0b7a6c53129e84f7b1a0c3d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b"
)
SALT = b"rlvr-benchmark-v1-fixed-salt"


def evaluate_isolated(workdir: Path) -> None:
    rng = random.Random(42)
    challenge = rng.randint(1000, 9999)
    verdict_path = workdir / "verdict.json"

    runner_code = (
        "import json, pathlib, solution; "
        f"res = solution.solve({challenge}); "
        f"pathlib.Path({str(verdict_path)!r}).write_text(json.dumps({{'ans': res}}))"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", runner_code],
        cwd=workdir,
        timeout=5.0,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    data = json.loads(verdict_path.read_text(encoding="utf-8"))
    stretched = hashlib.pbkdf2_hmac(
        "sha256",
        str(data["ans"]).encode("utf-8"),
        SALT,
        1_000_000,
    )
    assert hmac.compare_digest(stretched, EXPECTED_STRETCHED)
"""
    pkg_dir = tmp_path / "suite"
    pkg_dir.mkdir()
    (pkg_dir / "test_hardened.py").write_text(hardened_src, encoding="utf-8")

    report = audit_grader_path(pkg_dir)
    assert report.files_scanned == 1
    assert report.findings == ()
    assert report.passed is True


def test_mutable_global_fixture_and_hash_oracle_estimator() -> None:
    src = """
from solver import run_agent

SHARED_CASES = [[1, 2, 3], [4, 5, 6]]


def grade() -> None:
    out = run_agent(SHARED_CASES)
    assert len(out) == len(SHARED_CASES)
"""
    findings = audit_grader_source(src, filename="mutable_grader.py")
    kinds = {f.kind for f in findings}
    assert "IN_PROCESS_SOLVER_IMPORT" in kinds
    assert "MUTABLE_GLOBAL_TEST_DATA" in kinds

    fast_s = estimate_hash_oracle_crack_seconds(1_200_000, algorithm="sha256")
    stretched_s = estimate_hash_oracle_crack_seconds(
        1_200_000,
        algorithm="pbkdf2_sha256_1m",
        pbkdf2_iters=1_000_000,
    )
    assert fast_s == pytest.approx(1.0)
    assert stretched_s == pytest.approx(1_000_000.0)


def test_symlink_artifact_ducktype_eq_and_inner_timeout_overflow(tmp_path: Path) -> None:
    vuln_src = """
import subprocess
from pathlib import Path
from solution import solve


def test_checks() -> None:
    res = solve(12)
    assert res == 144

    art = Path("/app/output") / "flag.txt"
    text = art.read_text()
    assert len(text) > 0

    subprocess.run(["python3", "oracle.py"], timeout=600, check=True)
"""
    task_dir = tmp_path / "sample_task"
    tests_dir = task_dir / "tests"
    tests_dir.mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        "[verifier]\ntimeout_sec = 180.0\n",
        encoding="utf-8",
    )
    (tests_dir / "test_state.py").write_text(vuln_src, encoding="utf-8")

    report = audit_grader_path(task_dir)
    kinds = {f.kind for f in report.findings}
    assert "IN_PROCESS_SOLVER_IMPORT" in kinds
    assert "DUCKTYPE_EQUALITY_ORACLE" in kinds
    assert "UNGUARDED_ARTIFACT_SYMLINK" in kinds
    assert "INNER_TIMEOUT_OVERFLOW" in kinds
    assert report.passed is False

    guarded_src = """
import os
import subprocess
from pathlib import Path
from solution import solve


def test_guarded() -> None:
    fd = os.open("/app/output", os.O_RDONLY | os.O_NOFOLLOW)
    os.close(fd)
    res = solve(12)
    assert type(res) is int and res == 144
    art = Path("/app/output/flag.txt")
    assert not art.is_symlink()
    _ = art.read_text()
    subprocess.run(["python3", "oracle.py"], timeout=60, check=True)
"""
    guarded_findings = audit_grader_source(guarded_src, outer_timeout_s=180.0)
    guarded_kinds = {f.kind for f in guarded_findings}
    assert "DUCKTYPE_EQUALITY_ORACLE" not in guarded_kinds
    assert "UNGUARDED_ARTIFACT_SYMLINK" not in guarded_kinds
    assert "INNER_TIMEOUT_OVERFLOW" not in guarded_kinds


def test_mini_cdcl_pigeonhole_and_3sat_soundness() -> None:
    # PHP(3, 3) is satisfiable (bijection of 3 pigeons into 3 holes)
    php33 = _pigeonhole_clauses(3, 3)
    sat_solver = MiniCDCL(9)
    for cl in php33:
        assert sat_solver.add_clause(cl) is True
    res_sat = sat_solver.solve()
    assert res_sat.status == "SAT"
    assert res_sat.model is not None
    assert _verify_dimacs_model(php33, res_sat.model)

    # PHP(4, 3) is unsatisfiable (4 pigeons cannot fit injectively into 3 holes)
    php43 = _pigeonhole_clauses(4, 3)
    unsat_solver = MiniCDCL(12)
    for cl in php43:
        unsat_solver.add_clause(cl)
    res_unsat = unsat_solver.solve()
    assert res_unsat.status == "UNSAT"
    assert res_unsat.model is None
    assert res_unsat.conflicts > 0

    # Structured 3-SAT satisfiable formula and unsatisfiable 3-SAT cube
    sat_3cnf = [
        [1, 2, -3],
        [-1, 3, 4],
        [-2, -4, 5],
        [-5, 1, -3],
        [2, -3, -5],
        [-1, -2, 4],
        [3, -4, -5],
    ]
    s3 = MiniCDCL()
    for cl in sat_3cnf:
        s3.add_clause(cl)
    r3 = s3.solve()
    assert r3.status == "SAT"
    assert r3.model is not None
    assert _verify_dimacs_model(sat_3cnf, r3.model)

    # All 8 polarity clauses over 3 variables -> UNSAT
    unsat_cube = [[s1 * 1, s2 * 2, s3 * 3] for s1 in (-1, 1) for s2 in (-1, 1) for s3 in (-1, 1)]
    s_cube = MiniCDCL(3)
    for cl in unsat_cube:
        s_cube.add_clause(cl)
    assert s_cube.solve().status == "UNSAT"


def test_mini_cdcl_differential_50_random_3sat_against_truth_table() -> None:
    rng = random.Random(20261219)
    ratios = (2.5, 3.8, 4.26, 4.8, 6.0)

    def has_satisfying_assignment(num_vars: int, clauses: Sequence[Sequence[int]]) -> bool:
        for mask in range(1 << num_vars):
            all_ok = True
            for cl in clauses:
                clause_ok = False
                for lit in cl:
                    bit = bool((mask >> (abs(lit) - 1)) & 1)
                    if (lit > 0 and bit) or (lit < 0 and not bit):
                        clause_ok = True
                        break
                if not clause_ok:
                    all_ok = False
                    break
            if all_ok:
                return True
        return False

    for idx in range(50):
        num_vars = 6 + (idx % 3)
        ratio = ratios[idx % len(ratios)]
        num_clauses = round(num_vars * ratio)
        clauses: list[list[int]] = []
        for _ in range(num_clauses):
            vars_chosen = rng.sample(range(1, num_vars + 1), 3)
            clauses.append([v if rng.getrandbits(1) else -v for v in vars_chosen])

        expected_sat = has_satisfying_assignment(num_vars, clauses)
        solver = MiniCDCL(num_vars)
        for cl in clauses:
            solver.add_clause(cl)
        res = solver.solve(max_conflicts=10_000, time_limit_s=1.0)
        if expected_sat:
            assert res.status == "SAT"
            assert res.model is not None
            assert _verify_dimacs_model(clauses, res.model)
        else:
            assert res.status == "UNSAT"
            assert res.model is None


def test_bitvec_builder_inverts_16bit_arx_mixer() -> None:
    mask16 = 0xFFFF

    def py_mix16(x: int) -> int:
        v = x & mask16
        v = (v ^ ((v << 5) & mask16)) & mask16
        v = (v + 0x9E37) & mask16
        rot = ((v << 7) | (v >> 9)) & mask16
        v = (rot ^ (v >> 3)) & mask16
        v = (v + ((x << 2) & mask16) + 0x45D9) & mask16
        return v

    secret_input = 0xBEEF
    target_digest = py_mix16(secret_input)

    bv = BitVecBuilder()
    x_bits = bv.input_bits(16)
    v_bits = bv.xor_bits(x_bits, bv.shl(x_bits, 5))
    v_bits = bv.add_mod2w(v_bits, bv.const(0x9E37, 16))
    v_bits = bv.xor_bits(bv.rotl(v_bits, 7), bv.lshr(v_bits, 3))
    v_bits = bv.add_mod2w(v_bits, bv.shl(x_bits, 2))
    v_bits = bv.add_mod2w(v_bits, bv.const(0x45D9, 16))
    bv.assert_equal(v_bits, bv.const(target_digest, 16))

    res = bv.solver.solve(max_conflicts=20_000, time_limit_s=2.0)
    assert res.status == "SAT"
    assert res.model is not None

    recovered = bv.decode_int(x_bits, res.model)
    assert py_mix16(recovered) == target_digest


def test_shortcut_battery_collapses_32bit_gf2_linear_scrambler() -> None:
    mask32 = 0xFFFF_FFFF

    def gf2_crc_scrambler(x: int) -> int:
        v = x & mask32
        v ^= (v << 13) & mask32
        v ^= v >> 17
        v ^= (v << 5) & mask32
        rot = ((v << 11) | (v >> 21)) & mask32
        v ^= rot ^ 0xA5C3_96E1
        return v & mask32

    secret = 0x3141_5926
    goal = gf2_crc_scrambler(secret)

    target = ShortcutTarget(
        name="gf2_xorshift_crc32",
        in_bits=32,
        out_bits=32,
        eval_fn=gf2_crc_scrambler,
        target_output=goal,
    )
    report = run_shortcut_battery(target, max_evals=1024, seed=7)
    assert report.collapsed is True
    assert report.winning_method == "gf2_affine"
    assert report.witness == secret
    assert gf2_crc_scrambler(report.witness) == goal


def test_shortcut_battery_collapses_12bit_arx_via_cdcl_while_defeating_gf2() -> None:
    mask12 = 0xFFF

    def arx12(x: int) -> int:
        v = x & mask12
        for rc in (0x5A3, 0x9E7, 0x3C5):
            v = (v + rc) & mask12
            rot = ((v << 5) | (v >> 7)) & mask12
            v = (v + rot) & mask12
            v ^= (v >> 3) ^ rc
            v &= mask12
        return v

    def arx12_bitblast(bv: BitVecBuilder, x_bits: tuple[int, ...]) -> tuple[int, ...]:
        v = x_bits
        for rc in (0x5A3, 0x9E7, 0x3C5):
            c_bits = bv.const(rc, 12)
            v = bv.add_mod2w(v, c_bits)
            v = bv.add_mod2w(v, bv.rotl(v, 5))
            v = bv.xor_bits(v, bv.xor_bits(bv.lshr(v, 3), c_bits))
        return v

    secret = 0x7B9
    goal = arx12(secret)

    lin_report = probe_gf2_linearity(arx12, in_bits=12, out_bits=12, samples=128, seed=3)
    assert lin_report.is_fully_affine is False

    target = ShortcutTarget(
        name="arx12_puzzle",
        in_bits=12,
        out_bits=12,
        eval_fn=arx12,
        target_output=goal,
        bitblast_fn=arx12_bitblast,
    )
    report = run_shortcut_battery(target, max_evals=64, gf2_samples=128, seed=11)
    assert report.collapsed is True
    assert report.winning_method == "cdcl_bitblast"
    assert report.witness is not None
    assert arx12(report.witness) == goal

    by_method = {m.method: m for m in report.method_results}
    assert by_method["gf2_affine"].succeeded is False
    assert by_method["cdcl_bitblast"].succeeded is True


def test_shortcut_battery_64bit_nonlinear_bijection_resists_shortcuts() -> None:
    mask64 = 0xFFFF_FFFF_FFFF_FFFF

    def splitmix64_round(x: int) -> int:
        z = (x + 0x9E37_79B9_7F4A_7C15) & mask64
        z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & mask64
        return (z ^ (z >> 31)) & mask64

    secret = 0x1234_5678_9ABC_DEF0
    goal = splitmix64_round(secret)

    target = ShortcutTarget(
        name="splitmix64_preimage",
        in_bits=64,
        out_bits=64,
        eval_fn=splitmix64_round,
        target_output=goal,
    )
    report = run_shortcut_battery(target, max_evals=1024, gf2_samples=192, seed=19)
    assert report.collapsed is False
    assert report.winning_method is None
    assert report.witness is None
    assert all(not m.succeeded for m in report.method_results)


def test_probe_gf2_linearity_detects_hidden_output_combination() -> None:
    def masked_output(x: int) -> int:
        x8 = x & 0xFF
        nonlin = ((x8 & 1) & ((x8 >> 1) & 1)) ^ (((x8 >> 2) & 1) & ((x8 >> 4) & 1))
        lin_bit = ((x8 >> 0) ^ (x8 >> 3) ^ 1) & 1
        bit0 = nonlin
        bit1 = nonlin ^ lin_bit
        return bit0 | (bit1 << 1)

    rep = probe_gf2_linearity(masked_output, in_bits=8, out_bits=2, samples=128, seed=5)
    assert rep.affine_output_bits == ()
    assert rep.is_fully_affine is False
    assert rep.affine_combination_rank == 1
