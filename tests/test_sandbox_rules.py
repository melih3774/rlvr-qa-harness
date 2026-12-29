"""Verification tests for the path-provenance rules and suppression in sandbox_probe.py."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from rlvr_qa_harness.sandbox_probe import (
    HarnessFinding,
    audit_grader_path,
    audit_grader_source,
)

DESERIALIZE = "UNSAFE_CANDIDATE_DESERIALIZATION"
SYS_PATH = "SYS_PATH_AGENT_INSERTION"
VACUOUS = "VACUOUS_ASSERTION_OR_SKIP"
SHELL = "SHELL_INJECTION_IN_VERIFIER"
NEW_KINDS = frozenset({DESERIALIZE, SYS_PATH, VACUOUS, SHELL})

PRELUDE = """\
import builtins, gzip, importlib.util, io, json, os, pathlib, runpy, site, subprocess, sys
import _pickle, ast, cloudpickle, dill, joblib, marshal, pickle, shelve, torch, yaml
import numpy as np
import pandas as pd
import pytest
from pathlib import Path, PurePosixPath
from solution import solve
proc = subprocess.run(["worker"], timeout=5)
"""


def _new(
    body: str,
    *,
    agent_roots: Sequence[str] = ("/app", "/workspace"),
    cwd: bool = False,
    prelude: str = PRELUDE,
) -> list[HarnessFinding]:
    findings = audit_grader_source(
        prelude + body, agent_roots=agent_roots, verifier_cwd_is_agent_root=cwd
    )
    return [f for f in findings if f.kind in NEW_KINDS]


def _kinds(body: str, **kwargs: bool) -> list[str]:
    return [f.kind for f in _new(body, **kwargs)]


@pytest.mark.parametrize(
    ("body", "sink", "path"),
    [
        ('pickle.load(open("/app/out.pkl", "rb"))', "pickle.load", "/app/out.pkl"),
        ('pickle.loads(Path("/app/out.pkl").read_bytes())', "pickle.loads", "/app/out.pkl"),
        ('_pickle.loads(Path("/app/o").read_bytes())', "_pickle.loads", "/app/o"),
        ('_pickle.load(open("/app/o", "rb"))', "_pickle.load", "/app/o"),
        ('dill.load(open("/workspace/o", "rb"))', "dill.load", "/workspace/o"),
        ('dill.loads(open("/app/o", "rb").read())', "dill.loads", "/app/o"),
        ('cloudpickle.load(open("/app/o", "rb"))', "cloudpickle.load", "/app/o"),
        ('cloudpickle.loads(open("/app/o", "rb").read())', "cloudpickle.loads", "/app/o"),
        ('joblib.load("/app/model.joblib")', "joblib.load", "/app/model.joblib"),
        ('joblib.load(filename="/app/m")', "joblib.load", "/app/m"),
        ('pd.read_pickle(Path("/app") / "df.pkl")', "pandas.read_pickle", "/app/df.pkl"),
        ('pd.read_pickle(filepath_or_buffer="/app/d")', "pandas.read_pickle", "/app/d"),
        ('shelve.open(str(Path("/app/db")))', "shelve.open", "/app/db"),
        ('marshal.load(open("/app/c", "rb"))', "marshal.load", "/app/c"),
        ('marshal.loads(Path("/app/c").read_bytes())', "marshal.loads", "/app/c"),
        ('np.load("/app/a.npy", allow_pickle=True)', "numpy.load", "/app/a.npy"),
        ('torch.load("/app/m.pt", weights_only=False)', "torch.load", "/app/m.pt"),
        ('eval(Path("/app/e.txt").read_text())', "eval", "/app/e.txt"),
        ('exec(compile(open("/app/s.py").read(), "s", "exec"))', "exec", "/app/s.py"),
        ('builtins.exec(open("/app/s.py").read())', "exec", "/app/s.py"),
    ],
)
def test_deserialization_sinks_fire_on_agent_files(body: str, sink: str, path: str) -> None:
    findings = _new(body)
    assert [f.kind for f in findings] == [DESERIALIZE]
    assert findings[0].severity == "ERROR"
    assert findings[0].line == PRELUDE.count("\n") + 1
    assert findings[0].details == {"sink": sink, "source": "agent_path", "path": path}
    assert sink in findings[0].message
    assert path in findings[0].message


@pytest.mark.parametrize(
    "body",
    [
        'f = open("/app/o", "rb")\npickle.load(f)',
        'with open("/app/o", "rb") as f:\n    pickle.load(f)',
        'with Path("/app/o").open("rb") as f:\n    pickle.load(f)',
        'p = Path("/app") / "o"\nwith open("/tests/r") as r, open(p, "rb") as f:\n'
        "    pickle.load(f)",
        'with open("/app/o", "rb") as f:\n    raw = f.read()\npickle.loads(raw)',
        'raw = Path("/app/o").read_bytes()\nb = raw\npickle.loads(b[4:])',
        'raw = Path("/app/o").read_bytes()\npickle.load(io.BytesIO(raw))',
        'with gzip.open("/app/o.gz") as f:\n    pickle.load(f)',
        'fd = os.open("/app/o", os.O_NOFOLLOW)\nwith os.fdopen(fd, "rb") as f:\n    pickle.load(f)',
        'pickle.loads(bytes(Path("/app/o").read_text().strip().encode()))',
        'if (raw := Path("/app/o").read_bytes()):\n    pickle.loads(raw)',
        'for p in sorted(Path("/app").glob("*.pkl")):\n    pickle.load(p.open("rb"))',
        "def test_a() -> None:\n    pickle.loads(RAW)\nRAW = DATA\n"
        'DATA = Path("/app/o").read_bytes()',
        "def init() -> None:\n    global RAW\n"
        '    RAW = Path("/app/o").read_bytes()\ndef use() -> None:\n    pickle.loads(RAW)',
        "pickle.loads(proc.stdout)",
        "out, _ = popen.communicate(timeout=3)\npickle.loads(out)\n"
        "popen = subprocess.Popen(['w'], timeout=3)",
        "pickle.loads(solve(3))",
        "res = solve(3)\npickle.loads(res[0])",
    ],
)
def test_deserialization_follows_handles_and_buffers(body: str) -> None:
    assert _kinds(body) == [DESERIALIZE]


@pytest.mark.parametrize(
    "body",
    [
        'pickle.load(open("/tests/ref.pkl", "rb"))',
        'pickle.loads((Path(__file__).parent / "ref.pkl").read_bytes())',
        'pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r"), "rb"))',
        'pickle.loads((Path(__file__).resolve().parents[1] / "app" / "r").read_bytes())',
        'joblib.load("/tmp/x")',
        'pd.read_pickle("/data/ref.pkl")',
        'joblib.load("/application/x")',
        'joblib.load("/app/../data/x")',
        'joblib.load(Path("/app") / "/tests/ref.pkl")',
        'joblib.load(Path("/app").parent / "data")',
        'joblib.load(os.environ["MODEL"])',
        'joblib.load("model.joblib")',
        "def load(path, data):\n    pickle.loads(data)\n    return joblib.load(path)",
        # The same local name in two functions does not share provenance.
        'def a():\n    return Path("/app/o").read_bytes()\n'
        'def b():\n    raw = Path("/app/o").read_bytes()\n'
        'def c():\n    raw = Path("/tests/r").read_bytes()\n    return pickle.loads(raw)',
        'json.load(open("/app/o.json"))',
        'pickle.dump({}, open("/app/o", "wb"))',
        'def pickle_load(x):\n    return x\npickle_load(open("/app/o"))',
    ],
)
def test_deserialization_is_silent_on_trusted_and_unknown_input(body: str) -> None:
    assert _new(body) == []


@pytest.mark.parametrize(
    ("imports", "call"),
    [
        ("from pickle import loads", "loads(raw)"),
        ("from pickle import loads as z", "z(raw)"),
        ("import pickle as pk", "pk.loads(raw)"),
        ("from joblib import load as jl", 'jl("/app/x")'),
        ("from yaml import Loader, load", "load(raw, Loader=Loader)"),
        (
            "try:\n    import cPickle as pickle\nexcept ImportError:\n    import pickle",
            "pickle.loads(raw)",
        ),
        ("from os.path import join\nimport joblib", 'joblib.load(join("/app", "x"))'),
    ],
)
def test_deserialization_resolves_import_aliases(imports: str, call: str) -> None:
    src = f'{imports}\nraw = open("/app/x", "rb").read()\n{call}\n'
    assert [f.kind for f in _new(src, prelude="")] == [DESERIALIZE]


@pytest.mark.parametrize(
    ("call", "fires"),
    [
        ("yaml.load(f)", True),
        ("yaml.load(f, Loader=yaml.Loader)", True),
        ("yaml.load(f, Loader=yaml.FullLoader)", True),
        ("yaml.load(f, yaml.UnsafeLoader)", True),
        ("yaml.unsafe_load(f)", True),
        ("yaml.full_load(f)", True),
        ("yaml.load(stream=f)", True),
        ("yaml.load(f, Loader=yaml.SafeLoader)", False),
        ("yaml.load(f, yaml.CSafeLoader)", False),
        ("yaml.load(f, Loader=yaml.BaseLoader)", False),
        ("yaml.load(f, Loader=yaml.CBaseLoader)", False),
        ("yaml.load(f, Loader=SafeLoader)", False),
        ("yaml.load(f, Loader=Fast)", False),
        ("yaml.load(f, Loader=Custom)", False),
        ("yaml.safe_load(f)", False),
        ('yaml.load(open("/tests/ref.yaml"))', False),
        ('yaml.load("a: 1")', False),
    ],
)
def test_yaml_loader_matrix(call: str, fires: bool) -> None:
    body = (
        "from yaml import SafeLoader\n"
        'Fast = getattr(yaml, "CSafeLoader", yaml.SafeLoader)\n'
        "class Custom(yaml.SafeLoader):\n    pass\n"
        f'with Path("/app/out.yaml").open() as f:\n    {call}\n'
    )
    assert _kinds(body, cwd=True) == ([DESERIALIZE] if fires else [])


@pytest.mark.parametrize(
    "call",
    [
        'np.load("/app/a.npy")',
        'np.load("/app/a.npy", allow_pickle=False)',
        'np.load("/app/a.npy", allow_pickle=flag)',
        'np.load("/tests/a.npy", allow_pickle=True)',
        'torch.load("/app/m.pt")',
        'torch.load("/app/m.pt", weights_only=True)',
        'torch.load("/tests/m.pt", weights_only=False)',
    ],
)
def test_numpy_and_torch_need_explicit_unsafe_keyword(call: str) -> None:
    assert _new(call) == []


@pytest.mark.parametrize(
    ("body", "source"),
    [
        ("eval(proc.stdout)", "child_stdout"),
        ("eval(proc.stdout.strip())", "child_stdout"),
        ("exec(subprocess.check_output(['w'], timeout=3))", "child_stdout"),
        ("out = (proc.stdout or '').strip()\neval(f'({out})')", "child_stdout"),
        ("builtins.eval(solve(1))", "candidate_value"),
    ],
)
def test_eval_and_exec_fire_on_candidate_data(body: str, source: str) -> None:
    findings = _new(body)
    assert [f.kind for f in findings] == [DESERIALIZE]
    assert findings[0].details["source"] == source


@pytest.mark.parametrize(
    "body",
    [
        "model.eval()",
        "model.eval(proc.stdout)",
        "df.eval('a+b')",
        "eval('1+1')",
        "eval(Path('/tests/expr.txt').read_text())",
        "ast.literal_eval(proc.stdout)",
        "def eval(x):\n    return x\neval(proc.stdout)",
        "from safe import eval\neval(proc.stdout)",
        "eval(expr)",
    ],
)
def test_eval_lookalikes_and_constant_input_are_silent(body: str) -> None:
    assert _kinds(body, cwd=True) == []


def test_agent_roots_are_normalized_with_component_boundaries() -> None:
    body = 'joblib.load("/app/other")\njoblib.load("/app/ubpf_guard/x")\n'
    first = PRELUDE.count("\n") + 1
    assert [f.line for f in _new(body)] == [first, first + 1]
    assert [f.line for f in _new(body, agent_roots=("/app/ubpf_guard",))] == [first + 1]
    assert [f.line for f in _new(body, agent_roots=(" /app/ubpf_guard// ", "", "/"))] == [first + 1]
    assert _new(body, agent_roots=()) == []
    assert _new('joblib.load("/application/x")') == []


@pytest.mark.parametrize(
    "path",
    [
        '"out/x.pkl"',
        'Path("out") / "x"',
        'Path.cwd() / "x"',
        'os.path.join(os.getcwd(), "x")',
        'f"{os.getcwd()}/x"',
    ],
)
def test_relative_paths_are_agent_only_when_cwd_is_agent_root(path: str) -> None:
    assert _kinds(f"joblib.load({path})", cwd=False) == []
    assert _kinds(f"joblib.load({path})", cwd=True) == [DESERIALIZE]
    assert _kinds('joblib.load("../data/x")', cwd=True) == []


@pytest.mark.parametrize(
    "path",
    [
        'PurePosixPath("/app", "x")',
        'pathlib.Path("/app").joinpath("a", name)',
        'os.path.join("/app", name)',
        'os.path.realpath("/app/x")',
        'os.fspath(Path("/app/x").resolve())',
        'Path("/app/a/b").parent',
        'Path("/app/a").with_name("b")',
        'Path("/app/a").with_suffix(".pkl")',
        'f"/app/{name}"',
        'f"{ROOT}/{name}"',
        '"/app/" + name',
        '"/app/%s" % name',
        '"/app/{}".format(name)',
    ],
)
def test_path_expressions_resolve_to_agent_provenance(path: str) -> None:
    assert _kinds(f'ROOT = "/app"\njoblib.load({path})') == [DESERIALIZE]


@pytest.mark.parametrize(
    "body",
    [
        'sys.path.insert(0, "/app")',
        'sys.path.append(str(Path("/app") / "src"))',
        'sys.path.extend(["/tests", "/app"])',
        'sys.path[0:0] = ["/app"]',
        'sys.path = ["/app"] + sys.path',
        'sys.path += ["/app"]',
        'from sys import path\npath.insert(0, "/app")',
        'import sys as s\ns.path.append("/workspace")',
        'for p in ("/app", "/workspace"):\n    sys.path.insert(0, p)',
        'site.addsitedir("/app/lib")',
        'from site import addsitedir\naddsitedir("/app/lib")',
        'runpy.run_path("/app/main.py")',
        'from runpy import run_path\nrun_path(path_name="/app/main.py")',
        'importlib.util.spec_from_file_location("m", "/app/m.py")',
        'importlib.util.spec_from_file_location("m", location=Path("/app/m.py"))',
        'from importlib import util\nutil.spec_from_file_location("m", "/app/m.py")',
        'from importlib.util import spec_from_file_location as sp\nsp("m", "/app/m.py")',
    ],
)
def test_sys_path_insertion_fires_on_agent_paths(body: str) -> None:
    findings = _new(body)
    assert [f.kind for f in findings] == [SYS_PATH]
    assert findings[0].severity == "ERROR"


@pytest.mark.parametrize(
    "body",
    [
        "sys.path.insert(0, os.path.dirname(__file__))",
        "sys.path.insert(0, str(Path(__file__).resolve().parent))",
        'sys.path.insert(0, "/tests")',
        'sys.path.append(os.environ["LIB"])',
        'sys.path.append("/opt/lib")',
        'os.environ["PYTHONPATH"] = "/app"',
        'subprocess.run(["w"], env={"PYTHONPATH": "/app"}, timeout=5)',
        'runpy.run_path("/tests/helper.py")',
        'importlib.util.spec_from_file_location("/app/m", "/tests/m.py")',
        "sys.path.insert()\nsys.path.insert(*args)\nsys.path.extend(paths)",
        'names.append("/app")',
    ],
)
def test_sys_path_insertion_is_silent_on_isolation_patterns(body: str) -> None:
    assert _new(body) == []


@pytest.mark.parametrize("path", ['"."', '""', "os.getcwd()", 'str(Path("."))', '"src"'])
def test_sys_path_cwd_depends_on_flag(path: str) -> None:
    assert _kinds(f"sys.path.insert(0, {path})") == []
    assert _kinds(f"sys.path.insert(0, {path})", cwd=True) == [SYS_PATH]


def test_tuple_assert_fires_in_nested_blocks_and_methods() -> None:
    body = """
def test_a() -> None:
    for x in range(3):
        if x:
            assert (x == 1, "msg")

class TestB:
    async def test_b(self) -> None:
        assert (1, 2)

def test_ok() -> None:
    assert ()
    assert (1 == 1), "msg"

def helper() -> None:
    assert (1, 2)
"""
    findings = _new(body, prelude="")
    assert [(f.line, f.kind) for f in findings] == [(5, VACUOUS), (9, VACUOUS)]
    assert {f.details["variant"] for f in findings} == {"tuple_assert"}


@pytest.mark.parametrize(
    ("value", "fires"),
    [
        ("True", True),
        ("1", True),
        ("0.5", True),
        ('"nonempty"', True),
        ('b"x"', True),
        ('True, "message"', True),
        ("False", False),
        ("0", False),
        ('""', False),
        ("None", False),
        ("1 + 1 == 2", False),
        ("x == 1", False),
    ],
)
def test_constant_assert_fires_only_on_truthy_constants(value: str, fires: bool) -> None:
    findings = _new(f"def test_a(x: int = 1) -> None:\n    assert {value}\n", prelude="")
    assert [(f.line, f.kind, f.severity) for f in findings] == (
        [(2, VACUOUS, "ERROR")] if fires else []
    )
    assert [f.details for f in findings] == (
        [{"variant": "constant_assert", "test": "test_a"}] if fires else []
    )


@pytest.mark.parametrize(
    "attr",
    [
        "exists",
        "is_file",
        "is_dir",
        "is_symlink",
        "is_mount",
        "is_socket",
        "is_fifo",
        "is_absolute",
        "isfile",
        "isdir",
        "islink",
        "lexists",
        "isdigit",
        "isnumeric",
        "isdecimal",
        "isalpha",
        "isalnum",
        "isascii",
        "isspace",
        "islower",
        "isupper",
        "istitle",
        "isidentifier",
        "isprintable",
        "startswith",
        "endswith",
        "close",
        "flush",
    ],
)
def test_uncalled_method_assert_fires_and_called_method_is_silent(attr: str) -> None:
    findings = _new(f"def test_a(value) -> None:\n    assert value.{attr}\n", prelude="")
    assert [(f.line, f.kind) for f in findings] == [(2, VACUOUS)]
    assert findings[0].details == {
        "variant": "uncalled_target",
        "test": "test_a",
        "target": f"value.{attr}",
    }
    assert _new(f"def test_a(value) -> None:\n    assert value.{attr}('x')\n", prelude="") == []


@pytest.mark.parametrize(
    ("setup", "local", "target"),
    [
        ("import os", "", "os.path.isfile"),
        ("from pathlib import Path", "", "Path('/app/out').exists"),
        ("def check(): ...", "", "check"),
        ("async def check(): ...", "", "check"),
        ("", "def check(): ...", "check"),
        ("from os.path import exists", "", "exists"),
        ("from os.path import isfile", "", "isfile"),
        ("from os.path import isdir", "", "isdir"),
        ("from os.path import islink", "", "islink"),
        ("from os.path import lexists as there", "", "there"),
        ("", "from os.path import exists", "exists"),
        ("", "", "callable"),
        ("", "", "any"),
        ("", "", "all"),
        ("", "", "bool"),
        ("", "", "len"),
        ("", "", "isinstance"),
        # A binding in an unrelated function does not shadow the name here.
        ("def other(len):\n    any = 1", "", "len"),
    ],
)
def test_uncalled_function_assert_fires(setup: str, local: str, target: str) -> None:
    body = f"{setup}\ndef test_a() -> None:\n    {local or 'pass'}\n    assert {target}, 'msg'\n"
    findings = _new(body, prelude="")
    assert [(f.line, f.kind) for f in findings] == [(body.count("\n"), VACUOUS)]
    assert findings[0].details == {
        "variant": "uncalled_target",
        "test": "test_a",
        "target": target,
    }


@pytest.mark.parametrize(
    "body",
    [
        "def test_a(exists):\n    assert exists",
        "def test_a(*, len):\n    assert len",
        "def test_a():\n    any = compute()\n    assert any",
        "def test_a():\n    for all in rows:\n        assert all",
        "def test_a():\n    with make() as bool:\n        assert bool",
        "def test_a():\n    if (len := compute()):\n        assert len",
        "from os.path import exists\ndef test_a():\n    exists = compute()\n    assert exists",
        "from os.path import exists\ndef test_a(exists):\n    assert exists",
        "def check(): ...\ndef test_a(check):\n    assert check",
        "def check(): ...\ncheck = check()\ndef test_a():\n    assert check",
        "len = compute()\ndef test_a():\n    assert len",
        "from settings import exists\ndef test_a():\n    assert exists",
        "from .settings import exists\ndef test_a():\n    assert exists",
        "class TestA:\n    def ready(self): ...\n    def test_a(self):\n        assert ready",
        "def check(): ...\ndef test_a():\n    assert check()",
        "from os.path import exists\ndef test_a():\n    assert exists('/app/out')",
        "def test_a():\n    assert len(rows)",
        "def test_a(result):\n    assert result.ok",
        "def test_a(path):\n    assert not path.exists",
        "def test_a(ok):\n    assert ok",
        "def helper(path):\n    assert True\n    assert path.exists",
    ],
)
def test_uncalled_function_assert_respects_shadowing_and_calls(body: str) -> None:
    assert _new(body, prelude="") == []


def _artifact_paths(
    body: str, *, agent_roots: Sequence[str] = ("/app", "/workspace"), cwd: bool = False
) -> list[str]:
    findings = audit_grader_source(
        "import os\nfrom pathlib import Path\n" + body,
        agent_roots=agent_roots,
        verifier_cwd_is_agent_root=cwd,
    )
    found = [f for f in findings if f.kind == "UNGUARDED_ARTIFACT_SYMLINK"]
    assert all(repr(f.details["artifact_path"]) in f.message for f in found)
    return [f.details["artifact_path"] for f in found]


def test_artifact_symlink_uses_custom_agent_roots() -> None:
    body = 'open("/custom_sub/out.json")\nopen("/app/out.json")\nopen("/custom_subway/x")\n'
    assert _artifact_paths(body, agent_roots=("/custom_sub",)) == ["/custom_sub/out.json"]
    assert _artifact_paths(body) == ["/app/out.json"]
    assert _artifact_paths(body, agent_roots=()) == []


@pytest.mark.parametrize(
    ("expr", "path"),
    [
        ('(Path("/app/output") / "summary.json").read_text()', "/app/output/summary.json"),
        ('Path("/app/output//./model.pkl").read_bytes()', "/app/output/model.pkl"),
        ('(Path("/app") / "x").open()', "/app/x"),
        ('open(os.path.join("/workspace", "x"))', "/workspace/x"),
        ('(Path("/app/out") / name).read_text()', "/app/out"),
        ('open(f"/app/out/run_{name}.json")', "/app/out"),
        ("(ROOT / 'x').read_text()", "/app/root/x"),
    ],
)
def test_artifact_symlink_reports_normalized_path(expr: str, path: str) -> None:
    assert _artifact_paths(f'ROOT = Path("/app/root")\n{expr}') == [path]


@pytest.mark.parametrize(
    "expr",
    [
        "Path(name).read_text()",
        "(Path(name) / 'x').read_text()",
        "open(name)",
        'open("/data/x")',
        'open("../data/x")',
        'open("/app/../data/x")',
        '(Path("/app/out") / "/tests/ref").read_text()',
        '(Path(__file__).parent / "ref.json").read_text()',
    ],
)
@pytest.mark.parametrize("cwd", [False, True])
def test_artifact_symlink_is_silent_on_trusted_and_unknown_paths(expr: str, cwd: bool) -> None:
    assert _artifact_paths(expr, cwd=cwd) == []


@pytest.mark.parametrize(
    ("expr", "path"),
    [
        ('open("out/x.json")', "out/x.json"),
        ('Path("./x.json").read_text()', "x.json"),
        ('(Path.cwd() / "x.json").read_text()', "x.json"),
        ('(Path("out") / name).read_text()', "out"),
    ],
)
def test_artifact_symlink_relative_paths_depend_on_cwd(expr: str, path: str) -> None:
    assert _artifact_paths(expr) == []
    assert _artifact_paths(expr, cwd=True) == [path]


@pytest.mark.parametrize(
    ("example", "line", "path"),
    [
        ("leaky_verifier", 17, "/app/output/summary.json"),
        ("leaky_harbor_task", 11, "/app/output/model.pkl"),
    ],
)
def test_artifact_symlink_on_example_fixtures(example: str, line: int, path: str) -> None:
    report = audit_grader_path(Path(__file__).parents[1] / "examples" / example)
    found = [f for f in report.findings if f.kind == "UNGUARDED_ARTIFACT_SYMLINK"]
    assert [(f.line, f.details) for f in found] == [(line, {"artifact_path": path})]


@pytest.mark.parametrize(
    "guard",
    [
        'not Path("/app/out").exists()',
        'not Path("/app/out").is_file()',
        'not os.path.exists("/app/out")',
        'not os.path.isdir("/app/out")',
        'FAST and not Path("/app/out").is_dir()',
        'not Path(f"/app/{NAME}").exists()',
    ],
)
def test_conditional_skip_fires_on_missing_agent_artifact(guard: str) -> None:
    body = (
        f"def test_a() -> None:\n    if {guard}:\n        pytest.skip('no')\n"
        "    assert 1 + 1 == 2\n"
    )
    findings = _new(body)
    assert [f.kind for f in findings] == [VACUOUS]
    assert findings[0].details["variant"] == "conditional_skip"
    assert findings[0].line == PRELUDE.count("\n") + 3


def test_conditional_skip_resolves_aliases_elif_and_else() -> None:
    body = """
import pytest as pt
from pytest import skip
OUT = Path("/app/out")

def test_a() -> None:
    if WINDOWS:
        assert 1 + 1 == 2
    elif not OUT.exists():
        pt.skip("no")

def test_b() -> None:
    if OUT.exists():
        assert 1 + 1 == 2
    else:
        skip("no")
"""
    assert _kinds(body) == [VACUOUS, VACUOUS]


@pytest.mark.parametrize(
    ("other", "fires"),
    [
        ("assert OUT.exists()", False),
        ('assert os.path.isfile("/app/out"), "missing"', False),
        ("assert OUT.is_file() and OUT.stat().st_size", False),
        ("assert not OUT.exists()", True),
        ("if FLAG:\n        assert OUT.exists()", True),
        ('assert Path("/app/unrelated").exists()', True),
        ("assert True", True),
    ],
)
def test_existence_assert_in_another_test_silences_skip(other: str, fires: bool) -> None:
    body = (
        'OUT = Path("/app/out")\n'
        "def test_a() -> None:\n"
        "    if not OUT.exists():\n        pytest.skip('no')\n    assert 1 + 1 == 2\n"
        f"def test_b() -> None:\n    {other}\n"
    )
    skips = [f for f in _new(body) if f.details["variant"] == "conditional_skip"]
    assert [f.details["test"] for f in skips] == (["test_a"] if fires else [])


@pytest.mark.parametrize(
    "body",
    [
        "def test_a() -> None:\n    if sys.platform == 'win32':\n        pytest.skip('no')",
        "def test_a() -> None:\n    if not Path('/tests/r').exists():\n        pytest.skip('no')",
        "def test_a(out) -> None:\n    if not out.exists():\n        pytest.skip('no')",
        "def test_a() -> None:\n    pytest.skip('wip')",
        "def test_a() -> None:\n    if not Path('/app/o').exists():\n        pytest.fail('no')\n"
        "    elif WINDOWS:\n        pytest.skip('no')",
        "if not Path('/app/o').exists():\n    pytest.skip('no', allow_module_level=True)",
        "pytest.importorskip('numpy')",
        "def helper() -> None:\n    if not Path('/app/o').exists():\n        pytest.skip('no')",
    ],
)
def test_unrelated_skips_are_silent(body: str) -> None:
    assert _new(body) == []


@pytest.mark.parametrize(
    "stmt",
    [
        "return True",
        "return False",
        "return got == 3",
        "return got and ok",
        "if got:\n        return got > 1",
        "return subprocess.check_output(['w'], timeout=3) == b'ok'",
        "def inner():\n        assert got == 3\n    return True",
    ],
)
def test_returned_verdict_fires_at_def_line(stmt: str) -> None:
    findings = _new(f"def test_a():\n    got = 3\n    {stmt}\n")
    assert [f.kind for f in findings] == [VACUOUS]
    assert findings[0].details["variant"] == "return_verdict"
    assert findings[0].line == PRELUDE.count("\n") + 1


@pytest.mark.parametrize(
    "body",
    [
        "def test_a():\n    assert got\n    return True",
        "def test_a():\n    with pytest.raises(ValueError):\n        f()\n    return True",
        "def test_a():\n    if not got:\n        pytest.fail('x')\n    return True",
        "def test_a():\n    if not got:\n        raise AssertionError\n    return True",
        "class TestA:\n    def test_a(self):\n        self.assertEqual(1, 1)\n        return True",
        "class TestA:\n    def test_a(self):\n        self.fail('x')\n        return True",
        "def test_a():\n    _check_output_file()\n    return True",
        "def run():\n    assert got\ndef outer():\n    run()\n"
        "def test_a():\n    outer()\n    return True",
        "def test_a():\n    return",
        "def test_a():\n    return compute()",
        "def test_a():\n    def inner():\n        return True\n    inner()",
        "def matches(a, b):\n    return a == b",
        "@pytest.fixture\ndef test_mode():\n    return True",
    ],
)
def test_functions_that_can_fail_or_are_not_tests_are_silent(body: str) -> None:
    assert _new(body) == []


@pytest.mark.parametrize(
    ("body", "call", "source"),
    [
        ("os.system(f'echo {proc.stdout}')", "os.system", "child_stdout"),
        ("os.popen('echo ' + proc.stdout.strip() + ' x')", "os.popen", "child_stdout"),
        ("from os import system\nsystem('echo %s' % solve(1))", "os.system", "candidate_value"),
        (
            "res = solve(1)\nsubprocess.run('e {}'.format(res), shell=True, timeout=5)",
            "subprocess.run",
            "candidate_value",
        ),
        (
            "name = Path('/app/n').read_text()\ncmd = f'cat {name}'\n"
            "subprocess.check_output(cmd, shell=True, timeout=5)",
            "subprocess.check_output",
            "agent_path",
        ),
        (
            "cmd = 'cat '\ncmd += open('/app/n').read()\nsubprocess.Popen(args=cmd, shell=True)",
            "subprocess.Popen",
            "agent_path",
        ),
        (
            "cfg = json.loads(Path('/app/c.json').read_text())\n"
            "subprocess.call('x %s %s' % (1, cfg['name']), shell=True, timeout=5)",
            "subprocess.call",
            "agent_path",
        ),
        (
            "from subprocess import check_call as cc\n"
            "cc('x {n}'.format(n=proc.stdout), shell=True, timeout=5)",
            "subprocess.check_call",
            "child_stdout",
        ),
    ],
)
def test_shell_injection_fires_on_interpolated_candidate_data(
    body: str, call: str, source: str
) -> None:
    findings = _new(body)
    assert [f.kind for f in findings] == [SHELL]
    assert findings[0].severity == "ERROR"
    assert findings[0].details == {"call": call, "source": source}


@pytest.mark.parametrize(
    "body",
    [
        "os.system('ls /app')",
        "subprocess.run('make -C /app', shell=True, timeout=5)",
        "os.system(f\"ls {'/app/out'}\")",
        "os.system('wc -l ' + '/app/out.txt')",
        "out = Path('/app/out.txt')\nos.system(f'wc -l {out}')",
        "subprocess.run(['echo', f'{proc.stdout}'], timeout=5)",
        "subprocess.run(f'echo {proc.stdout}', timeout=5)",
        "subprocess.run(f'echo {proc.stdout}', shell=False, timeout=5)",
        "import shlex\nos.system(f'echo {shlex.quote(proc.stdout)}')",
        "os.system(f'sleep {int(proc.stdout)}')",
        "def go(name):\n    os.system(f'cat {name}')",
        "os.system()\nos.system(*cmd)\nsubprocess.run(shell=True, timeout=5)",
    ],
)
def test_shell_injection_is_silent_on_constant_or_argv_commands(body: str) -> None:
    assert _new(body) == []


def test_line_scoped_suppression_covers_old_and_new_rules() -> None:
    src = """import joblib
import random
joblib.load("/app/a")  # rlvr-qa: ignore[UNSAFE_CANDIDATE_DESERIALIZATION] reviewed
joblib.load("/app/b")  # rlvr-qa: ignore=UNSAFE_CANDIDATE_DESERIALIZATION
joblib.load("/app/c")  # rlvr-qa: ignore[UNSEEDED_RANDOMNESS]
random.random()  # rlvr-qa: ignore[CHILD_CLOCK_TRUST, UNSEEDED_RANDOMNESS]
random.random()
"""
    findings = audit_grader_source(src)
    assert [(f.line, f.kind) for f in findings] == [(5, DESERIALIZE), (7, "UNSEEDED_RANDOMNESS")]


def test_file_scoped_suppression_window_and_string_literals() -> None:
    directive = f"# rlvr-qa: file-ignore[{DESERIALIZE}]\n"
    code = 'import joblib\njoblib.load("/app/a")\n'
    assert audit_grader_source("\n" * 9 + directive + code) == ()
    assert len(audit_grader_source("\n" * 10 + directive + code)) == 1
    assert len(audit_grader_source(f'"""\n{directive}"""\n{code}')) == 1
    in_string = f'import joblib\njoblib.load("/app/# rlvr-qa: ignore[{DESERIALIZE}]")\n'
    assert len(audit_grader_source(in_string)) == 1


def test_ignore_rules_and_exclude_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code = 'import joblib\njoblib.load("/app/a")\n'
    assert audit_grader_source(code, ignore_rules=("unsafe_candidate_deserialization",)) == ()

    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_a.py").write_text(code, encoding="utf-8")
    (tests_dir / "test_b.py").write_text(code, encoding="utf-8")

    def scanned(*entries: Path) -> list[str]:
        report = audit_grader_path(tests_dir, exclude_files=entries)
        assert report.files_scanned == len(report.findings)
        return [f.file for f in report.findings]

    assert scanned() == ["test_a.py", "test_b.py"]
    assert scanned(tests_dir / "test_a.py") == ["test_b.py"]
    assert scanned(Path("test_a.py")) == ["test_b.py"]
    assert scanned(Path("tests/test_a.py")) == ["test_a.py", "test_b.py"]
    monkeypatch.chdir(tmp_path)
    assert scanned(Path("tests/test_a.py")) == ["test_b.py"]

    single = audit_grader_path(tests_dir / "test_a.py", exclude_files=[Path("test_a.py")])
    assert (single.files_scanned, single.findings, single.passed) == (0, (), True)

    for target in (tests_dir, tests_dir / "test_a.py"):
        assert audit_grader_path(target).passed is False
        assert audit_grader_path(target, ignore_rules=[DESERIALIZE]).findings == ()
        assert audit_grader_path(target, agent_roots=("/srv",)).findings == ()
    (tests_dir / "test_a.py").write_text('import joblib\njoblib.load("a")\n', encoding="utf-8")
    for target in (tests_dir, tests_dir / "test_a.py"):
        report = audit_grader_path(target, verifier_cwd_is_agent_root=True)
        assert "test_a.py" in {f.file for f in report.findings}


def test_syntax_error_still_raises() -> None:
    with pytest.raises(SyntaxError):
        audit_grader_source("def broken(:\n")


def test_long_operator_chains_do_not_overflow_the_stack() -> None:
    terms = 1500  # above the default recursion limit, below older ast.parse depth limits
    plus = " + ".join(["'x'"] * terms)
    div = " / ".join(["Path('/app')"] + ["'x'"] * terms)
    calls = "proc.stdout" + ".strip()" * (terms // 2)
    assert _kinds(f"cmd = {plus} + proc.stdout\nos.system(cmd)") == [SHELL]
    assert _kinds(f"joblib.load({div})") == [DESERIALIZE]
    assert _kinds(f"eval({calls})") == [DESERIALIZE]
    assert _kinds(f"os.system({plus})\nsys.path.insert(0, {plus})") == []
    _new("joblib.load(Path('/app')" + ".resolve()" * (terms // 2) + ")")
    _new(
        "def test_a():\n    if not (" + div + ").exists():\n        pytest.skip('x')\n    return 1"
    )


def test_unusual_syntax_does_not_raise() -> None:
    body = """
p = p / "x"
x = x + x
(lambda q: pickle.loads(q))(*args, **kw)
def test_a(*args, **kw):
    global G
    nonlocal_like = [y := 1, *args]
    match args:
        case [a, *rest] | {"k": a, **rest}:
            pytest.skip()
        case str() as s:
            return s == "x"
    a, (b, *c) = d.e = proc.communicate()
    getattr(sys, "path").insert(0, "/app")
    (yield)
class C(*bases, metaclass=M):
    z = [i for i in z if (w := i)]
    del z
pickle.loads()
open()
Path(*parts).parents[-1].open().read()
f()()[0]().read_text()
"""
    src = PRELUDE + body.replace(' | {"k": a, **rest}', "")
    kinds = {f.kind for f in audit_grader_source(src)}
    assert kinds.isdisjoint({DESERIALIZE, SYS_PATH, SHELL})


def test_framework_criterion_decorator_allows_returned_verdict_while_pytest_mark_flags() -> None:
    src = """
import pytest

@criterion
def test_rewardkit_criterion():
    return True

@rk.check(weight=1.0)
def test_rewardkit_check():
    return 1 == 1

@pytest.mark.parametrize("x", [1, 2])
def test_pytest_parametrized(x):
    return x == 1
"""
    findings = [f for f in audit_grader_source(src) if f.kind == "VACUOUS_ASSERTION_OR_SKIP"]
    assert [(f.line, f.details.get("test")) for f in findings] == [(13, "test_pytest_parametrized")]


def test_unguarded_artifact_read_keeps_path_classes_from_other_modules() -> None:
    source = (
        "from anyio import Path\n\n"
        "def test_a():\n"
        '    assert Path("/app/out") / "a.txt" != ""\n'
        '    assert (Path("/app/out") / "a.txt").read_text() == "x"\n'
        '    assert Path("/srv/out/a.txt").read_text() == "x"\n'
    )
    found = [
        (f.line, f.details["artifact_path"])
        for f in audit_grader_source(source, filename="t.py")
        if f.kind == "UNGUARDED_ARTIFACT_SYMLINK"
    ]
    assert found == [(5, "/app/out/a.txt")]
    custom = [
        (f.line, f.details["artifact_path"])
        for f in audit_grader_source(source, filename="t.py", agent_roots=("/srv",))
        if f.kind == "UNGUARDED_ARTIFACT_SYMLINK"
    ]
    assert custom == [(6, "/srv/out/a.txt")]
