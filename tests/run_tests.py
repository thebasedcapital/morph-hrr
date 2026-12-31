"""Zero-dependency test runner for morph-hrr.

Works both when ``pytest`` is installed (delegates to ``pytest`` unless
``--standalone`` is passed) and in bare Python environments without ``pytest``
(providing a lightweight shim for ``@pytest.mark.parametrize``,
``@pytest.mark.skip``, ``@pytest.mark.skipif``, ``pytest.skip``,
``pytest.raises``, ``pytest.approx``, and the ``tmp_path`` fixture).
"""
from __future__ import annotations

import contextlib
import importlib.util
import inspect
import itertools
import math
import shutil
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path
from typing import Any, Callable


class _SkipTest(Exception):
    pass


class _RaisesContext:
    def __init__(self, expected: type[BaseException] | tuple[type[BaseException], ...], match: str | None = None):
        self.expected = expected
        self.match = match
        self.value: BaseException | None = None

    def __enter__(self) -> "_RaisesContext":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if exc_type is None:
            raise AssertionError(f"Did not raise {self.expected}")
        if issubclass(exc_type, self.expected):
            self.value = exc_val
            if self.match is not None:
                import re

                if not re.search(self.match, str(exc_val)):
                    raise AssertionError(
                        f"Exception message {str(exc_val)!r} did not match {self.match!r}"
                    )
            return True
        return False


class _Approx:
    def __init__(self, expected: float, rel: float = 1e-6, abs: float = 1e-12):
        self.expected = float(expected)
        self.rel = rel
        self.abs = abs

    def __eq__(self, other: object) -> bool:
        try:
            val = float(other)  # type: ignore[arg-type]
        except Exception:
            return False
        tol = max(self.abs, self.rel * abs(self.expected))
        return abs(val - self.expected) <= tol

    def __repr__(self) -> str:
        return f"approx({self.expected})"


def _install_pytest_shim() -> None:
    if "pytest" in sys.modules:
        return

    mod = types.ModuleType("pytest")

    def skip(reason: str = "") -> None:
        raise _SkipTest(reason)

    def raises(expected: Any, match: str | None = None) -> _RaisesContext:
        return _RaisesContext(expected, match=match)

    def approx(expected: float, rel: float = 1e-6, abs: float = 1e-12) -> _Approx:
        return _Approx(expected, rel=rel, abs=abs)

    class _MarkNamespace:
        @staticmethod
        def parametrize(argnames: str | list[str] | tuple[str, ...], argvalues: Any):
            names = (
                [s.strip() for s in argnames.split(",") if s.strip()]
                if isinstance(argnames, str)
                else list(argnames)
            )
            values_list = list(argvalues)

            def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
                existing = list(getattr(fn, "_param_specs", []))
                existing.append((names, values_list))
                setattr(fn, "_param_specs", existing)
                return fn

            return decorator

        @staticmethod
        def skip(reason: str = ""):
            def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
                setattr(fn, "_skip_reason", reason or "skipped")
                return fn

            return decorator

        @staticmethod
        def skipif(condition: bool, reason: str = ""):
            def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
                if condition:
                    setattr(fn, "_skip_reason", reason or "skipif condition true")
                return fn

            return decorator

    mod.skip = skip  # type: ignore[attr-defined]
    mod.raises = raises  # type: ignore[attr-defined]
    mod.approx = approx  # type: ignore[attr-defined]
    mod.mark = _MarkNamespace()  # type: ignore[attr-defined]
    sys.modules["pytest"] = mod


def _expand_test_cases(fn: Callable[..., Any]) -> list[tuple[str, dict[str, Any]]]:
    specs = list(getattr(fn, "_param_specs", []))
    if not specs:
        return [("", {})]

    # Outer-to-inner cartesian product of parametrize decorators
    per_spec_cases: list[list[tuple[str, dict[str, Any]]]] = []
    for names, values_list in reversed(specs):
        group: list[tuple[str, dict[str, Any]]] = []
        for idx, val in enumerate(values_list):
            if len(names) == 1:
                kw = {names[0]: val}
                label = repr(val)
            else:
                if not isinstance(val, (tuple, list)) or len(val) != len(names):
                    raise ValueError(
                        f"Parametrize argnames {names} mismatch value {val!r} on {fn.__name__}"
                    )
                kw = dict(zip(names, val))
                label = ",".join(repr(v) for v in val)
            if len(label) > 48:
                label = f"case{idx}"
            group.append((label, kw))
        per_spec_cases.append(group)

    out: list[tuple[str, dict[str, Any]]] = []
    for combo in itertools.product(*per_spec_cases):
        merged_kw: dict[str, Any] = {}
        labels: list[str] = []
        for lbl, kw in combo:
            labels.append(lbl)
            merged_kw.update(kw)
        out.append(("[" + "|".join(labels) + "]", merged_kw))
    return out


def _run_standalone(tests_dir: Path, patterns: list[str]) -> int:
    repo_root = tests_dir.parent
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    _install_pytest_shim()

    test_files = sorted(tests_dir.glob("test_*.py"))
    if patterns:
        test_files = [
            f for f in test_files if any(p in f.name or p in str(f) for p in patterns)
        ]

    passed = 0
    skipped = 0
    failed = 0
    failures: list[tuple[str, str]] = []
    t_start = time.perf_counter()

    for path in test_files:
        mod_name = f"_morph_test_{path.stem}"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        file_passed = 0
        file_skipped = 0
        file_failed = 0

        funcs = [
            (name, obj)
            for name, obj in inspect.getmembers(mod, inspect.isfunction)
            if name.startswith("test_") and obj.__module__ == mod.__name__
        ]
        # Preserve definition order
        funcs.sort(key=lambda pair: pair[1].__code__.co_firstlineno)

        for name, fn in funcs:
            skip_reason = getattr(fn, "_skip_reason", None)
            cases = _expand_test_cases(fn)
            sig = inspect.signature(fn)
            needs_tmp = "tmp_path" in sig.parameters

            for suffix, kwargs in cases:
                full_name = f"{path.name}::{name}{suffix}"
                if skip_reason is not None:
                    skipped += 1
                    file_skipped += 1
                    continue

                tmp_dir: Path | None = None
                try:
                    call_kw = dict(kwargs)
                    if needs_tmp and "tmp_path" not in call_kw:
                        tmp_dir = Path(tempfile.mkdtemp(prefix="morph_hrr_test_"))
                        call_kw["tmp_path"] = tmp_dir
                    fn(**call_kw)
                    passed += 1
                    file_passed += 1
                except _SkipTest:
                    skipped += 1
                    file_skipped += 1
                except Exception:
                    failed += 1
                    file_failed += 1
                    failures.append((full_name, traceback.format_exc()))
                finally:
                    if tmp_dir is not None and tmp_dir.exists():
                        shutil.rmtree(tmp_dir, ignore_errors=True)

        status = "PASS" if file_failed == 0 else "FAIL"
        print(
            f"[{status}] {path.name:30s}  passed={file_passed:3d}  "
            f"skipped={file_skipped:2d}  failed={file_failed:2d}"
        )

    elapsed = time.perf_counter() - t_start
    print("-" * 72)
    print(
        f"Total: {passed + skipped + failed} cases | "
        f"passed={passed}, skipped={skipped}, failed={failed} | {elapsed:.2f}s"
    )

    if failures:
        print("\nFAILURES:")
        for name, tb in failures:
            print(f"\n=== {name} ===")
            print(tb.rstrip())
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    standalone = "--standalone" in args
    args = [a for a in args if a != "--standalone"]

    tests_dir = Path(__file__).resolve().parent
    if not standalone:
        try:
            import pytest  # type: ignore[import-not-found]

            return int(pytest.main([str(tests_dir), *args]))
        except ImportError:
            pass

    return _run_standalone(tests_dir, args)


if __name__ == "__main__":
    raise SystemExit(main())
