"""Tests for tmmax._deprecation."""

import warnings
from pathlib import Path

import pytest
from packaging.version import Version

import tmmax
from tmmax._deprecation import REGISTER, Deprecation, deprecated_alias


def _replacement(value):
    return value + 1


_ALIAS = deprecated_alias(
    "old_function",
    __name__ + "._replacement",
    "1.0.0",
    remove_in="1.2.0",
)


def _due_entries(register, version):
    return [entry for entry in register if Version(entry.remove_in) <= Version(version)]


def test_register_removals_are_in_the_future():
    assert _due_entries(REGISTER, tmmax.__version__) == []


def test_checker_reports_an_entry_that_is_due():
    entry = Deprecation(
        old="tmmax.old_function",
        new="tmmax._deprecation._resolve",
        since="1.0.0",
        remove_in=tmmax.__version__,
    )
    assert _due_entries((entry,), tmmax.__version__) == [entry]


def test_deprecated_alias_warns_and_calls_the_replacement():
    with pytest.warns(DeprecationWarning) as record:
        assert _ALIAS(41) == 42

    warning = record[0]
    message = str(warning.message)
    assert "old_function" in message
    assert "1.0.0" in message
    assert "test_deprecation._replacement" in message
    assert Path(warning.filename).resolve() == Path(__file__).resolve()
    assert _ALIAS.__name__ == "old_function"
    assert ".. deprecated::" in (_ALIAS.__doc__ or "")
    assert "1.0.0" in (_ALIAS.__doc__ or "")


def test_alias_imports_the_target_on_the_first_call_only():
    alias = deprecated_alias(
        "unused_alias",
        "module_that_does_not_exist.missing_name",
        "1.0.0",
        remove_in="1.2.0",
    )
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ModuleNotFoundError):
            alias()


def test_remove_in_must_be_at_least_two_minor_versions_after_since():
    with pytest.raises(ValueError, match="two minor versions"):
        deprecated_alias(
            "old_function",
            __name__ + "._replacement",
            "1.0.0",
            remove_in="1.1.0",
        )

    deprecated_alias(
        "old_function",
        __name__ + "._replacement",
        "1.0.0",
        remove_in="1.2.0",
    )
    deprecated_alias(
        "old_function",
        __name__ + "._replacement",
        "1.0.0",
        remove_in="2.0.0",
    )


def _warn_from_test_module():
    warnings.warn("warning from the test module", DeprecationWarning, stacklevel=2)


def test_ini_filter_does_not_turn_a_test_module_warning_into_an_error():
    with warnings.catch_warnings(record=True) as record:
        _warn_from_test_module()
    assert any("warning from the test module" in str(w.message) for w in record)


def test_ini_filter_turns_a_tmmax_deprecation_warning_into_an_error():
    with pytest.raises(DeprecationWarning):
        warnings.warn_explicit(
            "warning attributed to a tmmax submodule",
            DeprecationWarning,
            filename=str(Path(tmmax.__file__).parent / "_deprecation.py"),
            lineno=1,
            module="tmmax._deprecation",
        )
