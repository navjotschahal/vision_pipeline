"""Strict reading of YAML configuration sections, with the file and key in every error.

Robot and rig files are edited by hand, so a misspelt key must fail loudly instead of
silently falling back to a default. :class:`ConfigReader` wraps one mapping, hands out
typed values, and :meth:`ConfigReader.finish` rejects any key nobody asked for, listing
the keys that are allowed.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from vision_pipeline.config import ConfigError

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_MISSING: Any = object()


class ConfigReader:
    """One mapping of a configuration file; ``where`` is ``file: key.path`` for messages."""

    def __init__(self, data: object, where: str) -> None:
        if not isinstance(data, Mapping):
            raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
        self._data: Mapping[str, Any] = data
        self.where = where
        self._used: set[str] = set()

    def error(self, key: str, message: str) -> ConfigError:
        return ConfigError(f"{self.where}.{key}: {message}" if key else f"{self.where}: {message}")

    def has(self, key: str) -> bool:
        return key in self._data and self._data[key] is not None

    def raw(self, key: str, default: Any = _MISSING) -> Any:
        self._used.add(key)
        if key not in self._data:
            if default is _MISSING:
                raise self.error(key, "is required")
            return default
        return self._data[key]

    def text(self, key: str, default: Any = _MISSING) -> Any:
        value = self.raw(key, default)
        if value is default and default is not _MISSING:
            return value
        if not isinstance(value, str) or not value.strip():
            raise self.error(key, "must be a non-empty string")
        return value.strip()

    def integer(self, key: str, default: Any = _MISSING) -> Any:
        value = self.raw(key, default)
        if value is default and default is not _MISSING:
            return value
        if isinstance(value, bool) or not isinstance(value, int):
            raise self.error(key, "must be an integer")
        return value

    def number(self, key: str, default: Any = _MISSING) -> Any:
        value = self.raw(key, default)
        if value is None or (value is default and default is not _MISSING):
            return value
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise self.error(key, "must be a number")
        return float(value)

    def texts(self, key: str, default: Any = _MISSING) -> Any:
        value = self.raw(key, default)
        if value is default and default is not _MISSING:
            return value
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise self.error(key, "must be a list of strings")
        return tuple(value)

    def numbers(self, key: str, length: int, default: Any = _MISSING) -> Any:
        value = self.raw(key, default)
        if value is default and default is not _MISSING:
            return value
        if (
            not isinstance(value, list)
            or len(value) != length
            or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in value)
        ):
            raise self.error(key, f"must be a list of {length} numbers")
        return tuple(float(v) for v in value)

    def path(self, key: str, *, must_exist: bool = True) -> Path:
        """``~`` expands; a relative path is relative to the repository root."""

        value = Path(self.text(key)).expanduser()
        path = value if value.is_absolute() else REPOSITORY_ROOT / value
        if must_exist and not path.exists():
            raise self.error(key, f"{path} does not exist")
        return path

    def section(self, key: str, *, optional: bool = False) -> ConfigReader | None:
        if optional and not self.has(key):
            self._used.add(key)
            return None
        return ConfigReader(self.raw(key), f"{self.where}.{key}")

    def key_names(self) -> list[str]:
        return [str(key) for key in self._data]

    def finish(self) -> None:
        unknown = sorted(str(key) for key in self._data if key not in self._used)
        if unknown:
            raise ConfigError(
                f"{self.where}: unknown key(s) {unknown}; allowed: {sorted(self._used)}"
            )


def open_config(path: Path) -> ConfigReader:
    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise ConfigError(f"{path}: cannot read: {error}") from error
    return ConfigReader(data, _display(path))


def _display(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPOSITORY_ROOT))
    except ValueError:
        return str(path)


def resolve_config(name_or_path: str | Path, directory: Path, kind: str) -> Path:
    """A path as given, or ``<directory>/<name>.yaml`` for a bare name."""

    candidate = Path(name_or_path).expanduser()
    if candidate.suffix in (".yaml", ".yml") or candidate.parent != Path("."):
        path = candidate if candidate.is_absolute() else Path.cwd() / candidate
        if not path.is_file() and (REPOSITORY_ROOT / candidate).is_file():
            path = REPOSITORY_ROOT / candidate
    else:
        path = directory / f"{name_or_path}.yaml"
    if not path.is_file():
        known = sorted(p.stem for p in directory.glob("*.yaml"))
        raise ConfigError(f"no {kind} {str(name_or_path)!r}; known {kind}s in {directory}: {known}")
    return path


__all__ = ["REPOSITORY_ROOT", "ConfigReader", "open_config", "resolve_config"]
