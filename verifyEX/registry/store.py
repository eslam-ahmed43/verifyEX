from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import sys
import shutil
import warnings
from dataclasses import dataclass, field, asdict
from pathlib import Path

from verifyEX.core import BaseVerifier


@dataclass
class RegistryEntry:
    name: str
    version: str
    author: str
    description: str
    tags: list[str] = field(default_factory=list)
    verifier_class: str = ""
    module_name: str = ""
    module_path: str = ""
    config: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RegistryEntry":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class VerifierRegistry:
    def __init__(self, registry_dir: str | Path = "~/.verifyEX/registry"):
        self.registry_dir = Path(registry_dir).expanduser()
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.registry_dir / "index.json"
        self._index: dict[str, RegistryEntry] = self._load_index()

    def _load_index(self) -> dict[str, RegistryEntry]:
        if not self._index_path.exists():
            return {}
        with open(self._index_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {k: RegistryEntry.from_dict(v) for k, v in raw.items()}

    def _save_index(self) -> None:
        temporary = self._index_path.with_name(f"index.{os.getpid()}.tmp")
        with open(temporary, "w", encoding="utf-8") as f:
            json.dump(
                {k: v.to_dict() for k, v in self._index.items()},
                f,
                indent=2,
            )
        os.replace(temporary, self._index_path)

    def _dir_for(self, name: str) -> Path:
        if not isinstance(name, str) or not _NAME.match(name) or ".." in name:
            raise ValueError(
                f"invalid verifier name {name!r}: use letters, digits, '.', '_' or '-' "
                "and start with a letter or digit"
            )
        root = self.registry_dir.resolve()
        path = (root / name).resolve()
        if path.parent != root:
            raise ValueError(f"invalid verifier name {name!r}")
        return path

    def publish(
        self,
        verifier: BaseVerifier,
        name: str,
        author: str = "anonymous",
        description: str = "",
        tags: list[str] | None = None,
    ) -> RegistryEntry:
        self._index = self._load_index()
        verifier_class = type(verifier)
        module_name = verifier_class.__module__
        if module_name == "__main__":
            module_name = ""
        config = dict(getattr(verifier, "_init_kwargs", {}) or {})
        if not getattr(verifier, "_init_kwargs_complete", True):
            warnings.warn(
                f"{verifier_class.__name__} was created with arguments that cannot be stored as JSON "
                "(for example a function); pull() will create it with default settings",
                stacklevel=2,
            )
        module = sys.modules.get(verifier_class.__module__)
        module_file = getattr(module, "__file__", None) or ""

        dest_dir = self._dir_for(name)
        dest_dir.mkdir(parents=True, exist_ok=True)

        if module_file and Path(module_file).exists():
            src = Path(module_file)
            dest = dest_dir / src.name
            dest.write_bytes(src.read_bytes())
            stored_module_path = str(dest)
        else:
            stored_module_path = module_file

        entry = RegistryEntry(
            name=name,
            version=getattr(verifier, "version", "0.1.0"),
            author=author,
            description=description,
            tags=tags or [],
            verifier_class=verifier_class.__name__,
            module_name=module_name,
            module_path=stored_module_path,
            config=config,
        )
        self._index[name] = entry
        self._save_index()
        return entry

    def pull(self, name: str) -> BaseVerifier:
        self._index = self._load_index()
        if name not in self._index:
            raise KeyError(f"Verifier '{name}' not found in registry.")

        entry = self._index[name]

        if entry.module_name and entry.module_name in sys.modules:
            mod = sys.modules[entry.module_name]
            cls = getattr(mod, entry.verifier_class)
            return cls(**entry.config)

        if entry.module_name:
            try:
                mod = importlib.import_module(entry.module_name)
                cls = getattr(mod, entry.verifier_class)
                return cls(**entry.config)
            except (ImportError, ModuleNotFoundError):
                pass

        module_path = Path(entry.module_path)
        if not module_path.exists():
            raise FileNotFoundError(
                f"Module file for '{name}' not found at {module_path}"
            )

        parent = str(module_path.parent.parent)
        if parent not in sys.path:
            sys.path.insert(0, parent)

        pkg_name = module_path.parent.name
        pkg_init = module_path.parent / "__init__.py"
        if not pkg_init.exists():
            pkg_init.touch()

        spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.{module_path.stem}", module_path,
            submodule_search_locations=[]
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"{pkg_name}.{module_path.stem}"] = mod
        spec.loader.exec_module(mod)

        cls = getattr(mod, entry.verifier_class)
        return cls(**entry.config)

    def list_verifiers(self, tag: str | None = None) -> list[RegistryEntry]:
        entries = list(self._index.values())
        if tag:
            entries = [e for e in entries if tag in e.tags]
        return sorted(entries, key=lambda e: e.name)

    def remove(self, name: str) -> None:
        self._index = self._load_index()
        if name not in self._index:
            raise KeyError(f"Verifier '{name}' not found in registry.")
        dest_dir = self._dir_for(name)
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        del self._index[name]
        self._save_index()

    def info(self, name: str) -> RegistryEntry:
        if name not in self._index:
            raise KeyError(f"Verifier '{name}' not found in registry.")
        return self._index[name]
