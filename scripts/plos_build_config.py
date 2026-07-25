from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PlosBuildConfig:
    file: Path
    root: Path
    data: dict[str, Any]

    @property
    def build_id(self) -> str:
        value = self.data.get("build_id")
        if not isinstance(value, str) or not value.strip():
            raise RuntimeError("Build configuration requires a non-empty build_id.")
        return value

    def path(self, key: str) -> Path:
        paths = self.data.get("paths", {})
        value = paths.get(key)
        if not isinstance(value, str) or not value.strip():
            raise RuntimeError(f"Build configuration is missing paths.{key}.")
        return (self.root / value).resolve()

    def resolve(self, value: str) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise RuntimeError("Cannot resolve an empty configured path.")
        return (self.root / expand_placeholders(value, self.data)).resolve()


def _nested_value(data: dict[str, Any], dotted_key: str) -> Any:
    value: Any = data
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise RuntimeError(f"Unknown build-config placeholder: {dotted_key}")
        value = value[part]
    return value


def expand_placeholders(value: str, data: dict[str, Any]) -> str:
    output = value
    while "{" in output:
        start = output.find("{")
        end = output.find("}", start + 1)
        if end < 0:
            raise RuntimeError(f"Unclosed build-config placeholder: {value}")
        key = output[start + 1 : end]
        replacement = _nested_value(data, key)
        if not isinstance(replacement, (str, int, float)):
            raise RuntimeError(f"Build-config placeholder is not scalar: {key}")
        output = output[:start] + str(replacement) + output[end + 1 :]
    return output


def load_build_config(config_path: str | Path) -> PlosBuildConfig:
    file = Path(config_path).resolve()
    if not file.is_file():
        raise RuntimeError(f"Build configuration not found: {file}")
    data = json.loads(file.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise RuntimeError(
            f"Unsupported build configuration schema_version={data.get('schema_version')!r}; expected 1."
        )
    project_root = data.get("project_root", "..")
    if not isinstance(project_root, str) or not project_root:
        raise RuntimeError("Build configuration requires project_root.")
    root = (file.parent / project_root).resolve()
    if not root.is_dir():
        raise RuntimeError(f"Configured project root does not exist: {root}")
    config = PlosBuildConfig(file=file, root=root, data=data)
    config.build_id
    for key in [
        "remediation_dir",
        "remediation_manifest",
        "sources_dir",
        "tables_dir",
        "figures_dir",
        "figure_source_data_dir",
        "submission_dir",
        "qa_dir",
        "release_dir",
    ]:
        resolved = config.path(key)
        if not resolved.is_relative_to(root):
            raise RuntimeError(
                f"Configured paths.{key} escapes the project root: {resolved}"
            )
    return config
