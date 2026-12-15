"""人设 YAML 的加载和校验。"""

from pathlib import Path

import yaml
from pydantic import ValidationError

from .models import Persona


class PersonaError(ValueError):
    """人设目录或文件不合法。"""


class PersonaCatalog:
    """启动时加载目录下全部人设；id 重复直接报错，不静默覆盖。"""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise PersonaError(f"人设目录不存在：{self.directory}")
        self._personas: dict[str, Persona] = {}
        for path in sorted((*self.directory.glob("*.yaml"), *self.directory.glob("*.yml"))):
            self._load(path)
        if not self._personas:
            raise PersonaError(f"人设目录里没有 YAML：{self.directory}")

    def _load(self, path: Path) -> None:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise PersonaError(f"人设不是合法 YAML：{path}\n{exc}") from exc
        try:
            persona = Persona.model_validate(data)
        except ValidationError as exc:
            raise PersonaError(f"人设不合法：{path}\n{exc}") from exc
        if persona.id in self._personas:
            raise PersonaError(f"人设 id 重复：{persona.id}（{path}）")
        self._personas[persona.id] = persona

    def get(self, persona_id: str) -> Persona:
        try:
            return self._personas[persona_id]
        except KeyError as exc:
            raise PersonaError(f"没有这个人设：{persona_id}") from exc

    def ids(self) -> list[str]:
        return sorted(self._personas)
