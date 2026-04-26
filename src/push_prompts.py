"""
Push de prompts otimizados ao LangSmith Prompt Hub.

Lê `prompts/bug_to_user_story_v2.yml` e publica no LangSmith como
`{LANGSMITH_USERNAME}/bug_to_user_story_v2`, incluindo metadados (tags,
descrição e técnicas utilizadas).

Uso:
    python src/push_prompts.py
    python src/push_prompts.py prompts/bug_to_user_story_v2.yml
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Permite `python src/push_prompts.py`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.utils import (  # type: ignore[no-redef]
        PROMPTS_DIR,
        get_username,
        load_yaml_prompt,
        yaml_to_chat_prompt,
    )
else:
    from .utils import (
        PROMPTS_DIR,
        get_username,
        load_yaml_prompt,
        yaml_to_chat_prompt,
    )


DEFAULT_PROMPT_FILE = PROMPTS_DIR / "bug_to_user_story_v2.yml"


def push_prompt(prompt_file: Path) -> str:
    """Publica o prompt no LangSmith e retorna a URL/identificador público."""
    from langsmith import Client
    client = Client()
    yaml_data: dict[str, Any] = load_yaml_prompt(prompt_file)

    username = get_username()
    local_name = yaml_data.get("name") or prompt_file.stem
    repo_name = f"{username}/{local_name}"

    chat_prompt = yaml_to_chat_prompt(yaml_data)

    meta = yaml_data.get("metadata") or {}
    techniques = meta.get("techniques", [])
    tags = meta.get("tags", []) + [f"techniques:{','.join(techniques)}"] if techniques else meta.get("tags", [])
    description = yaml_data.get("description") or ""

    print(f"[push] publicando prompt em {repo_name}...")

    # hub.push aceita `object`, `description` e às vezes `tags`.
    # Usamos try/except para compatibilidade entre versões do SDK.
    try:
        url = client.push_prompt(
            repo_name,
            object=chat_prompt,
            description=description,
            tags=tags,
            is_public=True,
        )
    except TypeError:
        url = client.push_prompt(repo_name, object=chat_prompt)

    print(f"[push] publicado com sucesso: {url}")
    return url


def main() -> int:
    arg = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_PROMPT_FILE)
    prompt_file = Path(arg)
    if not prompt_file.exists():
        print(f"[erro] prompt não encontrado: {prompt_file}", file=sys.stderr)
        return 2
    try:
        push_prompt(prompt_file)
    except Exception as e:
        print(f"[erro] falha ao publicar o prompt: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
