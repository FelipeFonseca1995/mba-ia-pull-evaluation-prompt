"""
Pull de prompts do LangSmith Prompt Hub.

Faz pull do prompt `leonanluppi/bug_to_user_story_v1` (ou o indicado via
argumento) e salva localmente em prompts/<nome>.yml no formato esperado
pelo projeto (system_prompt, user_prompt, input_variables, metadata).

Uso:
    python src/pull_prompts.py
    python src/pull_prompts.py leonanluppi/bug_to_user_story_v1
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Permite `python src/pull_prompts.py`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.utils import PROMPTS_DIR, save_yaml_prompt  # type: ignore[no-redef]
else:
    from .utils import PROMPTS_DIR, save_yaml_prompt


DEFAULT_PROMPT = "leonanluppi/bug_to_user_story_v1"


# ---------------------------------------------------------------------------
# Conversão de um objeto de prompt do LangSmith para o schema YAML local
# ---------------------------------------------------------------------------

def _extract_messages(pulled: Any) -> tuple[str, str]:
    """
    Extrai (system_prompt, user_prompt) do objeto retornado pelo hub.
    Aceita ChatPromptTemplate, PromptTemplate ou objetos similares.
    """
    # Caso 1: ChatPromptTemplate / ChatPromptValue com `messages`
    messages = getattr(pulled, "messages", None)
    if messages:
        system_prompt = ""
        user_prompt = ""
        for m in messages:
            # Pode ser MessagePromptTemplate (tem .prompt.template)
            role = getattr(m, "role", None) or getattr(m, "type", None) or ""
            template = ""
            if hasattr(m, "prompt") and hasattr(m.prompt, "template"):
                template = m.prompt.template
            elif hasattr(m, "content"):
                template = m.content
            role_l = str(role).lower()
            if "system" in role_l or m.__class__.__name__.lower().startswith("system"):
                system_prompt = template
            else:
                user_prompt = template
        if system_prompt or user_prompt:
            return system_prompt, user_prompt

    # Caso 2: PromptTemplate simples
    if hasattr(pulled, "template"):
        return "", pulled.template

    # Caso 3: dict (hub às vezes devolve dicts)
    if isinstance(pulled, dict):
        sys_p = pulled.get("system_prompt") or pulled.get("system") or ""
        usr_p = pulled.get("user_prompt") or pulled.get("human") or pulled.get("template") or ""
        return str(sys_p), str(usr_p)

    # Fallback: stringify
    return "", str(pulled)


def _extract_input_variables(pulled: Any) -> list[str]:
    iv = getattr(pulled, "input_variables", None)
    if iv:
        return list(iv)
    if isinstance(pulled, dict) and "input_variables" in pulled:
        return list(pulled["input_variables"])
    return ["bug_report"]


# ---------------------------------------------------------------------------
# Pull + save
# ---------------------------------------------------------------------------

def pull_prompt(prompt_id: str = DEFAULT_PROMPT, output_dir: Path = PROMPTS_DIR) -> Path:
    """
    Faz pull do prompt via `langchain.hub` e salva em YAML.
    Retorna o caminho do arquivo salvo.
    """
    from langchain import hub

    print(f"[pull] baixando prompt {prompt_id!r} do LangSmith Prompt Hub...")
    pulled = hub.pull(prompt_id)

    system_prompt, user_prompt = _extract_messages(pulled)
    input_variables = _extract_input_variables(pulled)

    # Nome local: última parte após a /
    local_name = prompt_id.split("/")[-1]
    target = output_dir / f"{local_name}.yml"

    data = {
        "name": local_name,
        "version": 1,
        "description": f"Prompt puxado do LangSmith Prompt Hub: {prompt_id}",
        "system_prompt": system_prompt or "",
        "user_prompt": user_prompt or "{bug_report}",
        "input_variables": input_variables,
        "metadata": {
            "source": prompt_id,
            "techniques": [],
            "tags": ["pulled", "baseline"],
        },
    }

    save_yaml_prompt(target, data)
    print(f"[pull] salvo em {target}")
    return target


def main() -> int:
    prompt_id = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PROMPT
    try:
        pull_prompt(prompt_id)
    except Exception as e:
        print(f"[erro] falha ao baixar o prompt: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
