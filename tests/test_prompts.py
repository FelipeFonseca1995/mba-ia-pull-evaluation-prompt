"""
Testes de validação do prompt otimizado (v2).

Rodar com:
    pytest tests/test_prompts.py -v
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT_V2_PATH = PROJECT_ROOT / "prompts" / "bug_to_user_story_v2.yml"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def prompt_data() -> dict:
    """Carrega o YAML do prompt v2 uma única vez para todos os testes."""
    assert PROMPT_V2_PATH.exists(), (
        f"Prompt otimizado não encontrado em {PROMPT_V2_PATH}. "
        "Rode o pipeline de refatoração antes de executar os testes."
    )
    with PROMPT_V2_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def full_text(prompt_data: dict) -> str:
    """Concatena system_prompt + user_prompt para inspeção textual."""
    return "\n".join([
        str(prompt_data.get("system_prompt", "")),
        str(prompt_data.get("user_prompt", "")),
    ])


# ---------------------------------------------------------------------------
# Testes obrigatórios
# ---------------------------------------------------------------------------

def test_prompt_has_system_prompt(prompt_data: dict) -> None:
    """1) O campo `system_prompt` existe e não está vazio."""
    assert "system_prompt" in prompt_data, "Campo 'system_prompt' ausente no YAML."
    system_prompt = prompt_data["system_prompt"]
    assert isinstance(system_prompt, str), "'system_prompt' deve ser string."
    assert system_prompt.strip(), "'system_prompt' não pode estar vazio."
    # Heurística mínima de qualidade: prompt otimizado não pode ser trivial
    assert len(system_prompt.strip()) >= 50, (
        "'system_prompt' muito curto para um prompt otimizado."
    )


def test_prompt_has_role_definition(full_text: str) -> None:
    """2) O prompt define uma persona clara (Role Prompting)."""
    # Aceita variações: 'Você é um/uma ...', 'Act as ...', 'You are ...'
    role_patterns = [
        r"você é (?:um|uma)\b",
        r"voce e (?:um|uma)\b",
        r"\byou are (?:an?|the)\b",
        r"\bact as (?:an?|the)\b",
        r"\bpersona\b",
        r"\bproduct manager\b",
    ]
    text_lower = full_text.lower()
    matches = [p for p in role_patterns if re.search(p, text_lower)]
    assert matches, (
        "Nenhuma definição de persona encontrada. "
        "Inclua algo como 'Você é um(a) Product Manager sênior...'."
    )


def test_prompt_mentions_format(full_text: str) -> None:
    """3) O prompt exige formato (Markdown ou estrutura de user story padrão)."""
    format_signals = [
        r"\bmarkdown\b",
        r"##\s+t[íi]tulo",
        r"como\s+<[^>]+>,\s+quero",  # template literal
        r"como\s+\w+.*quero.*para",   # user story freeform
        r"crit[ée]rios\s+de\s+aceite",
        r"acceptance\s+criteria",
    ]
    text_lower = full_text.lower()
    matches = [p for p in format_signals if re.search(p, text_lower)]
    assert matches, (
        "O prompt deve exigir um formato explícito (Markdown, 'Como <persona>, "
        "quero... para...', ou seção de Critérios de Aceite)."
    )


def test_prompt_has_few_shot_examples(full_text: str) -> None:
    """4) O prompt contém pelo menos 2 exemplos (Few-shot Learning)."""
    text_lower = full_text.lower()

    # Sinais de exemplos: ENTRADA/SAÍDA, Input/Output, Exemplo N, ### Example
    entrada_count = len(re.findall(r"\bentrada\s*[:\-]", text_lower))
    saida_count = len(re.findall(r"\bsa[íi]da\s*[:\-]", text_lower))
    input_count = len(re.findall(r"\binput\s*[:\-]", text_lower))
    output_count = len(re.findall(r"\boutput\s*[:\-]", text_lower))
    exemplo_count = len(re.findall(r"\bexemplo\s*\d+\b|\bexample\s*\d+\b", text_lower))

    pair_count = min(entrada_count, saida_count) + min(input_count, output_count)

    assert pair_count >= 2 or exemplo_count >= 2, (
        "O prompt deve conter pelo menos 2 exemplos de entrada/saída "
        "(técnica Few-shot Learning)."
    )


def test_prompt_no_todos(prompt_data: dict) -> None:
    """5) Nenhum [TODO], TBD ou placeholder esquecido no texto."""
    suspicious = [
        r"\[TODO\]",
        r"\bTODO\b",
        r"\bTBD\b",
        r"\bFIXME\b",
        r"\[CONFIRMAR\]",
        r"\bxxxx+\b",
        r"<preencher>",
    ]
    # Junta todos os campos textuais relevantes
    blob = "\n".join([
        str(prompt_data.get("system_prompt", "")),
        str(prompt_data.get("user_prompt", "")),
        str(prompt_data.get("description", "")),
        str((prompt_data.get("metadata") or {}).get("notes", "")),
    ])
    for pat in suspicious:
        m = re.search(pat, blob)
        assert m is None, f"Placeholder esquecido encontrado: {m.group(0)!r}"


def test_minimum_techniques(prompt_data: dict) -> None:
    """6) Ao menos 2 técnicas estão listadas nos metadados."""
    metadata = prompt_data.get("metadata") or {}
    techniques = metadata.get("techniques", [])
    assert isinstance(techniques, list), "'metadata.techniques' deve ser uma lista."
    # Remove entradas vazias/None
    techniques = [t for t in techniques if isinstance(t, str) and t.strip()]
    assert len(techniques) >= 2, (
        "metadata.techniques deve listar pelo menos 2 técnicas "
        f"(atualmente: {techniques!r})."
    )
    # Few-shot é obrigatório pelo desafio
    joined = " | ".join(t.lower() for t in techniques)
    assert "few-shot" in joined or "few shot" in joined, (
        "A técnica 'Few-shot Learning' é obrigatória e deve aparecer em "
        "metadata.techniques."
    )
