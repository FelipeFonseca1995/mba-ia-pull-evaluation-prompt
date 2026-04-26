"""
Funções auxiliares para manipulação de prompts (YAML),
dataset (JSONL), variáveis de ambiente e carregamento dos LLMs.

Suporta multi-provider: OpenAI e Gemini (Google).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Carrega .env uma única vez
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
DATASETS_DIR = PROJECT_ROOT / "datasets"


# ---------------------------------------------------------------------------
# Arquivos (YAML / JSONL)
# ---------------------------------------------------------------------------

def load_yaml_prompt(path: str | Path) -> dict[str, Any]:
    """Lê um arquivo YAML de prompt e retorna como dict."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml_prompt(path: str | Path, data: dict[str, Any]) -> None:
    """Salva um dict como YAML com formatação legível."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            data,
            f,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
            width=100,
        )


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Lê um arquivo JSONL e retorna lista de dicionários."""
    path = Path(path)
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


# ---------------------------------------------------------------------------
# Variáveis de ambiente
# ---------------------------------------------------------------------------

def require_env(var: str) -> str:
    """Lê uma variável de ambiente obrigatória ou lança ValueError."""
    value = os.getenv(var)
    if not value:
        raise ValueError(
            f"Variável de ambiente obrigatória não definida: {var}. "
            "Verifique seu arquivo .env."
        )
    return value


def get_provider() -> str:
    """Retorna o provider atual (openai|gemini)."""
    return (os.getenv("LLM_PROVIDER") or "openai").strip().lower()


def get_username() -> str:
    """Username do LangSmith (para push de prompts versionados)."""
    return require_env("LANGSMITH_USERNAME")


# ---------------------------------------------------------------------------
# LLM factory (multi-provider)
# ---------------------------------------------------------------------------

def build_llm(role: str = "answer", temperature: float = 0.0):
    """
    Constrói a instância de LLM adequada baseada em LLM_PROVIDER.

    role: "answer" (gera user story) ou "eval" (avalia a resposta).
    """
    provider = get_provider()

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        model_env = "OPENAI_ANSWER_MODEL" if role == "answer" else "OPENAI_EVAL_MODEL"
        default = "gpt-4o-mini" if role == "answer" else "gpt-4o"
        model = os.getenv(model_env, default)
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=require_env("OPENAI_API_KEY"),
        )

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        model_env = "GEMINI_ANSWER_MODEL" if role == "answer" else "GEMINI_EVAL_MODEL"
        default = "gemini-2.5-flash"
        model = os.getenv(model_env, default)
        return ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            google_api_key=require_env("GOOGLE_API_KEY"),
        )

    raise ValueError(
        f"LLM_PROVIDER inválido: {provider!r}. Use 'openai' ou 'gemini'."
    )


# ---------------------------------------------------------------------------
# Prompt -> ChatPromptTemplate
# ---------------------------------------------------------------------------

def yaml_to_chat_prompt(yaml_data: dict[str, Any]):
    """
    Converte o YAML de prompt (system/user) em ChatPromptTemplate do LangChain.

    Formato esperado do YAML:
      system_prompt: "..."
      user_prompt: "..."
      input_variables: ["bug_report"]
    """
    from langchain_core.prompts import ChatPromptTemplate

    system_prompt = yaml_data.get("system_prompt", "")
    user_prompt = yaml_data.get("user_prompt", "{bug_report}")

    return ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", user_prompt),
    ])


# ---------------------------------------------------------------------------
# Formatação de relatório de métricas
# ---------------------------------------------------------------------------

def format_metrics_report(
    prompt_name: str,
    metrics: dict[str, float],
    threshold: float = 0.9,
) -> str:
    """Gera um relatório textual estilo CLI com ✓/✗ por métrica."""

    derived = ["helpfulness", "correctness"]
    base = ["f1_score", "clarity", "precision"]

    lines: list[str] = []
    lines.append("=" * 50)
    lines.append(f"Prompt: {prompt_name}")
    lines.append("=" * 50)
    lines.append("")
    lines.append("Métricas Derivadas:")
    for key in derived:
        score = metrics.get(key, 0.0)
        check = "✓" if score >= threshold else "✗"
        label = key.capitalize()
        lines.append(f"  - {label}: {score:.2f} {check}")

    lines.append("")
    lines.append("Métricas Base:")
    pretty = {"f1_score": "F1-Score", "clarity": "Clarity", "precision": "Precision"}
    for key in base:
        score = metrics.get(key, 0.0)
        check = "✓" if score >= threshold else "✗"
        lines.append(f"  - {pretty[key]}: {score:.2f} {check}")

    lines.append("")
    below = [k for k in derived + base if metrics.get(k, 0.0) < threshold]
    if below:
        lines.append("❌ STATUS: REPROVADO")
        lines.append(f"⚠️  Métricas abaixo de {threshold}: {', '.join(below)}")
    else:
        lines.append(f"✅ STATUS: APROVADO - Todas as métricas >= {threshold}")

    return "\n".join(lines)
