"""
Implementação das 5 métricas de avaliação:

  Métricas Base (LLM-as-judge):
    - F1-Score (harmônica entre recall e precision semânticos)
    - Clarity
    - Precision

  Métricas Derivadas:
    - Helpfulness  (=> combinação de F1 + Clarity)
    - Correctness  (=> combinação de F1 + Precision)

Cada métrica retorna um score [0.0, 1.0]. São usadas tanto pelo script
local de avaliação (src/evaluate.py) quanto por avaliadores do LangSmith
via `langsmith.evaluation.evaluate`.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate

from .utils import build_llm


# ---------------------------------------------------------------------------
# Parser de score emitido pelo juiz
# ---------------------------------------------------------------------------

_SCORE_RE = re.compile(r'"?score"?\s*[:=]\s*([0-9]*\.?[0-9]+)', re.IGNORECASE)


def _parse_score(raw: str) -> float:
    """Extrai um float entre 0 e 1 da resposta do juiz (JSON ou texto)."""
    if raw is None:
        return 0.0
    text = raw.strip()

    # Tenta JSON primeiro
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "score" in data:
            return max(0.0, min(1.0, float(data["score"])))
    except Exception:
        pass

    # Fallback regex
    m = _SCORE_RE.search(text)
    if m:
        try:
            return max(0.0, min(1.0, float(m.group(1))))
        except ValueError:
            return 0.0

    # Último fallback: primeiro número da string
    m2 = re.search(r"([0-9]*\.?[0-9]+)", text)
    if m2:
        try:
            return max(0.0, min(1.0, float(m2.group(1))))
        except ValueError:
            return 0.0
    return 0.0


# ---------------------------------------------------------------------------
# Juiz (LLM-as-judge) - prompts genéricos
# ---------------------------------------------------------------------------

_JUDGE_TEMPLATE = """Você é um juiz técnico rigoroso e imparcial avaliando a qualidade
de uma user story gerada a partir de um bug report.

Critério avaliado: {criterion_name}
Definição do critério: {criterion_definition}

Você receberá:
- O bug report original (input)
- A user story gerada pelo modelo (prediction)
- Uma user story de referência (reference)

Avalie **apenas** o critério acima. Seja rigoroso:
- 1.0 = excelente, cobre todos os pontos do critério
- 0.7-0.9 = bom, pequenos problemas
- 0.4-0.6 = mediano, problemas claros
- 0.0-0.3 = ruim ou ausente

Responda **somente** em JSON com esta estrutura:
{{"score": <float entre 0 e 1>, "reasoning": "<explicação curta>"}}

--- BUG REPORT ---
{bug_report}

--- PREDICTION ---
{prediction}

--- REFERENCE ---
{reference}
"""


_CRITERIA: dict[str, str] = {
    "f1_score": (
        "Equilíbrio entre completude (todos os pontos importantes da reference "
        "aparecem na prediction) e ausência de invenções. Pontue alto quando a "
        "prediction cobre os mesmos tópicos essenciais da reference sem omitir "
        "nem adicionar informação irrelevante."
    ),
    "clarity": (
        "Clareza, objetividade e estrutura da user story. Títulos no formato "
        "'Como <persona>, quero <ação> para <benefício>'. Critérios de aceite "
        "numerados ou em bullets, linguagem sem ambiguidade."
    ),
    "precision": (
        "Precisão técnica: os critérios de aceite são testáveis, específicos, "
        "sem conteúdo genérico ou alucinado. Dados de contexto do bug report "
        "(navegador, endpoint, erro, etc.) aparecem corretamente."
    ),
    "helpfulness": (
        "Quão útil a user story é para um time de engenharia conseguir "
        "implementar e validar a correção sem perguntas adicionais."
    ),
    "correctness": (
        "Correção factual: não contradiz o bug report, não inventa requisitos "
        "nem invalida o problema relatado. Alinhada à reference."
    ),
}


def _judge(
    criterion: str,
    bug_report: str,
    prediction: str,
    reference: str,
) -> float:
    """Chama o LLM juiz para uma métrica específica e retorna o score."""
    llm = build_llm(role="eval", temperature=0.0)
    prompt = ChatPromptTemplate.from_template(_JUDGE_TEMPLATE)
    chain = prompt | llm
    result = chain.invoke(
        {
            "criterion_name": criterion,
            "criterion_definition": _CRITERIA[criterion],
            "bug_report": bug_report,
            "prediction": prediction,
            "reference": reference,
        }
    )
    raw = result.content if isinstance(result, AIMessage) else str(result)
    return _parse_score(raw)


# ---------------------------------------------------------------------------
# API pública: evaluators para LangSmith (run, example) -> dict
# ---------------------------------------------------------------------------

def _prediction_text(run_outputs: Any) -> str:
    if run_outputs is None:
        return ""
    if isinstance(run_outputs, dict):
        for key in ("output", "prediction", "answer", "user_story", "text"):
            v = run_outputs.get(key)
            if isinstance(v, str):
                return v
            if hasattr(v, "content"):
                return str(v.content)
        # fallback
        return json.dumps(run_outputs, ensure_ascii=False)
    return str(run_outputs)


def _reference_text(example_outputs: Any) -> str:
    if example_outputs is None:
        return ""
    if isinstance(example_outputs, dict):
        # aceita tanto formato rico ("title" + "acceptance_criteria") quanto texto simples
        if "user_story" in example_outputs:
            return str(example_outputs["user_story"])
        if "title" in example_outputs or "acceptance_criteria" in example_outputs:
            title = example_outputs.get("title", "")
            ac = example_outputs.get("acceptance_criteria", []) or []
            priority = example_outputs.get("priority", "")
            parts = [f"Título: {title}"]
            if ac:
                parts.append("Critérios de aceite:")
                for i, c in enumerate(ac, 1):
                    parts.append(f"  {i}. {c}")
            if priority:
                parts.append(f"Prioridade: {priority}")
            return "\n".join(parts)
        return json.dumps(example_outputs, ensure_ascii=False)
    return str(example_outputs)


def _bug_report_text(example_inputs: Any) -> str:
    if isinstance(example_inputs, dict):
        if "bug_report" in example_inputs:
            return str(example_inputs["bug_report"])
        return json.dumps(example_inputs, ensure_ascii=False)
    return str(example_inputs)


def _make_evaluator(name: str) -> Callable[..., dict[str, Any]]:
    """Factory: gera uma função evaluator no formato esperado pelo LangSmith."""

    def evaluator(run, example) -> dict[str, Any]:
        bug = _bug_report_text(getattr(example, "inputs", None) or {})
        pred = _prediction_text(getattr(run, "outputs", None) or {})
        ref = _reference_text(getattr(example, "outputs", None) or {})
        score = _judge(name, bug, pred, ref)
        return {"key": name, "score": score}

    evaluator.__name__ = f"{name}_evaluator"
    return evaluator


# Evaluators individuais (usados com langsmith.evaluation.evaluate)
f1_score_evaluator = _make_evaluator("f1_score")
clarity_evaluator = _make_evaluator("clarity")
precision_evaluator = _make_evaluator("precision")
helpfulness_evaluator = _make_evaluator("helpfulness")
correctness_evaluator = _make_evaluator("correctness")


ALL_EVALUATORS = [
    f1_score_evaluator,
    clarity_evaluator,
    precision_evaluator,
    helpfulness_evaluator,
    correctness_evaluator,
]


# ---------------------------------------------------------------------------
# API para uso local (sem LangSmith)
# ---------------------------------------------------------------------------

def score_all(
    bug_report: str,
    prediction: str,
    reference: str,
) -> dict[str, float]:
    """Calcula as 5 métricas para uma única amostra (modo local)."""
    return {
        "f1_score": _judge("f1_score", bug_report, prediction, reference),
        "clarity": _judge("clarity", bug_report, prediction, reference),
        "precision": _judge("precision", bug_report, prediction, reference),
        "helpfulness": _judge("helpfulness", bug_report, prediction, reference),
        "correctness": _judge("correctness", bug_report, prediction, reference),
    }
