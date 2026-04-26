"""
Script de avaliação automática.

Fluxo:
1. Carrega o prompt v2 (ou o indicado via --prompt) como ChatPromptTemplate.
2. Carrega o dataset bug_to_user_story.jsonl.
3. Faz upload/sincronização do dataset no LangSmith (idempotente por nome).
4. Executa `langsmith.evaluation.evaluate` rodando o prompt contra o dataset
   e aplicando os 5 avaliadores definidos em src/metrics.py.
5. Imprime o relatório final no formato do CLI do desafio.

Uso:
    python src/evaluate.py                         # usa bug_to_user_story_v2.yml
    python src/evaluate.py --prompt v1             # avalia bug_to_user_story_v1.yml
    python src/evaluate.py --prompt prompts/bug_to_user_story_v2.yml
    python src/evaluate.py --local                 # avalia localmente (sem LangSmith)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from statistics import mean
from typing import Any

# Permite `python src/evaluate.py`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.metrics import ALL_EVALUATORS, score_all  # type: ignore[no-redef]
    from src.utils import (  # type: ignore[no-redef]
        DATASETS_DIR,
        PROMPTS_DIR,
        build_llm,
        format_metrics_report,
        get_username,
        load_jsonl,
        load_yaml_prompt,
        yaml_to_chat_prompt,
    )
else:
    from .metrics import ALL_EVALUATORS, score_all
    from .utils import (
        DATASETS_DIR,
        PROMPTS_DIR,
        build_llm,
        format_metrics_report,
        get_username,
        load_jsonl,
        load_yaml_prompt,
        yaml_to_chat_prompt,
    )


DATASET_NAME = "bug_to_user_story_eval"
DATASET_FILE = DATASETS_DIR / "bug_to_user_story.jsonl"


# ---------------------------------------------------------------------------
# Resolver caminho do prompt
# ---------------------------------------------------------------------------

def resolve_prompt_path(arg: str) -> Path:
    """Aceita 'v1', 'v2' ou um path completo."""
    if arg in ("v1", "v2"):
        return PROMPTS_DIR / f"bug_to_user_story_{arg}.yml"
    return Path(arg)


def build_chain(prompt_path: Path):
    yaml_data = load_yaml_prompt(prompt_path)
    prompt = yaml_to_chat_prompt(yaml_data)
    llm = build_llm(role="answer", temperature=0.0)
    return prompt | llm


# ---------------------------------------------------------------------------
# Sincroniza dataset no LangSmith (idempotente)
# ---------------------------------------------------------------------------

def ensure_langsmith_dataset() -> str:
    from langsmith import Client

    client = Client()
    examples = load_jsonl(DATASET_FILE)

    existing = list(client.list_datasets(dataset_name=DATASET_NAME))
    if existing:
        dataset = existing[0]
        # Se o dataset já tem exemplos, não re-envia
        if any(True for _ in client.list_examples(dataset_id=dataset.id)):
            return dataset.name
    else:
        dataset = client.create_dataset(
            dataset_name=DATASET_NAME,
            description="15 bug reports (5 simples, 7 médios, 3 complexos) "
                        "para avaliar a conversão em user stories.",
        )

    client.create_examples(
        dataset_id=dataset.id,
        inputs=[{"bug_report": e["input"]["bug_report"]} for e in examples],
        outputs=[e["expected_output"] for e in examples],
        metadata=[{"id": e["id"], "complexity": e["complexity"]} for e in examples],
    )
    return dataset.name


# ---------------------------------------------------------------------------
# Execução LangSmith
# ---------------------------------------------------------------------------

def run_langsmith_eval(prompt_path: Path, prompt_label: str) -> dict[str, float]:
    from langsmith.evaluation import evaluate

    chain = build_chain(prompt_path)
    dataset_name = ensure_langsmith_dataset()

    def predict(example_input: dict[str, Any]) -> dict[str, Any]:
        msg = chain.invoke({"bug_report": example_input["bug_report"]})
        content = getattr(msg, "content", None) or str(msg)
        return {"output": content}

    results = evaluate(
        predict,
        data=dataset_name,
        evaluators=ALL_EVALUATORS,
        experiment_prefix=prompt_label,
        metadata={"prompt_file": str(prompt_path.name)},
    )

    # Agrega médias por métrica
    agg: dict[str, list[float]] = {}
    for row in results:
        eval_results = row.get("evaluation_results", {}).get("results", [])
        for r in eval_results:
            key = r.key
            agg.setdefault(key, []).append(float(r.score or 0.0))

    return {k: mean(v) if v else 0.0 for k, v in agg.items()}


# ---------------------------------------------------------------------------
# Execução local (sem LangSmith) - fallback
# ---------------------------------------------------------------------------

def run_local_eval(prompt_path: Path) -> dict[str, float]:
    chain = build_chain(prompt_path)
    examples = load_jsonl(DATASET_FILE)

    agg: dict[str, list[float]] = {
        "f1_score": [],
        "clarity": [],
        "precision": [],
        "helpfulness": [],
        "correctness": [],
    }

    for ex in examples:
        msg = chain.invoke({"bug_report": ex["input"]["bug_report"]})
        prediction = getattr(msg, "content", None) or str(msg)
        # Reference em texto legível
        ref_obj = ex["expected_output"]
        ref_parts = [f"Título: {ref_obj.get('title', '')}"]
        ac = ref_obj.get("acceptance_criteria") or []
        if ac:
            ref_parts.append("Critérios de aceite:")
            for i, c in enumerate(ac, 1):
                ref_parts.append(f"  {i}. {c}")
        if ref_obj.get("priority"):
            ref_parts.append(f"Prioridade: {ref_obj['priority']}")
        reference = "\n".join(ref_parts)

        scores = score_all(
            bug_report=ex["input"]["bug_report"],
            prediction=prediction,
            reference=reference,
        )
        for k, v in scores.items():
            agg[k].append(v)

    return {k: mean(v) if v else 0.0 for k, v in agg.items()}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Avaliação dos prompts bug_to_user_story.")
    parser.add_argument("--prompt", default="v2", help="'v1', 'v2' ou path para YAML.")
    parser.add_argument("--local", action="store_true", help="Rodar sem LangSmith.")
    args = parser.parse_args()

    prompt_path = resolve_prompt_path(args.prompt)
    if not prompt_path.exists():
        print(f"Prompt não encontrado: {prompt_path}", file=sys.stderr)
        return 2

    # Label no formato {username}/bug_to_user_story_vX para o relatório
    version = prompt_path.stem.replace("bug_to_user_story_", "")
    try:
        prompt_label = f"{get_username()}/bug_to_user_story_{version}"
    except ValueError:
        prompt_label = f"local/bug_to_user_story_{version}"

    print("Executando avaliação dos prompts...")

    if args.local or not os.getenv("LANGSMITH_API_KEY"):
        metrics = run_local_eval(prompt_path)
    else:
        try:
            metrics = run_langsmith_eval(prompt_path, prompt_label)
        except Exception as e:  # pragma: no cover
            print(f"[warn] Falha na avaliação via LangSmith: {e}. "
                  "Recaindo para modo local...", file=sys.stderr)
            metrics = run_local_eval(prompt_path)

    report = format_metrics_report(prompt_label, metrics)
    print(report)

    # Exit code: 0 se aprovado, 1 se reprovado
    threshold = 0.9
    approved = all(v >= threshold for v in metrics.values())
    return 0 if approved else 1


if __name__ == "__main__":
    raise SystemExit(main())
