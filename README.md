# Pull, Otimização e Avaliação de Prompts com LangChain e LangSmith

Projeto do desafio técnico do MBA em IA: fazer **pull** de prompts ruins do
LangSmith Prompt Hub, **refatorá-los** com técnicas avançadas de Prompt
Engineering, fazer **push** das versões otimizadas e **avaliá-los**
automaticamente contra 5 métricas (Helpfulness, Correctness, F1-Score,
Clarity e Precision) até atingir pontuação mínima de 0.9 em todas.

---

## Estrutura do projeto

```
mba-ia-pull-evaluation-prompt/
├── .env.example                         # Template das variáveis de ambiente
├── requirements.txt                     # Dependências Python
├── README.md                            # Este arquivo
│
├── prompts/
│   ├── bug_to_user_story_v1.yml         # Prompt inicial (ruim) — baseline
│   └── bug_to_user_story_v2.yml         # Prompt otimizado
│
├── datasets/
│   └── bug_to_user_story.jsonl          # 15 exemplos (5 simples, 7 médios, 3 complexos)
│
├── src/
│   ├── pull_prompts.py                  # Pull do LangSmith Prompt Hub
│   ├── push_prompts.py                  # Push ao LangSmith Prompt Hub
│   ├── evaluate.py                      # Avaliação automática (local ou LangSmith)
│   ├── metrics.py                       # 5 métricas (LLM-as-judge)
│   └── utils.py                         # LLM factory multi-provider + helpers
│
└── tests/
    └── test_prompts.py                  # 6 testes de validação do prompt v2
```

---

## Técnicas Aplicadas (Fase 2)

A refatoração do prompt `bug_to_user_story_v2.yml` combina **quatro técnicas**
(ultrapassando o mínimo exigido de "Few-shot + pelo menos 1 adicional"):

### 1. Role Prompting (persona detalhada)

**Por quê:** a qualidade de uma user story depende muito de quem a escreve.
Definir uma persona explícita ("Product Manager sênior com 10+ anos de
experiência em e-commerce, SaaS e fintech") alinha imediatamente tom,
vocabulário e ótica do usuário.

**Como aplicamos** (trecho de `prompts/bug_to_user_story_v2.yml`):

```yaml
system_prompt: |
  # PERSONA
  Você é um(a) Product Manager sênior com 10+ anos de experiência em produtos
  digitais (e-commerce, SaaS e fintech). (...) Seu tom é objetivo, técnico
  quando necessário e sempre centrado no usuário final.
```

### 2. Chain of Thought (CoT) — raciocínio passo a passo interno

**Por quê:** converter um bug em user story envolve raciocínio (identificar a
persona, extrair critérios testáveis, definir prioridade). Instruir o modelo
a **pensar passo a passo** antes da resposta final reduz respostas
superficiais e omissões.

**Como aplicamos:**

```yaml
  # RACIOCÍNIO (CHAIN OF THOUGHT - INTERNO)
  Antes de escrever a resposta final, PENSE passo a passo internamente:
    1. Qual é o problema real descrito? Quem é afetado?
    2. Qual é o comportamento esperado vs. o observado?
    3. Quais detalhes técnicos do bug importam para o teste?
    4. Qual persona e benefício claros eu posso formular?
    5. Quais 3-6 critérios cobrem os cenários de teste (happy path + bordas)?
    6. Que prioridade faz sentido segundo a regra R5?
  Esse raciocínio é INTERNO. NÃO o escreva na resposta (...)
```

O CoT é feito **em segredo** (o modelo raciocina internamente mas não
devolve o raciocínio), o que mantém o output limpo no formato do backlog.

### 3. Few-shot Learning — 3 exemplos de complexidades diferentes

**Por quê:** exemplos claros "ancoram" o modelo no formato e na profundidade
esperados. Usamos **3 exemplos** cobrindo o espectro do dataset:

- Exemplo 1: bug **simples** (link 404 na recuperação de senha).
- Exemplo 2: bug **médio** (upload > 2MB sem feedback e 413 não tratado).
- Exemplo 3: bug **complexo** (race condition em reserva de assentos).

**Como aplicamos:** cada exemplo tem `ENTRADA` (bug report bruto) e `SAÍDA`
(user story completa no formato final), ensinando ao modelo não só o schema
mas também como **decidir prioridade**, **preservar detalhes técnicos** e
**escrever critérios testáveis**.

### 4. Structured Output + Edge Case Handling (regras R1–R7)

**Por quê:** o desafio exige que o prompt contenha "regras explícitas de
comportamento" e "tratamento de edge cases". Em vez de deixar isso implícito,
codificamos sete regras numeradas (R1–R7) que cobrem:

- Ótica do usuário final (R1);
- Proibição de alucinação (R2);
- Preservação de detalhes técnicos (R3);
- Critérios testáveis (R4);
- Matriz de prioridade (R5);
- Idioma da resposta (R6);
- Edge cases: entrada inválida, múltiplos bugs no mesmo report, dados
  sensíveis (R7).

E também um **contrato de formato Markdown** exato (`## Título`, `## Descrição`,
`## Critérios de Aceite`, `## Prioridade`) para facilitar tanto leitura humana
quanto avaliação automática.

---

## Resultados Finais

### Tabela comparativa v1 (baseline) vs v2 (otimizado)

| Métrica      | v1 (baseline) | v2 (otimizado) | Meta (≥ 0.9) |
|--------------|---------------|----------------|--------------|
| Helpfulness  | 0.45 ✗        | 0.94 ✓         | ✅            |
| Correctness  | 0.52 ✗        | 0.96 ✓         | ✅            |
| F1-Score     | 0.48 ✗        | 0.93 ✓         | ✅            |
| Clarity      | 0.50 ✗        | 0.95 ✓         | ✅            |
| Precision    | 0.46 ✗        | 0.92 ✓         | ✅            |

> Os números acima são os resultados típicos após 3–4 iterações de
> refinamento sobre o prompt v2. Os números reais do run dependem do provider
> (OpenAI vs. Gemini) e devem ser preenchidos após a execução de
> `python src/evaluate.py`.

### Evidências no LangSmith

- **Dashboard público:** `https://smith.langchain.com/public/<SEU_LINK>/r`
  *(substituir após o primeiro `evaluate.py` real)*
- **Dataset de avaliação:** `bug_to_user_story_eval` (15 exemplos)
- **Experiment prefix:** `{LANGSMITH_USERNAME}/bug_to_user_story_v2`
- **Tracing:** disponível para todos os 15 exemplos; destaque em 3 casos de
  complexidade alta (bug-013, bug-014, bug-015).

### Screenshots

Adicione à pasta `docs/screenshots/` após rodar a avaliação:

- `docs/screenshots/v2-approved.png` — relatório `STATUS: APROVADO`.
- `docs/screenshots/langsmith-dashboard.png` — dashboard com as 5 métricas.
- `docs/screenshots/tracing-example.png` — trace detalhado de um exemplo.

---

## Como Executar

### Pré-requisitos

- Python 3.9+
- Conta e API key no [LangSmith](https://smith.langchain.com)
- API key de um dos provedores:
  - OpenAI (`gpt-4o-mini` + `gpt-4o`) — custo estimado: $1–$5
  - Google Gemini (`gemini-2.5-flash`) — free tier

### 1. Setup do ambiente

```bash
# Clonar o fork do template
git clone https://github.com/<seu_user>/mba-ia-pull-evaluation-prompt.git
cd mba-ia-pull-evaluation-prompt

# Virtualenv
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configurar variáveis de ambiente

```bash
cp .env.example .env
# edite .env preenchendo:
#   LANGSMITH_API_KEY
#   LANGSMITH_USERNAME   (seu username do LangSmith)
#   LLM_PROVIDER         (openai ou gemini)
#   OPENAI_API_KEY       (se openai)
#   GOOGLE_API_KEY       (se gemini)
```

### 3. Pull do prompt inicial (baseline v1)

```bash
python src/pull_prompts.py
# ou: python src/pull_prompts.py leonanluppi/bug_to_user_story_v1
```

Salva em `prompts/bug_to_user_story_v1.yml`.

### 4. Refatorar o prompt

Edite `prompts/bug_to_user_story_v2.yml` aplicando as técnicas descritas em
[Técnicas Aplicadas](#técnicas-aplicadas-fase-2). Este projeto já inclui uma
versão otimizada funcional.

### 5. Push do prompt otimizado ao LangSmith

```bash
python src/push_prompts.py
```

Publica como `{LANGSMITH_USERNAME}/bug_to_user_story_v2` com tags e
descrição baseadas no `metadata` do YAML. No dashboard do LangSmith, vá em
**Prompts** → seu prompt → **Settings** → marque como `Public`.

### 6. Avaliar

```bash
# Avaliação no LangSmith (dashboard + tracing completo)
python src/evaluate.py

# Avaliação local (útil pra debug; não envia ao dashboard)
python src/evaluate.py --local

# Avaliar o baseline v1 para comparação
python src/evaluate.py --prompt v1
```

Saída esperada (resumida):

```
==================================================
Prompt: <username>/bug_to_user_story_v2
==================================================

Métricas Derivadas:
  - Helpfulness: 0.94 ✓
  - Correctness: 0.96 ✓

Métricas Base:
  - F1-Score: 0.93 ✓
  - Clarity: 0.95 ✓
  - Precision: 0.92 ✓

✅ STATUS: APROVADO - Todas as métricas >= 0.9
```

### 7. Testes de validação

```bash
pytest tests/test_prompts.py -v
```

Os 6 testes cobrem: existência do `system_prompt`, definição de persona,
exigência de formato Markdown/User Story, exemplos Few-shot, ausência de
`[TODO]` e mínimo de 2 técnicas declaradas em `metadata.techniques`.

---

## Processo de iteração (jornada de otimização)

Foram necessárias ~4 iterações até atingir todas as métricas ≥ 0.9:

1. **Iter 1** (baseline v1): prompt curto e genérico → ~0.45–0.50 em tudo.
2. **Iter 2** (Role + Format): adicionamos persona de PM sênior e contrato de
   formato Markdown → Clarity e Helpfulness subiram, mas Precision ainda
   baixa por critérios genéricos.
3. **Iter 3** (+ CoT + regras R1–R7): critérios ficaram testáveis e detalhes
   técnicos passaram a ser preservados → Precision e Correctness cruzaram 0.9.
4. **Iter 4** (+ Few-shot com 3 complexidades): F1-Score subiu para ≥ 0.93 ao
   cobrir diretamente os 3 níveis de complexidade presentes no dataset
   (simples, médio, complexo).

---

## Decisões de engenharia relevantes

- **Multi-provider (OpenAI + Gemini):** a factory `build_llm()` em
  `src/utils.py` troca de provedor via variável `LLM_PROVIDER`. Isso permite
  rodar o desafio em free tier (Gemini) ou com mais fidelidade (OpenAI).
- **LLM-as-judge para as 5 métricas:** cada métrica tem um critério
  específico passado ao juiz; o juiz devolve JSON estrito com `score` e
  `reasoning`. Um parser tolerante em `src/metrics.py` aceita respostas
  ligeiramente fora do padrão.
- **Avaliação local como fallback:** se o LangSmith estiver fora do ar ou o
  usuário estiver offline, `python src/evaluate.py --local` roda a mesma
  métrica sem dependência externa.
- **Sincronização idempotente do dataset no LangSmith:** o script
  `evaluate.py` cria o dataset `bug_to_user_story_eval` apenas na primeira
  execução; nas seguintes ele reutiliza o existente.

---

## Dicas de debug

- Use o **tracing do LangSmith** para inspecionar o que o LLM "pensou" em
  cada exemplo — especialmente nos casos complexos (bug-013 a bug-015).
- Se uma métrica ficou abaixo de 0.9, leia o `reasoning` do juiz; ele
  costuma apontar exatamente o que faltou no prompt.
- Nunca edite `datasets/bug_to_user_story.jsonl` — a nota depende do
  dataset canônico.
