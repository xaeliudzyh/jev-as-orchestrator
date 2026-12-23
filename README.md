# jev-as-orchestrator

A benchmark of decision models for routing user requests to skills and subagents. The runner evaluates native choice probabilities, stores the complete ranking and request/response artifacts, and compares one-stage routing with a two-stage shortlist strategy.

| Experiment | Task | Default dataset | Guide and artifacts |
| --- | --- | --- | --- |
| exp1 | Choose the first skill to load with `get_skill(name)` | 521 queries, 64 candidate skills in `data/skill_routing_exp1/` | [Experiment guide and full results](exp1/README.md), `experiments/exp1/` |
| exp2 | Choose a subagent | 193 queries, 17 enabled subagents in `data/subagent_routing_exp2/` | [Experiment guide and commands](exp2/README.md), `experiments/exp2/` |

## Main results

`@k` is hit@k: a query is correct when at least one gold label appears among the first k ranked candidates. All percentages below use the full stated dataset as the denominator, including failed responses. No additional confidence filtering is applied unless specified.

- **1-step:** rank all candidates using their metadata or short descriptions.
- **2-step:** take the first-stage shortlist and rerank it using the candidates' full texts. For exp2, the reported two-stage runs use a shortlist of five. Their @5 measures shortlist coverage.

These are recorded benchmark results from October–December 2026, with the model versions and inference configurations shown below.

### exp1: skill routing — 521 queries

One configuration per model is shown: highest full-dataset @1, followed by @3 and @5 as tie-breakers; prefer 1-step when all three are equal. The complete comparison of both strategies is in the [exp1 guide](exp1/README.md).

| Model | Selected strategy | @1 | @3 | @5 |
| --- | --- | ---: | ---: | ---: |
| Jev 1.13 | 1-step | **87.72%** | 93.09% | 93.86% |
| FRIDA-Decisions | 1-step | 70.06% | 84.84% | 90.21% |
| Decider-4B | 1-step | 66.79% | 88.68% | 90.98% |
| Decider-2B | 2-step | 53.93% | 64.49% | 69.87% |
| Jeva-4B | 1-step | 44.72% | 68.33% | 77.35% |
| as-is baseline, supplied externally | Unspecified | 68.52% | 79.66% | — |

Nineteen exp1 queries have no reachable gold skill in the candidate catalog, giving a maximum attainable hit@k of 502/521 (96.35%). Some queries have multiple acceptable labels; hitting any one of them counts as correct. The as-is baseline has no recorded @5 or strategy. Historical exp1 Jev results use version 1.13.

### exp2: subagent routing — 193 queries, 17 candidates

For each model and Russian prompt, select one strategy by full-dataset @1, then @3, then @5; prefer 1-step for an exact tie. Successful responses are ranked using their native probabilities. The external FRIDA run uses 17 binary relevance questions and a reported rejection threshold of 0.1.

| Model / inference configuration | Prompt | Selected strategy | @1 | @3 | @5 |
| --- | --- | --- | ---: | ---: | ---: |
| Jev 1.14, API | Scenario 100 | 1-step | 93.78% | 100.00% | 100.00% |
| Jev 1.14, API | Scenario 70 | 2-step | **94.82%** | 100.00% | 100.00% |
| Luna Decisions, API | Scenario 100 | 1-step | **94.82%** | 98.96% | 98.96% |
| Luna Decisions, API | Scenario 70 | 2-step | 91.71% | 100.00% | 100.00% |
| Clef 9B, local GGUF Q4_K_M | Scenario 100 | 1-step | 64.77% | 80.31% | 93.78% |
| Clef 9B, local GGUF Q4_K_M | Scenario 70 | 1-step | 65.80% | 93.26% | 99.48% |
| Clef 27B, API | Scenario 100 | 1-step | 67.88% | 90.16% | 97.93% |
| Clef 27B, API | Scenario 70 | 1-step | 71.50% | 96.89% | 100.00% |
| FRIDA, external binary-routing run | Custom | 1-step | 62.18% | 92.23% | 97.41% |

The highest full-dataset @1 is **183/193 (94.82%)**, achieved by Jev / Scenario 70 / 2-step and Luna / Scenario 100 / 1-step. The FRIDA row contains 120/178/188 hits at @1/@3/@5 and one rejected query. Its custom instructions and binary scoring differ from the other configurations.

Prompt definitions and interpretation:

- **Scenario 100:** [Russian scenario prompt](exp2/prompts/routing_scenarios_ru_exp2.txt), developed using all 193 queries. Its results include examples available during prompt development.
- **Scenario 70:** [Russian train-only prompt](exp2/prompts/routing_train70_ru_exp2.txt), authored from the stratified 135-query training split and the static subagent catalog, then frozen before evaluation on the 58-query test split (seed 42).
- Selecting the winning strategy by full-dataset accuracy also uses those 58 test labels. Scores for the selected configuration are descriptive benchmark results; the full strategy-selection process has not been evaluated on an untouched test set.

For the Scenario 70 configurations selected above, test @1 is **87.93% (51/58)** for Jev, **84.48% (49/58)** for Luna, **63.79% (37/58)** for Clef 9B, and **65.52% (38/58)** for Clef 27B. See the [Jev/Luna prompt comparison](experiments/exp2/analysis/scenario100_vs_train70_20261111/README.md) for full/train/test methodology and the [prompt generalization audit](experiments/exp2/analysis/prompt_generalization_20261109/README.md) for policy and gold-label ambiguities.

### Additional FRIDA V2 benchmark — 167 queries

These runs use `ai-forever/FRIDA-Decisions-V2-1.8B`, 17 candidates, and a separate 167-query colleague dataset with its own gold labels. Their denominator differs from the 193-query benchmark above. Results were recorded on December 2, 2026.

| Prompt | Strategy | @1 | @3 | @5 |
| --- | --- | ---: | ---: | ---: |
| Base RU | 1-step | 67.66% | 90.42% | 96.41% |
| Base RU | 2-step | **74.85%** | 94.01% | 96.41% |
| Base EN | 1-step | 65.87% | 87.43% | 94.61% |
| Base EN | 2-step | 69.46% | 91.02% | 94.61% |

The RU pipeline improves from 113 to 125 correct top-1 routes: 17 corrections and five regressions. The EN pipeline improves from 110 to 116: 15 corrections and nine regressions.

## Setup

Use a separate environment for each native model family because their runtime dependencies differ.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For OpenRouter, set `OPENROUTER_API_KEY` in the environment or the repository-root `.env`. Local inference also requires the corresponding `requirements-<family>.txt`. Existing `.env` files are preserved, and API key values are not written to experiment artifacts.

## Running exp2

The main entry point is `exp2/run_exp2.py`. By default, it runs both stages and saves the shared first-stage results separately under `experiments/exp2/1-step/`. Use `--one-step-only` to disable the second stage.

```bash
# Run both stages with the default Russian Scenario 100 prompt.
python3 exp2/run_exp2.py --model typesafe/jev-1.14

# Run only the first stage.
python3 exp2/run_exp2.py --model typesafe/jev-1.14 --one-step-only

# Use the prompt authored from the 70% training split.
python3 exp2/run_exp2.py --model typesafe/jev-1.14 \
  --system-prompt exp2/prompts/routing_train70_ru_exp2.txt
```

The default exp2 bucket is `data/subagent_routing_exp2/subagents_routing_bucket_only_enabled.csv`, with 193 queries. Candidates come from `subagents_routing_corpus.csv`, filtered to `enabled=1`, giving 17 subagents. `--include-disabled` selects the original 199-query bucket and all 21 catalog entries.

Use `--system-prompt` to select a different prompt:

| Prompt | File |
| --- | --- |
| Base RU | `exp2/prompts/routing_exp2.txt` |
| Base EN, expanded | `exp2/prompts/EN_routing_exp2.txt` |
| General RU | `exp2/prompts/routing_general_ru_exp2.txt` |
| General EN | `exp2/prompts/routing_general_en_exp2.txt` |
| Scenario 100 RU, default | `exp2/prompts/routing_scenarios_ru_exp2.txt` |
| Scenario 100 EN | `exp2/prompts/routing_scenarios_en_exp2.txt` |
| Scenario 70 RU | `exp2/prompts/routing_train70_ru_exp2.txt` |

See [exp2/README.md](exp2/README.md) for model-specific commands, filtering behavior, confidence fields, and routing-policy provenance.

## Repository layout and artifacts

Shared model adapters, evaluation logic, and CLI utilities live in `routing_bench/`. Experiment-specific scripts use the `_exp1` or `_exp2` suffix. The original root-level `run_hf.py` and `run_openrouter.py` were moved to `exp1/`.

Prompts live separately from Python code in `exp1/prompts/` and `exp2/prompts/`. Default data and output paths are resolved relative to the repository root. Run the commands above from that root.

Each experiment writes configuration, input snapshots, winners, complete rankings, native responses, errors, and aggregate metrics into a new directory under `experiments/exp1/` or `experiments/exp2/`. Historical paths in `config.json`, provenance reports, and `prompt_freeze.json` describe the layout at run time. Saved-result validation uses prompt text and SHA-256 hashes.

## Validation

Dry runs validate data loading and request construction without downloading weights or calling an inference API:

```bash
python3 exp2/run_exp2.py --model typesafe/jev-1.14 --dry-run
python3 exp2/run_exp2.py --backend hf --model Cloudflare/clef-flash \
  --shortlist-k 3 --dry-run
python -m unittest discover -s tests -v
```

A dry run saves input snapshots, configuration, and a sample request; accuracy remains `null`. Earlier exp2 runs used the full catalog, while current defaults include only enabled subagents.

## References

- [exp1 guide and full historical comparison](exp1/README.md)
- [exp2 guide](exp2/README.md)
- [Open-source model overview](OpenSourceModels.md)
- [Native SDK input/output formats](docs/model_io.md)
- [Clef / Clef-flash and Luna Decisions details](exp2/models_exp2.md)
- [Frozen train/test split](data/subagent_routing_exp2/splits/stratified70_seed42/README.md)
