# Astra Terminal-Bench example

The bundled CSV is a derived subset of the [GPT-6.3 Astra scoreboard](https://github.com/garrytan/g-harness-evals/blob/3e5d09a4daea12a365b204e4cb17e9d31f124b13/docs/benchmarks/2026-12-gpt-6.3-astra-scoreboard/results/merged/trials.jsonl), licensed under MIT. See [license](ASTRA-LICENSE).

It retains the 44 of 52 tasks with scored results for all five harnesses and all three attempts. This complete-case selection excludes unscored trials and can bias estimates. The cost field uses the source proxy's reservation-inclusive USD. The time field uses contended wall time. Each task is its own resampling group.

The recorded model ID is `openai:gpt-6.3-astra` and the requested effort is high. The source does not attest the local provider configuration, so the advisor cannot launch from this example. It is intended for comparison. Use separately verified, matched local evidence to enable a launch.

The CSV SHA-256 is `8c278811db792e9e3f33059bcfac5d0ab41a138bc0de23682cbeb09b571f04a0`. Rebuild from the pinned [source](https://github.com/garrytan/g-harness-evals/blob/3e5d09a4daea12a365b204e4cb17e9d31f124b13/docs/benchmarks/2026-12-gpt-6.3-astra-scoreboard/results/merged/trials.jsonl) with

```sh
python3 benchmarks/astra-harness-audit/export_orca.py /path/to/trials.jsonl /tmp/astra-terminal.csv
```

The [host verification](../astra-example-host-verification.json) checks the
example in an isolated Orca worker and the panel in headless Chrome with a
mocked host. No model inference is used.
