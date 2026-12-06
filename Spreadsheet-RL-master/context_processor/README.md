# Fork-aware rollout context processor

This is an independent research component. It does not modify the existing
Spreadsheet-RL baseline. It builds a same-task rollout tree, scores success
and failure forks, and emits a bounded evidence context. The selector trainer
is a lightweight research baseline for a later neural context processor.

Run it with:

    python -m context_processor.processor rollouts.json --output context.json --budget 8

Train the selector from fork records with:

    python -m context_processor.train_selector forks.json --output selector.json

The baseline remains:

    bash configs/qwen3-4b.sh

The processor is deliberately separate. A future experiment can insert its
context.json into the self-refinement prompt while keeping baseline settings
unchanged.
