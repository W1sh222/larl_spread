# Fork-aware rollout context processor

This is an independent research component. It does not modify the existing
Spreadsheet-RL baseline. It builds a same-task rollout tree, scores success
and failure forks, and emits a bounded evidence context. The selector trainer
is a lightweight research baseline for a later neural context processor.

The ExpeL-compatible experience entry point is:

    python -m context_processor.experience rollouts.json --output experience.json

The default keeps the complete rollout group for ExpeL-style experience
generation. Enable the reducer with:

    python -m context_processor.experience rollouts.json --output experience.json --fork-aware --budget 8

The same switch can be set through `EXPEL_FORK_AWARE=1`. Fork-aware mode keeps
the task plan, the two steps around each selected fork, the original action
text, branch statistics, and the complete fork table.

The lower-level tree processor can also be run directly:

    python -m context_processor.processor rollouts.json --output context.json --budget 8

Train the selector from fork records with:

    python -m context_processor.train_selector forks.json --output selector.json

The baseline remains:

    bash configs/qwen3-4b.sh

The processor is deliberately separate. A future experiment can insert its
context.json into the self-refinement prompt while keeping baseline settings
unchanged.
