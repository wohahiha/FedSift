# Contributing

Use `snake_case` for modules, functions and variables, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for constants. Choose names describing the computation or research question. Mathematical symbols follow their scientific meaning; framework callbacks retain their required names.

Place implementation under `src/fedsift/`, study-specific code under `src/fedsift/experiments/`, tests under `tests/`, and public documentation under `docs/`. Package resources belong under `src/fedsift/resources/`. Generated results have an explicit destination.

Run the core profile after changing imports, shared kernels or interfaces. For a scientific mechanism, also run its relevant tests and compare parameters, predictions and accounting under the saved configuration. Describe the purpose, behavior and validation of each proposed change.
