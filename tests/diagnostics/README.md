# Diagnostics

Standalone, print-based scripts written while developing the solver. They are not
pytest tests and are not run by CI; the maintained suite is in `tests/`. Some need a
`config.yaml` in the working directory, a GPU, or LaTeX, and some describe older
versions of the code.

```bash
PYTORCH_JIT=0 python tests/diagnostics/test_derivative.py
```
