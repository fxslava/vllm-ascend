# Archived TurboQuant development artifacts

These files were retained as historical evidence during the 26 November 2026
product audit. None is selected by CMake, the source inventory, Python package
imports, or the test runners.

- `turboquant_third_page_diagnostics.patch` is an old, unapplied diagnostic
  patch. Keeping it under `tmp/` made it look like pending product work.
- `nb_audit.py` is a read-only development audit with a hard-coded historical
  checkout path. It is not an installed tool or a product dependency.
- `ablation_results.json` contains historical experimental results.

All three moves preserve their Git blobs. The documented
`tools/tq_capture_probe.py` remains in place as an explicit device diagnostic.

The verified source is `9d4f1d3b33726adef41473ff12fcfdc6b6b0afea`.
Promotion onto upstream `main` remains blocked by the removal of Model Runner
V1 in `c3c48aa994dd9af8b3f4daaea6a333294af95b3b`: the verified serving integration
uses V1, while its E8 platform gate deliberately rejects V2. The audit does
not remove that guard or claim that host tests establish V2 support.
