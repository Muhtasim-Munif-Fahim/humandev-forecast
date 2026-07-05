# Release

The release workflow is manual.

1. Confirm CI is green.
2. Configure TestPyPI Trusted Publishing for this repository and the publish workflow.
3. Run the publish workflow with `target=testpypi`.
4. Install from TestPyPI and run a CLI smoke test.
5. Configure PyPI Trusted Publishing.
6. Run the publish workflow with `target=pypi`.

The workflow avoids long-lived PyPI tokens when trusted publishing is configured.
