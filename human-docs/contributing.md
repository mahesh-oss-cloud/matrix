# Contributing

> Modified for PostTrain Lab.

This is the short version. The full policy is in the root
[`CONTRIBUTING.md`](../CONTRIBUTING.md).

Bug reports, proposals and focused pull requests are welcome in PostTrain Lab. Use the
[root contributor policy](../CONTRIBUTING.md) for this repository. The upstream Halo approval
gate applies to upstream pull requests, not to PostTrain Lab.

## Own your code

You can use AI to write code, but you must understand and own every line you submit. Halo itself is
built with AI, and the images ship [skills](ai-tooling.md) that teach an agent this codebase. Don't
submit code you can't explain. The PR template asks you to disclose the scaffold and models you
used.

## Checklist

1. For large changes, discuss an issue first. Open a focused PR and keep the diff under about 2,000 lines.
2. Pull or build the image and run the gates:

   ```bash
   make lint && make format   # host
   make docs                  # host (stdlib Python 3.12+): links, anchors and code references
   make seed-hf-cache         # image: Hub configs and tokenizers the CPU tests read
   make test-cpu              # image, no GPU needed
   make test-gpu-core         # image, for GPU-affecting changes
   ```

   Re-run `make seed-hf-cache` when you add a Hub repo to `tests/common/models.py` or `examples/`.
   Hosted CI only runs lint, the convention tests and the docs checks, so report your test results
   in the PR. If you change a path in `.github/sensitive-paths`, you also need a maintainer to add
   the `sensitive` label.
3. Write tests that fail when the behavior breaks. Smoke-only tests and `assert x is not None` are
   not enough. See the test guide in
   [`agent-docs/contributing/`](../agent-docs/contributing/README.md) ↗.
4. Signed commits are encouraged; upstream PRs require them. See
   [`CONTRIBUTING.md`](../CONTRIBUTING.md).
5. Never commit secrets, `.env` or keys.

See the [contributor guide](../agent-docs/contributing/README.md) ↗ for building the image, the test
tiers and the docs tooling, and
[Development environment](../agent-docs/contributing/development-environment.md) ↗ for IDE and
dev-container setup.
