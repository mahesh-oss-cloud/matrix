<!-- Modified for Matrix; upstream contribution policy applies only to upstream PRs. -->
# Contributing to Matrix

Issues and focused pull requests are welcome in this repository. It is a derivative of Halo;
contributions that belong upstream should follow the [upstream contribution policy](https://github.com/whitecircle/halo/blob/main/CONTRIBUTING.md).

## The gate (read first)

For Matrix, review is manual. Open an issue first for large changes, and describe the proposed
behavior, model and hardware. A small, reproducible bug fix can go straight to a pull request.
The upstream automatic approval and branch-deletion workflows are restricted to the upstream
repository. They do not close or approve contributions here.

## The one rule

You must understand your code. AI-assisted changes are welcome when contributors review the output,
disclose the tools and models used, and can explain both expected behavior and failure cases.

## The engineering bar once you're approved

- Keep the diff focused and add a test that would have failed before the change.
- Run lint and formatting, documentation checks, and the appropriate CPU or GPU regression tests.
- Report the hardware, model, config and reproduction commands for training or performance changes.
- Before changing sensitive engine or build paths, seek informed maintainer approval as described in
  [AGENTS.md](AGENTS.md) and [the sensitive-paths list](.github/sensitive-paths).
- For technical development instructions, see [the engineering guide](agent-docs/contributing/README.md).
- Signed commits are encouraged. The upstream signed-commit requirement applies to upstream PRs.
- Contributions are licensed under the [Apache License 2.0](LICENSE). Preserve copyright notices and [attribution](NOTICE), and identify modified upstream files.

## Security

Never commit a local `.env`, credentials, signing keys or model/dataset secrets. See
[SECURITY.md](SECURITY.md) for reporting a vulnerability privately.

## Code of conduct

Participation follows the [Code of Conduct](CODE_OF_CONDUCT.md).
