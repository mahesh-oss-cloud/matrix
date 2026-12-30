<!-- Modified for PostTrain Lab. -->
## Review readiness

- [ ] I understand and can explain this change.
- [ ] For a large change, I have discussed the approach in an issue.

## What & why

<!-- What does this change do, and why? Link any issue. -->

## Type of change

- [ ] Bug fix
- [ ] New feature / behavior
- [ ] Performance
- [ ] Docs
- [ ] Refactor / no behavior change

## Proof of Value

<!-- Pick what applies (see CONTRIBUTING.md). -->

- [ ] **No-op / refactor:** loss is bitwise-identical (fixed seed, deterministic) and the
      original checkpoint still loads.
- [ ] **Behavior change:** added/updated a test demonstrating the new behavior.
- [ ] **Performance:** before/after **tokens/s/GPU** and **peak memory** below.

```
<!-- paste tokens/s/GPU + peak mem before/after, or the test that proves the change -->
```

## Environment (optional)

<!-- Helpful for perf numbers and reproduction. Skip for docs-only / pure-refactor PRs. -->

- GPU(s): <!-- e.g. 8x B300 / 8x H200 -->
- Image tag: <!-- halo:blackwell / hopper, or public.ecr.aws/whitecircle/halo:blackwell-1.3.2 -->
- Parallelism / model: <!-- FSDP / EP=? / CP=? / TP=? / ETP=? / PP=?  +  HF id + config -->

## AI assistance

<!-- AI-assisted PRs are welcome — see CONTRIBUTING.md. Disclose and own the output. -->

- [ ] This PR was written with AI assistance
  - **Scaffold(s):** <!-- e.g. Claude Code, PI-Agent, Codex (version optional) -->
  - **Model(s):** <!-- e.g. Claude Fable 5, GPT-5.3 -->
- [ ] I reviewed, ran, and understand every line; it follows `CLAUDE.md` and the project standards (no unreviewed AI-slop).

## Checklist

- [ ] `make lint` and `make format` pass
- [ ] Tests added/updated; `make test-cpu` (and `make test-gpu-core` if GPU-affecting) pass
- [ ] Docs updated for any user-facing change (`make docs` is green)
- [ ] No internal infra / secrets / credentials added
- [ ] Commits are focused and signed where possible.
- [ ] Focused diff (large PRs ~2,000+ lines are reviewed later — consider splitting)
