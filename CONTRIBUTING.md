# Contributing

## Branching
- `main` is protected by convention **and** by a versioned `pre-push` hook (`scripts/hooks/pre-push`):
  any push that updates `main` is rejected. Run `make hooks` (or `make setup`) once per clone.
- All work happens on feature branches: `feature/<area>` (e.g. `feature/cob-logic`), `fix/<area>`, `docs/<area>`.
- Every change reaches `main` through a Pull Request. Merge with **"Create a merge commit"** so stacked
  branches stay consistent.

## Commits
[Conventional Commits](https://www.conventionalcommits.org/): `type(scope): summary`

| type | use for |
|---|---|
| `feat` | new behaviour |
| `fix` | bug fix |
| `test` | tests only |
| `docs` | documentation only |
| `refactor` | no behaviour change |
| `chore` | tooling, config, generated assets |

Keep commits small and focused; each should leave `make test` green.
