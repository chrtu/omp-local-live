# Security policy

## Report a vulnerability

Use GitHub's [private report form](https://github.com/chrtu/omp-local-live/security/advisories/new). Please do not open a public issue or pull request for it.

Include:

- the commit you tested (`git rev-parse HEAD`) and your macOS, omp and llama.cpp versions;
- the steps that show the problem, and what an attacker gains from it.

Remove API keys and anything you said from logs before you send them.

The project has one maintainer, so there is no guaranteed response time.

## Supported versions

Fixes go to `main`. Older commits get none.

## Scope

The README's [Security](README.md#security) section lists what the bridge protects and which risks remain. A way around one of the protections is a vulnerability. A risk listed there is known, unless it does more harm than the README says.

Report problems in omp, llama.cpp or the speech models to those projects.
