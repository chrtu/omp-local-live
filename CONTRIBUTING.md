# Contributing

Bug reports and pull requests are welcome. For a larger change, open an issue first, so you don't build something that won't be merged.

## Set up

You need a Mac with Apple Silicon and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/chrtu/omp-local-live.git
cd omp-local-live
uv run --extra mcp pytest
```

These tests need no speech model and no llama-server. The live tests do, so CI can't run them. If you change calls, transcription or speech, run them too; the README's [Tests](README.md#tests) section says what they need.

## Pull requests

- One change per pull request. Changed behavior comes with a test, and with a README update if users notice it.
- The title follows [Conventional Commits](https://www.conventionalcommits.org), for example `fix(call): end the call when the model exits`. Pull requests are squashed, so the title becomes the commit message.
- The description lists the commands you ran and their results.
- Don't commit recordings, transcripts, logs or API keys.

To be merged, a pull request needs passing CI and an approval from the maintainer, [@chrtu](https://github.com/chrtu). New commits dismiss an earlier approval. For pull requests from a fork, CI starts once the maintainer allows it.

Report security problems privately, as described in [SECURITY.md](SECURITY.md).

## License

Your contribution is licensed under the project's [MIT License](LICENSE).
