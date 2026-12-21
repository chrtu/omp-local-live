# omp-local-live

A local voice backend for [omp](https://github.com/can1357/oh-my-pi) (Oh My Pi), the terminal coding agent. With it, omp's `/live` mode listens and speaks through a speech model on your own Mac instead of a cloud voice service, in German and English.

- **Your speech** is transcribed on the Mac and handed to omp's agent as your request.
- **The agent's answers** come back from omp and are read aloud.

The voice model never answers on its own, calls no tools, and never sees the repository. The agent is still the model you run omp with: if that is a cloud model, your transcribed words go to it like typed ones.

## How it works

omp's `live.endpoint` points at this bridge, a small Python server (aiohttp + aiortc) that holds no model.

1. **Call start.** omp starts a call with `POST /v1/realtime/calls` and an SDP offer. The bridge then:
   - spawns `llama-server` with LiquidAI's `LFM3-Audio-2B` (Q4_K_M) in its own process group;
   - waits until llama-server's `/v1/models` lists the call's per-spawn alias, using the per-spawn key;
   - answers with the SDP answer and a `Location: /v1/realtime/calls/rtc_…` header.

   omp's POST has no timeout, so the bridge answers only once the model is loaded.
2. **Sideband.** omp opens `ws://…/v1/realtime?call_id=rtc_…` and sends `session.update`. The bridge answers with `session.started`.
3. **Your turn.**
   - Your audio arrives over WebRTC (Opus 48 kHz) and is resampled to 16 kHz.
   - Silero VAD finds where each utterance ends.
   - With the defaults, the bridge starts a speculative request to llama-server's `/v1/audio/transcriptions` after about 200 ms of silence; if speech resumes, that request is discarded. After about 3 s of silence it closes the turn and uses the speculative transcript if available, or waits for transcription before delegating.
   - The bridge emits `input_transcript.added`, `turn.done` (user), and `delegation.created` with the transcript.
4. **The agent's answer.** omp sends the answer back as `response.speak`, or as `delegation.context.append` / `session.context.append` for long answers and background updates.
   - The bridge strips omp's `"Agent Final Message":` / `"Agent Update":` wrappers, code blocks and markdown.
   - It speaks the rest sentence by sentence through llama-server's `/tts`, in German or English by the text's language.
   - Units after numbers are spelled out for the speech only (`5 ms` is said as "5 Millisekunden"); the transcript keeps the symbols. See [Spoken units](#spoken-units).
   - Shell commands in the answer are spoken as a short phrase; the transcript keeps the command. See [Spoken commands](#spoken-commands).
   - Along the way it emits `output_transcript.added` (cumulative), then `turn.done` (assistant).
   - `commentary` context and `session.state.update` stay silent.
5. **Barge-in.** If you talk over an answer for 300 ms, it stops, and answers waiting behind it are dropped. Background updates stay queued for the next pause. omp receives `turn.interrupted` with the sentences that had started to play, and your new words go to omp as the next request.
6. **Call end.** The call ends on `session.close`, WebSocket close, WebRTC `failed`/`closed`, a model that exits, or bridge shutdown. The model's process group gets SIGTERM and, for whatever is left after 2 s, SIGKILL.
   - The model runs under a tiny watchdog shell that checks whether the bridge is alive about once a second. If it detects the bridge is gone while the model still runs (for example after a SIGKILL of the bridge), it sends SIGTERM to the group, gives the model up to about two seconds to exit, then sends SIGKILL to the remaining group.
   - Only one call at a time is allowed; a second `POST` gets HTTP 409.

### Model choice

`LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M` (1.10 GB model and 0.17 GB mmproj) is the default.

- **Why this model.** The voice model only does speech-to-text and text-to-speech. On those two jobs, `LFM3-Omni-2B` and `LFM3-Audio-2B` both transcribed the test sentences correctly and spoke them back word for word in German and English. Audio-2B uses about 175 MB less memory (no vision encoder).
- **The English-only limit doesn't apply.** Audio-2B's model card limits *voice chat* to English, but that limit doesn't apply here: ASR and TTS cover German.
- **Switching.** To use Omni instead, set `model = "LiquidAI/LFM3-Omni-2B-GGUF"` in `config.toml`, or pass `--model` (see below).

## Install

You need:

- a Mac with Apple Silicon and macOS 14 or later; other platforms are not supported;
- [Homebrew](https://brew.sh) and [uv](https://docs.astral.sh/uv/) (`brew install uv`);
- [omp](https://github.com/can1357/oh-my-pi#install) 19.7.1 or later, the first version that handles interruptions (`omp --version`);
- microphone access for the app that runs omp, for example your terminal, under System Settings > Privacy & Security > Microphone. The bridge gets its audio from omp and never opens a microphone.

The bridge is in use with omp 19.8.6 and llama.cpp 1.2.0. It needs llama-server's `/v1/audio/transcriptions` and `/tts` endpoints, so an old llama.cpp will not do.

```sh
brew install llama.cpp
git clone https://github.com/chrtu/omp-local-live.git
cd omp-local-live
uv sync --python 3.12              # virtual environment with the locked dependencies
uv run omp-local-live download     # speech model (1.3 GB) and Silero VAD, into models/
```

The model weights are not under MIT but under Liquid AI's [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/blob/main/LICENSE). Read it before you download: it licenses commercial use only below 10 million US dollars of annual revenue.

`download` checks every file, also one that is already there, against a pinned size and SHA-256. `--all` fetches both LFM3 models. Calls use the local files and do not check them again.

## Activate in omp

1. Start the bridge from the checkout root and leave it running, or let [launchd](#start-on-demand-with-launchd-recommended) start it. It holds no model until a call starts.

   ```sh
   uv run omp-local-live serve
   ```

2. Point omp's live mode at it. This writes `~/.omp/agent/config.yml`:

   ```sh
   omp config set live.endpoint http://127.0.0.1:8765/v1
   omp config set live.voice female      # optional: female or male; without it config.toml's voice is used
   ```

   After changing the port or base path, `uv run omp-local-live endpoint` prints the URL to set.

3. In omp, start `/live` and talk. End the call as usual; the model unloads right away.

To go back to another provider, run `omp config reset live.endpoint` and `omp config reset live.voice`.

### Start on demand with launchd (recommended)

With socket activation, launchd holds `127.0.0.1` on the configured `server.port` (8765 by default) and starts the bridge on an incoming connection. The bridge exits after about 60 seconds with no active call; launchd keeps the socket open, so no other process can take the port meanwhile (see [Security](#security)).

```sh
scripts/install-launchd.sh        # installs ~/Library/LaunchAgents/dev.omp-local-live.plist and loads it
scripts/uninstall-launchd.sh      # unloads and removes it
```

Stop any manually started bridge using the same port before loading the launchd job, and run the install script again after changing `server.port`. launchd does not see your shell's variables: with it, set an API key as `server.api_key` in `config.local.toml`, not as `OMP_LOCAL_LIVE_API_KEY`. The job writes to `logs/bridge.log` (see [Logging](#logging)).

## Configure

Settings live in `config.toml`. Your own go in `config.local.toml` next to it (git-ignored), which overrides it. Precedence, lowest first: `config.toml`, `config.local.toml`, the MCP overrides in `overrides.toml` (written by the MCP config tools; the file lives in `OMP_LOCAL_LIVE_STATE_DIR`, or the platform state directory by default), then `serve --port` and `--model`, then a nonempty `OMP_LOCAL_LIVE_API_KEY` (sets only the API key). Tables merge key by key, so an override of one key keeps the rest. A missing config file is an error; `--config PATH` skips `config.local.toml` but the flags and the key variable still apply. An invalid value in `config.toml` or `config.local.toml` stops the bridge at startup and names the file and the key. An invalid `overrides.toml` does not stop it: the bridge runs on the config alone, and MCP config writes are refused until the file is fixed or removed.

The config is trusted input: `backend.llama_server` names the executable the bridge runs, and `backend.extra_args` are passed to it as arguments. An `mlx` profile's `command` is validated but not executed in this release. `backend.extra_args` is appended after the bridge's `--host 127.0.0.1` and `--port`, so it can move llama-server off loopback; only flags that raise its log verbosity are refused. `backend.llama_server` is looked up on PATH, which for the launchd job has Homebrew's directories; set an absolute path if yours is elsewhere.

For debugging and tests, set a nonempty `OMP_LOCAL_LIVE_LLAMA_API_KEY` to make the bridge and llama-server use a fixed Bearer key instead of generating one per spawn. Treat it as trusted configuration. The token must contain one or more characters from `A-Z a-z 0-9 . _ ~ + / -`, optionally followed by `=` padding, with at most 128 characters total. Commas are refused because llama-server reads `LLAMA_API_KEY` as a list.

- server host, port and base path, and an optional API key. The bridge takes it from `server.api_key` or `OMP_LOCAL_LIVE_API_KEY`; give omp the same key with `omp config set live.apiKey`;
- the llama-server path, model, quant and context;
- voice and fallback language;
- text to speech: `[tts]` profiles and the default one (see below);
- VAD thresholds and timings;
- replacements for words you say (`[replacements]`).

For one run, `serve` takes `--port` and `--model`:

```sh
uv run omp-local-live serve --model LiquidAI/LFM3-Omni-2B-GGUF   # needs: uv run omp-local-live download --all
```

Tuning:

- **`vad.silence_ms`** (3000): the pause that ends your turn. Lower it for snappier turns; raise it if you get cut off mid-sentence.
- **`conversation.speed`** (1.25): speech tempo from 1.0 to 2.0, pitch preserved.
- **`vad.barge_in_ms`** (300): how long you must talk over an answer to stop it.
- **`[replacements]`** (none by default; `config.toml` shows a commented example to copy into `config.local.toml`): spoken triggers that expand into longer text, for example `standup` into a full prompt.
  - Each entry is `trigger = "expansion"`. Triggers match case-insensitively as whole words or phrases (`ok` does not match `token`); a run of spaces inside a phrase matches any whitespace. Two triggers that match the same text under those rules (`i` and `İ`) are rejected at startup.
  - The longest trigger wins, and expansions are not scanned again. The expansion replaces just the matched words, so `Standup, please` becomes the expansion followed by `, please`.
  - For turns the bridge forwards, omp receives expanded text in `input_transcript.added`, the user `turn.done` and `delegation.created`. DEBUG logs the expanded user text as `user: ...`; INFO logs the actual matched word or phrase as `replacement fired for`, even if the bridge later discards the turn as a backchannel. Backchannel detection and language detection use the original transcript.
  - Trailing punctuation is kept: an expansion ending in `.` triggered by `standup.` ends in `..`. Leave the final period out of the expansion when the trigger is followed by punctuation.
- **`[conversation.units]`**: units to add or override (see below).
- **`[conversation.commands]`**: `enabled = true` (default) speaks shell commands in answers as a short phrase; `enabled = false` speaks them as text. Phrases can be configured per language (see [Spoken commands](#spoken-commands)).

### Text to speech profiles

Without a `[tts]` table, LFM3 speaks the answers with the `conversation.voice` above. A `[tts.profiles.<name>]` table names a backend, and `tts.default` picks the profile a call uses. The `lfm3` profile is built in; its `voice` (`female` or `male`) overrides `conversation.voice`, and the name `lfm3` is reserved for that backend.

The voice precedence is: the voice omp sends for the call (`omp config set live.voice`) beats the profile's `voice`, which beats `conversation.voice`. You can configure an `mlx` profile, but this release cannot run it. If `tts.default` selects it, call setup returns HTTP 503 before starting any model. Keep `tts.default = "lfm3"` or select another profile whose backend is `lfm3`.

### Spoken units

The voice model does no text normalization, so it reads `ms`, `GB` or `°C` letter by letter or wrongly. Before `/tts`, the bridge spells out a unit that follows a number, in the sentence's language. The transcript that omp and the UI see keeps the symbol.

- **Built in** (German and English): time (`ms`, `s`, `min`, `h`), data (`B`, `kB`, `KB`, `MB`, `GB`, `TB`, `KiB`, `MiB`, `GiB`), rates (`MB/s`, `GB/s`, `kbit/s`, `Mbit/s`, `Gbit/s`), frequency (`Hz`, `kHz`, `MHz`, `GHz`), length (`mm`, `cm`, `m`, `km`), mass (`mg`, `g`, `kg`), volume (`ml`, `l`), power (`W`, `kW`, `V`, `mA`, `Wh`, `kWh`), `px`, `fps`, `km/h`, `m/s`, `°C`, `°F` and `45°`. A number equal to 1 (`1`, `1,0`) takes the singular.
- **Matching.** Only a number directly before the unit, with no space or one space (also a non-breaking one) between: `5ms` and `5 ms`; decimals with `.` or `,` (`3,5 GB`), also without a leading digit (`.5 GB`). Longest symbol first (`km/h` before `km`); case-sensitive (`Mb` is left alone). Numbers inside identifiers or versions (`v1.5 GB`, `x5 ms`), followed by a letter, digit, `/`, caret or superscript (`5 mm²`, `5 mm^2`, `5 GB/month`), part of scientific notation (`1e-1 ms`), and thousands groups (`1,000 ms`, `1.000 ms`) do not expand as units; punctuation cleanup can still change them (for example, `5 mm^2` becomes `5 mm2`). In a range (`5-10 ms`) only the second number is followed by the unit, so the result is "5-10 milliseconds".
- **Single letters** (`s`, `h`, `m`, `l`, `g`, `B`, `V`, `W`) count only without a space: `5s` is spoken, `Schritt 3 s` is not.
- **Decimals.** The speech says the separator between digits: `3.5` is "3 point 5" in English and `3,5` is "3 Komma 5" in German, also before a unit ("3 point 5 gigabytes"). Digits stay digits (`3.14` is "3 point 14"). The decimal rule preserves common thousands-group forms (`1,000`), dotted forms with three or more parts, IP addresses, prefixed versions such as `v1.5` and scientific notation such as `1.5e4`. Bare two-part dates and versions can be read as decimals; `21.12` becomes "21 point 12" in English. URLs are not guaranteed to survive general text cleanup unchanged. The transcript does not spell out decimal separators.
- **Custom units.** `[conversation.units]` in `config.toml` maps a symbol to the words to say, for both languages and in place of a built-in with the same symbol. A flat string is said verbatim for singular and plural; `{ singular = "...", plural = "..." }` sets both forms. Blank (empty or whitespace-only) symbols or words, and other types, fail at startup.
- `%` and `€` are not spelled out.

### Spoken commands

Shell commands in an answer are not read out word by word. The bridge speaks a short phrase in their place, and the transcript and `turn.done` keep the command text.

- **Detection is conservative.** A backtick span that is a command (`` `uv sync` ``, `` `npm test` ``), a `$`/`%` prompt line, also in a quote, and a bare command whose shape is clear (`git status -s`, `run pytest tests/x.py -q`) are detected. Prose stays spoken as it is (`I will test the code.`), and so do a bare `npm test` in a sentence, code such as `` `x = a | b` `` and a lone path such as `` `./src/app.py` ``.
- **Phrases.** Only the command is replaced, so an instruction stays one: ``Run `uv sync` first`` is spoken as "Run the command shown on screen first". A line with nothing but commands becomes a sentence of its own, "The command is shown on screen." Commands joined by "and then" or "danach" become one plural phrase. Each language rotates through its phrases; the sentence's language picks the set.
- **Configuration.** `[conversation.commands]` takes `enabled` and optional `en` and `de` tables. Each table may set `inline`, `inline_plural`, `inline_dative`, `inline_plural_dative`, `sentence` and `sentence_plural`, each a non-empty list of strings of at most 200 characters with a letter; a set kind replaces the built-in list of that kind. The dative kinds are German only and apply after a preposition such as "mit" or "von" (and "vom"/"zum"); their phrases carry their own article. Other keys, kinds, or types fail at startup, naming the key.
- **Logs.** INFO logs how many commands an answer spoke as phrases. DEBUG logs each command.

### MCP configuration server

`omp-local-live mcp` runs a stdio MCP server that lets omp change the allow-listed runtime settings, replacements, spoken units and command speech. Changes persist to `overrides.toml` in the state directory and are logged in `overrides.log`. The server needs the `mcp` extra: `uv sync --extra mcp` in the checkout. The bridge itself does not need it.

Add it to `~/.omp/agent/mcp.json`:

```json
{
  "mcpServers": {
    "omp-local-live": {
      "type": "stdio",
      "command": "uv",
      "args": ["run", "--directory", "/path/to/omp-local-live", "--extra", "mcp", "omp-local-live", "mcp"]
    }
  }
}
```

Tools: `settings_get`, `settings_set`, `settings_reset`, `replacements_list|set|remove`, `units_list|set|remove`, `command_replacement_list`, `command_replacement_set_enabled`, `command_replacement_set_phrases`, `command_replacement_remove_phrases`, `status`. Every change result states its `result` (`applied`, `persisted_pending` or `unchanged`) and `effective_from`. A setting takes effect when the bridge reads it, not when the change is written. Each server process accepts at most 30 changes per minute. Replacements rewrite what you say before the agent gets it, which makes them a prompt-injection channel; see [Security](#security).

The server cannot change secrets, binaries, paths, ports or hosts, and never returns a secret; an error about a broken config file can name the file. It runs no shell.

## Resource usage

Measured on a 16 GB Apple M1 Pro with the default config: one bridge, one llama-server, one call with a single spoken question and answer, five repeats. The sampler read each process once per second with `proc_pid_rusage`. CPU is percent of one core, so the llama-server peak can exceed 100% when it runs several threads. Memory is RSS (resident pages, including the memory-mapped model file) and the macOS physical footprint (`ri_phys_footprint`, the figure macOS uses for memory pressure). Medians over the five runs, range in brackets.

| Phase | Bridge CPU | Bridge RSS | llama-server CPU | llama-server RSS | llama-server footprint |
|---|---|---|---|---|---|
| Bridge idle, no call | ~0% | 89 MB (89–95) | not running | not running | not running |
| Call open, listening (silence) | 8% mean, 10% peak | 85 MB (78–90) | 0.35% mean, 0.46% peak | 1.39 GB (1.37–1.40) | 390 MB (388–408) |
| Exchange (speech in, answer spoken) | 9% mean, 12% peak | 85 MB (63–91) | 21% mean (19–23), 123% peak (82–125) | 1.40 GB (1.35–1.42) | 390 MB (389–391) |

- The llama-server exists only during a call: none while idle, and it stops 0.1 s (0.09–0.11) after the call closes.
- Model load: 1.0–1.15 s in four runs, 9.7 s in the first one.
- Voice-to-voice, from the end of the user's turn to the first audio on the call: 158–159 ms, and 538 ms in the slow-load run. This is the bridge's share only; the agent's response time adds to it.

Longer answers or speech-heavy calls raise the llama-server CPU.

## Logging

`[server] log_level` in `config.toml` sets the level (DEBUG, INFO, WARNING, ERROR or CRITICAL; default INFO).

- **INFO** includes counts, timings, call and llama-server lifecycle events (`user turn: N chars`, `voice-to-voice N ms`, `barge-in after N chars`, the call's open and close reasons, llama-server's start, ready and stop lines), and the actual transcript text matched by each `replacement fired for` record (a word or phrase).
- **DEBUG** additionally includes expanded user transcripts (`user: ...`), delegated user text, ignored backchannels, silent commentary and state updates, the text reported on barge-in, and pieces of answers that were checked for commands. The bridge logs sentence count and language for normal spoken answers, not the full answer.

Where the logs go:

- A manual `serve` writes bridge logs to stderr; it does not create `bridge.log`.
- launchd writes `logs/bridge.log`. `scripts/install-launchd.sh` makes `logs/` mode 0700 and the file 0600.
- In either mode, llama-server's stdout and stderr go to `backend.log_file` (default `logs/llama-server.log`). The bridge appends there, requesting mode 0700 for a new log directory and 0600 for a new log file; it leaves existing permissions unchanged.

Nothing rotates the logs. Delete them when you no longer need them.

## Security

The bridge is built for one user on one Mac. To report a vulnerability, see [SECURITY.md](SECURITY.md). What the bridge protects, and what it does not:

- **Requests.** A request must have exactly one `Host` header. Missing or duplicate `Host` headers, or an absolute request target whose authority disagrees with `Host`, get HTTP 400. An untrusted `Host` gets HTTP 421. If an `Origin` is present, it must be `http://` on a trusted authority or the request gets HTTP 403. These checks also apply to `/healthz`.
- **API key.** When `server.api_key` (or `OMP_LOCAL_LIVE_API_KEY`) is set, every request needs `Authorization: Bearer <key>`, or gets HTTP 401. Only `/healthz` is exempt; it returns `{"ok": true}` and nothing else.
- **Offers.** The bridge checks an `application/sdp` offer before starting its model. It accepts a body of at most 65,536 bytes, exactly one audio media section, at most one SCTP data-channel media section, and at most 64 ICE candidates. Audio must be `sendrecv` (the default if omitted). Wrong content type gets HTTP 415, an oversized body gets HTTP 413, and an offer rejected by preflight gets HTTP 400.
- **Sideband.** The `/v1/realtime` WebSocket (under the default base path) requires the current call ID. An unknown, closing or not-ready call gets HTTP 404; a call that already has a sideband socket gets HTTP 409. Incoming WebSocket messages are limited to 1 MiB.
- **llama-server.** By default the child binds to `127.0.0.1`. The bridge generates a per-spawn alias and, unless `OMP_LOCAL_LIVE_LLAMA_API_KEY` is nonempty, a per-spawn key. Readiness requires a successful `/v1/models` response listing the expected alias; the probe sends the key as a Bearer token. Alias and key reach the child through its environment, because every user on the Mac can read process arguments. The bridge passes through only `PATH`, `HOME`, `TMPDIR` and `LANG` from its own environment and adds `BRIDGE_PID`, `LLAMA_API_KEY` and `LLAMA_ARG_ALIAS`. Trusted `backend.extra_args` can change the child's bind address.
- **Downloads.** Files come only from pinned revisions with pinned sizes and sha256 (see [Install](#install)). Redirects must stay on https.
- **Config.** `config.local.toml` is git-ignored, so local keys stay out of commits. If you put a key there, run `chmod 600 config.local.toml`.

What remains:

- The bridge does not prove itself to omp. An API key tells the bridge who omp is, not the reverse. While nothing holds the port, any process on the Mac, also another user's, can take it; omp would send it your microphone audio and the key, and pass its replies to the agent as your words. The launchd job avoids this by holding the port as long as it is loaded.
- A `server.host` other than loopback needs an API key, but the key, transcripts and answers then cross the network in clear text, over plain HTTP and WebSocket. Keep the bridge on loopback.
- The SDP answer lists the bridge's ICE candidates, including its LAN addresses. Anyone who can read the answer learns them.
- Loopback without a key trusts any local process that can connect, including processes run by other users on the Mac. Such a process can start its own call and receive the answer.
- Microphone audio is sent to the voice model for transcription; eligible transcripts go to omp's agent. Agent text is cleaned for speech, then sent to the voice model for synthesis. Neither path filters instructions. The bridge gives the voice model no tools; omp's agent may have tools.
- There is no wake word. Once omp starts a live session, the bridge uses voice activity detection to select microphone audio for transcription.
- Config is trusted input: `backend.llama_server` names the executable the bridge runs, and `backend.extra_args` are passed to it as arguments. An `mlx` profile's `command` is validated but not executed in this release.
- MCP replacements persist in `overrides.toml` until removed, and their expansions go to omp's agent as the user's words. Any MCP client that can set one can steer the agent when its trigger is spoken; at most 200 replacements are kept. The MCP server runs only if omp is configured to start it. `replacements_list` shows each entry's source, `overrides.log` records each change after it is written, and `replacements_remove` deletes an entry.

## Limits

- A call needs an active network interface. The bridge's WebRTC library skips loopback addresses, so with Wi-Fi off and no cable the call cannot connect, although the voice connection never leaves the Mac.
- Wheel installs are not supported; run from a checkout with `uv sync`.
- A bare two-part version like `3.12` sounds like a decimal. Write `v3.12` or `3.12.1` to preserve the separators sent to TTS.

## Tests

`uv run pytest` runs the non-live suite; it needs neither models nor llama-server. Add `--extra mcp` to include the MCP server's tests. The live end-to-end suite needs the downloaded models, llama-server, macOS `say` with the voices Anna and Samantha, and `ffmpeg`, and runs with `uv run pytest -m live`; end any live call first. An aiortc client plays omp against real bridges and the real model:

| Test | Checks |
|---|---|
| `test_conversation[de/en]` | `session.started`; `input_transcript.added` and the user `turn.done` with the right words; `delegation.created` carrying the transcript; the agent answer sent as `response.speak` comes back as `output_transcript.added`, audible audio and the assistant `turn.done`; that audio, transcribed again, has the answer's words and language |
| `test_agent_messages` | chunked `delegation.context.append` with an omp wrapper and a code block; `session.context.append` update; commentary and state stay silent |
| `test_barge_in` | talking over an answer stops it, emits `turn.interrupted`, and delegates the new words |
| `test_lifecycle` | no llama-server before a call, exactly one during, none within 3 s of `session.close` and of a SIGKILLed client; second call gets 409 |
| `test_bridge_killed` | SIGKILL of the bridge still stops the model |

The test client strips ICE candidates from its offer, as omp's native peer may, so the bridge has to learn them from the connectivity checks.

`tests/.cache/metrics.json` receives latency and memory figures. `uv run python scripts/measure_load.py` measures cold and warm model load.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) covers the setup, the tests and what a pull request needs.

## Third-party components

The bridge's code is MIT licensed (see `LICENSE`). It does not bundle any model weights or native binaries; the components below keep their own licenses.

- **omp**: MIT License, © Mario Zechner, Can Bölük and Stencil Labs, Inc. Installed separately. The bridge implements its live protocol, and the live tests quote its message wrappers.
- **LFM3-Audio-2B and LFM3-Omni-2B (GGUF weights)**: Liquid AI's LFM Open License v1.0 ([Audio](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/blob/main/LICENSE), [Omni](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/blob/main/LICENSE)). `omp-local-live download` fetches them from Hugging Face into `models/`; they are not in this repository. Redistributing them requires passing on the license and its notices (section 4); commercial use has a revenue limit (section 5).
- **Silero VAD**: MIT License. Downloaded on first setup, not bundled.
- **llama.cpp** (`llama-server`): MIT License. Installed separately, for example with Homebrew.
- **PyAV** (`av`): BSD-3-Clause (PyAV's own license, in the wheel's license files). The wheel also bundles FFmpeg libraries, whose terms are not in the wheel's license directory. The inspected macOS arm64 wheel's libavcodec reports LGPL version 3 or later, but the terms depend on the build. Before you redistribute a PyAV wheel, verify the FFmpeg license and build configuration for that exact wheel.
