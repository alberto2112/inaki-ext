# inaki-ext

Public extensions for [Inaki](https://github.com/alberto2112/inaki), a multi-agent assistant.
Each folder is a self-contained extension: a `manifest.py` that declares tools (and
optionally skills) that Inaki auto-discovers at startup.

| Extension | Tool name | What it does | Needs |
|---|---|---|---|
| `shell_exec` | `shell_exec` | Runs shell commands on the host (`timeout` per call, 900 s by default and at most) | — (see [Security](#security)) |
| `tool_factory` | `create_tool` | Scaffolds a new extension (manifest, tool, optional skill) in `~/.inaki/ext/` | — |
| `nominatim` | `reverse_geocode` | Turns GPS coordinates into an address via OpenStreetMap Nominatim | Internet access |
| `math_calculator` | `math_calculator` | Precise arithmetic, algebra, trigonometry, logs | — |
| `ideogram` | `ideogram` | Generates and edits images with Ideogram 4.5 | [Ideogram API key](https://ideogram.ai) |
| `treblo` | `treblo` | Generates songs with Treblo (Melodia) | [Treblo API key](https://treblo.com/developers) |
| `web_search` | `web_search` | Searches the web with Tavily | [Tavily API key](https://tavily.com) |

No extra Python dependencies: everything they import (`httpx`, `pyyaml`) already ships with Inaki.

## How Inaki finds extensions

Inaki scans every directory listed in `app.ext_dirs` (in `<home>/config/global.yaml`)
for `*/manifest.py`. The default is `['ext']`, which resolves to `<home>/ext`
(`~/.inaki/ext` unless you use `--home` / `INAKI_HOME`).

**The directory must be named `ext`.** The extensions import their own modules as
`ext.<name>...`, so the folder that contains them has to be called `ext`, wherever it lives.

## Manual install

### All extensions

```bash
git clone https://github.com/alberto2112/inaki-ext.git ~/.inaki/ext
```

If `~/.inaki/ext` already exists, either merge the folders you want into it (next section)
or clone somewhere else, keeping the name `ext`, and add that path to `app.ext_dirs`:

```bash
git clone https://github.com/alberto2112/inaki-ext.git ~/src/inaki-extensions/ext
```

```yaml
# ~/.inaki/config/global.yaml
app:
  ext_dirs:
    - ext                          # <home>/ext, your existing extensions
    - ~/src/inaki-extensions/ext   # this repo
```

Two directories with the same extension name will clash: the first one loaded wins.

### Only some extensions

Copy just the folders you want into your extensions directory:

```bash
git clone https://github.com/alberto2112/inaki-ext.git /tmp/inaki-ext
cp -r /tmp/inaki-ext/nominatim /tmp/inaki-ext/math_calculator ~/.inaki/ext/
```

### Activate

Extensions load at startup. Restart the daemon (`sudo systemctl restart inaki` if you
installed the unit with `inaki service install`), or send `/reload` from Telegram as an
operator.
Check the log for `falló al cargar manifest` warnings: a broken manifest is skipped,
it never stops the daemon.

### API keys (ideogram, treblo)

The keys live in Inaki's tool config store (`<home>/config/tool_config.yaml`, key
encrypted at rest), not in `global.yaml`. The simplest way to set them is to ask the
agent in chat:

> Configure ideogram with this API key: `...`

The agent calls the tool's `configure` operation; `show_config` shows the stored
config with the key masked.

## Install by asking an LLM

### Inaki itself

If Inaki already has `shell_exec` (or any other shell access), ask it in chat:

> Install the Inaki extensions `nominatim` and `math_calculator` from
> https://github.com/alberto2112/inaki-ext into my extensions directory, then tell me
> to restart.

### A coding agent (Claude Code, Codex, ...)

Paste this prompt into an agent running on the machine where Inaki runs, editing the
list of extensions:

```text
Install these Inaki extensions from https://github.com/alberto2112/inaki-ext:
<all | shell_exec, tool_factory, nominatim, math_calculator, ideogram, treblo>

Rules:
1. Find the Inaki home: $INAKI_HOME if set, otherwise ~/.inaki.
2. Read app.ext_dirs in <home>/config/global.yaml. Relative paths resolve against
   <home>; the default is ['ext'] -> <home>/ext.
3. The extensions import themselves as `ext.<name>`, so they must end up inside a
   directory literally named `ext` that is listed in app.ext_dirs.
4. Clone the repo to a temporary directory and copy only the requested extension
   folders into that `ext` directory. If a folder with the same name already exists,
   stop and ask me before overwriting it.
5. Do not touch any other file under <home> and never print API keys.
6. Tell me to restart the Inaki daemon (or send /reload). If I asked for ideogram or
   treblo, remind me to set the API key by asking the agent to run the tool's
   `configure` operation.
```

## Security

`shell_exec` runs any command the model decides to run, as the user the daemon runs
as, with no allow-list and no operator check. Anyone who can talk to an agent that has
this tool can, in practice, run commands on your machine.

Folders in `app.ext_dirs` load into every agent. To give `shell_exec` to a single agent,
put it in that agent's private extensions directory instead,
`<home>/agents/main/<agent-id>/ext/shell_exec/`, and only on an agent reachable by
people you trust.

`tool_factory` writes new code into `~/.inaki/ext/`, which Inaki then loads and runs.
Treat it with the same care.

## Writing your own

Each extension is a folder with a `manifest.py` declaring `TOOLS` (classes implementing
`ITool`), `SKILLS` (YAML paths relative to the folder) and `KNOWLEDGE_SOURCES`, all
optional. See `docs/tools_y_skills.md` in the Inaki repo, or use these extensions as
examples.

## License

[MIT](LICENSE). Use, modify and redistribute freely, keeping the copyright notice.
