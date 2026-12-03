# config/ -- runtime profiles

The one place for `light_ai` runtime settings (flat `key = value` INI files read by `--config`). Look here for what a
run was configured with; settings never live in `build/`, which is disposable (`rm -rf build`, a fresh build directory)
and full of generated output where a hand-written profile gets lost.

| File | Tracked | Purpose |
|------|---------|---------|
| `light_ai.ini.example` | yes | Template with the production defaults. |
| `light_ai.ini` | no (`/config/*.ini` in `.gitignore`) | Local default profile: `scripts/run.sh` loads it unless `LIGHT_AI_CONFIG` or `--config` is given. Create it with `cp config/light_ai.ini.example config/light_ai.ini`. |
| `<name>.ini` | no | Any other profile, e.g. one for a task or an A/B run: `./scripts/run.sh --config config/<name>.ini` or `./build/light_ai --config config/<name>.ini`. |

Claude Code sessions, and subagents whose role allows edits, may create and edit the `*.ini` files here: a profile
written for a task or a run gets its own descriptive name; changing `light_ai.ini` itself is reported to the user; a
profile the agent did not create is never overwritten or deleted (a taken name -> pick a new one). They never write an INI or
other settings file into `build/`. The CLI flags override the INI, and relative paths in a profile (`./misc/...`,
`build/reid.csv`) resolve against the working directory, which is `light_ai/` for `scripts/run.sh` and the unit template.
