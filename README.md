# all-pi-subagent

A Pi package that adds a background-first `subagent` workflow to Pi.

## What it provides

- `subagent` with `single`, `parallel`, and `chain` modes
- background execution by default
- continuation into a still-running background subagent via `sessionId`
- background task notifications with `Task ID`
- `get_subagent_result` for background/saved session polling
- `list_subagent_tasks` with task filters
- `list_subagent_models` for model discovery
- built-in sample agents under `agents/`
- workflow prompts under `prompts/`

## Install

### From GitHub

```bash
pi install git:github.com/LingyeNBird/all-pi-subagent@v0.1.0
```

or

```bash
pi install https://github.com/LingyeNBird/all-pi-subagent@v0.1.0
```

### From local path

```bash
pi install "C:\Users\MSIK\projects\任务\all-pi-subagent"
```

### Project-local install

```bash
pi install -l "C:\Users\MSIK\projects\任务\all-pi-subagent"
```

After install:

```bash
/reload
```

## Package structure

```text
all-pi-subagent/
├── LICENSE
├── README.md
├── package.json
├── index.ts
├── agents.ts
├── agents/
│   ├── scout.md
│   ├── planner.md
│   ├── reviewer.md
│   └── worker.md
├── prompts/
│   ├── implement.md
│   ├── scout-and-plan.md
│   └── implement-and-review.md
└── subagent-lingye.json.example
```

## Pi manifest

This repo is a single Pi package. The package manifest is declared in `package.json`:

```json
{
  "pi": {
    "extensions": ["./index.ts"],
    "prompts": ["./prompts"]
  }
}
```

Notes:

- `index.ts` is the package entry extension.
- `prompts/` is exported as Pi prompt templates.
- `agents/` is loaded by extension code as package-local built-in subagents.

## Tools

- `subagent`
- `get_subagent_result`
- `list_subagent_tasks`
- `list_subagent_models`

## Default behavior

### Background-first

`subagent` defaults to background mode.

- leave `runInBackground` unset to use background mode
- set `runInBackground: false` to force foreground mode

### Notifications

- `backgroundNotifyMode: "final"` sends one final summary notification
- `backgroundNotifyMode: "each"` sends per-item or per-step notifications

For `each`, the final notification uses explicit scope text:

- `parallel`: `All child items in this background parallel task completed.`
- `chain`: `All steps in this background chain task completed.`

### Task filters

`list_subagent_tasks` supports:

- `runKind`
- `mode`
- `status`
- `taskId` as a partial string match
- `taskId` as a string array, merged and deduplicated
- `taskSummary` as a substring match

## Debug config

Debug logging is controlled by:

```text
C:\Users\MSIK\.pi\config\subagent-lingye.json
```

Example:

```json
{
  "debug_log": "off"
}
```

Rules:

- `off` disables `subagent-background-debug`
- `on` enables `subagent-background-debug`
- missing file or invalid JSON is treated as `off`

A sample config file is included as `subagent-lingye.json.example`.

## Model strategy

- prefer the model defined by the selected subagent
- use `list_subagent_models` before overriding models
- use `model: "current"` to inherit the current session model
- use stronger models for harder reasoning and faster models for lighter work

## Local development

No build step is required. Pi loads the TypeScript sources directly.

Try it without installing:

```bash
pi -e "C:\Users\MSIK\projects\任务\all-pi-subagent"
```

## Publish workflow

Typical local steps:

```bash
cd "C:\Users\MSIK\projects\任务\all-pi-subagent"
git init
git add .
git commit -m "Initial release"
git remote add origin https://github.com/LingyeNBird/all-pi-subagent.git
git branch -M main
git push -u origin main
```

To support pinned install refs such as `@v0.1.0`, add and push a tag:

```bash
git tag v0.1.0
git push origin v0.1.0
```
