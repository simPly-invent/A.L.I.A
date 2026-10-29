# Friday for VS Code

Friday, the coding agent, in a side panel. The extension starts
`friday --stdio` on the open folder and shows the chat: streamed answers,
the agent's steps, and the approval of each system command.

## Setup

1. Install A.L.I.A (`make install` in its repository).
2. In the VS Code settings, set `friday.projectPath` to that repository's
   directory. The extension then runs
   `uv run --project <projectPath> --env-file <projectPath>/.env friday --stdio`.
   Or set `friday.command` to a full command of your own.
3. Open the Friday icon in the activity bar.

The `/` commands of the terminal work here too (`/chat`, `/model`, `/undo`...).
friday's own logs are in the "Friday" output channel.

## Develop

Open this `vscode/` folder in VS Code and press F5: a new window starts
with the extension loaded.

## Package

```bash
npx @vscode/vsce package
code --install-extension friday-0.0.1.vsix
```
