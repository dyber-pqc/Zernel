# Zernel ML Studio (editor extension)

Runs, metrics, datasets, models, model servers and GPU memory of a Zernel
machine, in the side bar of a VS Code compatible editor. On the Zernel
desktop image it comes installed in VSCodium, as Zernel ML Studio
(`docs/ml-studio.md`).

It is plain JavaScript with no build step and no dependencies at run time:
the folder is the extension. The editor loads `extension.js`.

| Path | What it is |
|---|---|
| `extension.js` | Connects the pieces to the editor: lists, commands, timers |
| `src/cli.js` | Asks `zernel` for JSON and checks its shape |
| `src/gpu.js` | Reads GPU memory from `zerneld` and decides what may be shown |
| `src/chat.js` | Talks to a model server: finds servers, lists models, sends a conversation and reads the reply as it is written |
| `src/markdown.js` | Reads what a model wrote into plain blocks, so that no reply is ever put on a page as HTML |
| `src/page.js`, `src/datasetPage.js` | Work out what the page of a run and of a dataset say |
| `src/format.js`, `src/compare.js`, `src/args.js` | Wording, comparison, argument splitting |
| `src/*View.js`, `src/*Panel.js` | The lists and the pages, as the editor sees them |
| `src/toolbar.js` | The buttons along the status bar (Run, Runs, Datasets, Talk to a Model, ML Tools) |
| `src/machinesView.js`, `src/machineWords.js` | The Machines list, and how a machine is described in it ([remote-machines.md](../../../../docs/remote-machines.md)) |
| `media/` | The pages (web views) for a run, a dataset and a conversation, the chart arithmetic, the styles, the icon |
| `test/` | Tests of everything that does not need an editor, among them the chat protocol against a stand-in server |

The extension keeps no data and decides nothing about runs. `zernel run`
records them and `zernel exp list --json`, `zernel exp show <id> --json`
and `zernel model list --json` report them, and `zernel data profile
<file> --json` reads a data file (see `docs/cli.md`). GPU memory comes
from `zerneld` (see `docs/ebpf.md`). Conversations go to whichever model
server the user picked, and nowhere else.

## Working on it

```bash
npm install        # only the type checker and the editor's type definitions
npm run check      # type-checks the JavaScript through its JSDoc comments
npm test           # runs test/ with the test runner that comes with Node
```

To try it in an editor, open this folder in VSCodium and press F5, or link
the folder into `~/.vscode-oss/extensions/dyber.zernel-ml-studio-0.1.0`.

The icon `media/ml-studio.svg` is drawn by
`zernel-desktop/brand/build_marks.py`. Edit the script, not the file.
