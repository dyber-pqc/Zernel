// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * Zernel ML Studio: runs, metrics, models and GPU memory of this machine,
 * in the side bar of the editor.
 *
 * The extension keeps and decides nothing about runs itself. `zernel`
 * records them and reports them as JSON (src/cli.js), `zerneld` reports GPU
 * memory (src/gpu.js), and this file connects those to the editor: three
 * lists, the page of a run, and the command that starts one.
 */

const vscode = require('vscode');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const pyenv = require('./src/pyenv');
const cli = require('./src/cli');
const args = require('./src/args');
const format = require('./src/format');
const { RunsView } = require('./src/runsView');
const { ModelsView } = require('./src/modelsView');
const { ModelPanels, VIEW_TYPE: MODEL_VIEW_TYPE } = require('./src/modelPanel');
const { signatureWords } = require('./src/modelPage');
const { GpuView } = require('./src/gpuView');
const { RunPanels, VIEW_TYPE } = require('./src/runPanel');
const { RunsTablePanel, VIEW_TYPE: RUNS_TABLE_VIEW_TYPE } = require('./src/runsTablePanel');
const chat = require('./src/chat');
const { ServersView } = require('./src/serversView');
const { MachinesView, describe: describeMachine } = require('./src/machinesView');
const { ChatPanels } = require('./src/chatPanel');
const { ToolServer } = require('./src/toolServer');
const { Toolbar } = require('./src/toolbar');
const { shortRun } = require('./src/assistant');
const { DatasetsView, EXTENSIONS: DATA_EXTENSIONS, PATTERN: DATA_PATTERN, isDataFile } = require('./src/datasetsView');
const { DatasetPanels, PARQUET_EDITOR, VIEW_TYPE: DATASET_VIEW_TYPE } = require('./src/datasetPanel');
const ollama = require('./src/ollama');
const { ToolsView } = require('./src/toolsView');
const { ToolsPanel, VIEW_TYPE: TOOLS_VIEW_TYPE } = require('./src/toolsPanel');
const { tilde: tildeIn } = require('./src/toolsPage');
const { runInPanel } = require('./src/processPanel');

/** How often things are read again, in ms. */
const EVERY = {
    tick: 2000,
    runsWhileRunning: 2500,
    runsIdle: 20000,
    gpus: 4000,
    gpusIdle: 30000,
    models: 30000,
    servers: 20000,
    tools: 60000,
    mlEnvironment: 6000,
};

/** Where the key of a model server is kept: with the secrets of the editor, under the address it belongs to. */
const KEY_PREFIX = 'zernel.chat.key:';

/** Extensions offered from the registry of the editor, never bundled. */
const PYTHON_EXTENSIONS = ['ms-python.python', 'ms-toolsai.jupyter'];
const ASSISTANT_EXTENSION = 'Continue.continue';

/** @param {vscode.ExtensionContext} context */
function activate(context) {
    const output = vscode.window.createOutputChannel('Zernel ML Studio', { log: true });

    const settings = () => {
        const config = vscode.workspace.getConfiguration('zernel');
        return {
            cli: (config.get('cliPath', 'zernel') || 'zernel').trim() || 'zernel',
            port: config.get('telemetryPort', 9091),
            limit: config.get('runs.limit', 50),
            openOnStart: config.get('runs.openOnStart', true),
        };
    };

    const runs = new RunsView(settings, output);
    const models = new ModelsView(settings, output);
    const gpus = new GpuView(settings);
    const toolbar = new Toolbar(vscode, () => vscode.workspace.getConfiguration('zernel').get('toolbar.show', true));
    const panels = new RunPanels(context, settings, output);
    const modelPanels = new ModelPanels(context, settings, models, output);
    const runsTable = new RunsTablePanel(context, settings, output, {
        openRun: (id) => panels.open(id),
        compare: (a, b) => panels.open(a, { other: b }),
    });

    const runsTree = vscode.window.createTreeView('zernel.runs', { treeDataProvider: runs });
    const modelsTree = vscode.window.createTreeView('zernel.models', { treeDataProvider: models });
    const gpusTree = vscode.window.createTreeView('zernel.gpus', { treeDataProvider: gpus });

    /**
     * The model servers added by hand. The setting is kept for the machine,
     * so a folder that is opened cannot point conversations somewhere else.
     * @returns {import('./src/chat').Endpoint[]}
     */
    const addedServers = () => {
        /** @type {any[]} */
        const list = vscode.workspace.getConfiguration('zernel').get('chat.servers', []);
        return (Array.isArray(list) ? list : [])
            .filter((entry) => entry && typeof entry.url === 'string' && entry.url.trim() !== '')
            .map((entry) => ({ name: typeof entry.name === 'string' && entry.name.trim() ? entry.name.trim() : entry.url, url: entry.url.trim() }));
    };
    /**
     * The key of a server, if one was given. A key belongs to an address,
     * not to a name: it is never sent anywhere else.
     * @param {import('./src/chat').Endpoint} endpoint
     */
    const keyFor = async (endpoint) => {
        try {
            return await context.secrets.get(KEY_PREFIX + chat.place(endpoint.url).origin);
        } catch {
            return undefined;
        }
    };
    const servers = new ServersView(addedServers, keyFor);
    const serversTree = vscode.window.createTreeView('zernel.servers', { treeDataProvider: servers });
    // The machines of ~/.ssh/config, to run on over SSH.
    const machines = new MachinesView(() => settings().cli);
    const machinesTree = vscode.window.createTreeView('zernel.machines', { treeDataProvider: machines });
    // zernel's tool server, for models that may look at runs, models and
    // data files. Data files are read in the open folders only, and with
    // no folder open, nowhere.
    const toolServer = new ToolServer(
        () => {
            const folders = (vscode.workspace.workspaceFolders ?? []).filter((folder) => folder.uri.scheme === 'file');
            const roots = folders.flatMap((folder) => ['--root', folder.uri.fsPath]);
            return {
                command: settings().cli,
                args: ['mcp', ...(roots.length > 0 ? roots : ['--no-data'])],
                cwd: folders[0]?.uri.fsPath ?? os.homedir(),
            };
        },
        { log: (line) => output.info(`zernel mcp: ${line}`), version: String(context.extension.packageJSON.version ?? '0') },
    );
    const chats = new ChatPanels(context, keyFor, () => servers.answering(), output, toolServer);

    const datasets = new DatasetsView();
    const datasetsTree = vscode.window.createTreeView('zernel.datasets', { treeDataProvider: datasets });
    const datasetPanels = new DatasetPanels(context, settings, output);
    const dataWatcher = vscode.workspace.createFileSystemWatcher(DATA_PATTERN, false, true, false);
    dataWatcher.onDidCreate(() => void datasets.refresh());
    dataWatcher.onDidDelete(() => void datasets.refresh());

    const tools = new ToolsView(settings, output);
    const toolsPanel = new ToolsPanel(context, tools, servers);
    /** A path with the home folder written as ~. @param {string} file */
    const tilde = (file) => tildeIn(file, os.homedir());

    /**
     * Makes the Zernel ML environment the interpreter of this folder, once:
     * see src/pyenv.js. It is looked for again and again, because
     * `zernel install` may create it while the editor is open.
     */
    const mlEnvironment = { settled: false, busy: false, lookedAt: 0, failures: 0, missing: 0 };
    /** Gives up after a few tries that did not take, and says so once. */
    const mlEnvironmentNotTaken = (/** @type {string} */ why) => {
        mlEnvironment.failures += 1;
        if (mlEnvironment.failures >= 5) {
            mlEnvironment.settled = true;
            output.warn(`The Zernel ML environment could not be made the interpreter: ${why}`);
        }
    };
    const chooseMlEnvironment = async () => {
        if (mlEnvironment.settled || mlEnvironment.busy) {
            return;
        }
        mlEnvironment.lookedAt = Date.now();
        // In a folder that is not trusted yet, the Python extension runs
        // with most of itself switched off and takes no interpreter.
        // Nothing is tried, and nothing remembered, until the folder is
        // trusted.
        if (!vscode.workspace.isTrusted) {
            return;
        }
        const target = pyenv.interpreterPath();
        const facts = {
            exists: fs.existsSync(target),
            chosenBefore: context.workspaceState.get(pyenv.REMEMBERED, false),
            active: /** @type {string | undefined} */ (undefined),
            target,
        };
        if (pyenv.decide(facts) === 'wait') {
            return;
        }
        if (pyenv.decide(facts) === 'leave') {
            mlEnvironment.settled = true;
            return;
        }
        const python = vscode.extensions.getExtension(pyenv.PYTHON_EXTENSION);
        if (!python) {
            // Not there, or not there yet: an extension that was switched
            // off while the folder was not trusted comes back a moment
            // after the folder is trusted. Looked for again for a while,
            // and whenever the set of extensions changes.
            mlEnvironment.missing += 1;
            if (mlEnvironment.missing >= 40) {
                mlEnvironment.settled = true;
            }
            return;
        }
        mlEnvironment.busy = true;
        try {
            /** @type {any} */
            const api = python.isActive ? python.exports : await python.activate();
            const environments = api?.environments;
            if (typeof environments?.updateActiveEnvironmentPath !== 'function') {
                mlEnvironment.settled = true;
                return;
            }
            const folder = vscode.workspace.workspaceFolders?.[0];
            facts.active = environments.getActiveEnvironmentPath?.(folder)?.path;
            if (pyenv.decide(facts) === 'choose') {
                await environments.updateActiveEnvironmentPath(target, folder);
                // Asked is not the same as done: only an interpreter that
                // was really taken is remembered as chosen.
                if (!pyenv.samePath(environments.getActiveEnvironmentPath?.(folder)?.path, target)) {
                    mlEnvironmentNotTaken('the Python extension did not take it');
                    return;
                }
                output.info(`Python files and notebooks now run with the Zernel ML environment: ${target}`);
            }
            await context.workspaceState.update(pyenv.REMEMBERED, true);
            mlEnvironment.settled = true;
        } catch (error) {
            mlEnvironmentNotTaken(error instanceof Error ? error.message : String(error));
        } finally {
            mlEnvironment.busy = false;
        }
    };

    /** Reads again whatever is on screen and due. */
    const tick = () => {
        if (!vscode.window.state.focused) {
            return;
        }
        const now = Date.now();
        if (!mlEnvironment.settled && now - mlEnvironment.lookedAt >= EVERY.mlEnvironment) {
            void chooseMlEnvironment();
        }
        const runsEvery = runs.hasRunning ? EVERY.runsWhileRunning : EVERY.runsIdle;
        if ((runsTree.visible || runs.hasRunning) && now - runs.readAt >= runsEvery) {
            void runs.refresh();
        }
        // GPU memory is in the status bar, so it is read whether or not its
        // list is open. A machine that reports none is asked far less often.
        const reporting = gpus.telemetry.kind === 'measured' || gpus.telemetry.kind === 'simulated';
        if (now - gpus.readAt >= (gpusTree.visible || reporting ? EVERY.gpus : EVERY.gpusIdle)) {
            void gpus.refresh();
        }
        if (modelsTree.visible && now - models.readAt >= EVERY.models) {
            void models.refresh();
        }
        // Model servers come and go as they are started and stopped.
        if (serversTree.visible && now - servers.readAt >= EVERY.servers) {
            void servers.refresh();
        }
        // Tools change when something is installed, here or in a terminal.
        if (toolsPanel.visible() && tools.busy === null && now - tools.readAt >= EVERY.tools) {
            void tools.refresh();
        }
        panels.refreshLive();
        runsTable.tick(now);
    };
    const timer = setInterval(tick, EVERY.tick);

    const refreshAll = () => {
        void runs.refresh();
        void models.refresh();
        void gpus.refresh();
        void servers.refresh();
        void datasets.refresh();
        if (toolsPanel.visible()) {
            void tools.refresh();
        }
        panels.refreshAll();
        if (runsTable.visible()) {
            void runsTable.load();
        }
    };

    /**
     * The id of a run, from a row of the list or from a page.
     * @param {unknown} target
     * @returns {string | null}
     */
    const runId = (target) => {
        if (typeof target === 'string') {
            return target;
        }
        if (target !== null && typeof target === 'object' && typeof (/** @type {any} */ (target).id) === 'string') {
            return /** @type {any} */ (target).id;
        }
        return runsTree.selection[0]?.id ?? null;
    };

    /** @param {unknown} error */
    const say = (error) => (error instanceof Error ? error.message : String(error));

    // ------------------------------------------------------------ commands

    /**
     * @param {vscode.Uri} [uri]
     * @param {string} [onMachine] the machine to run it on, when that was chosen already
     */
    const runFile = async (uri, onMachine) => {
        if (!vscode.workspace.isTrusted) {
            void vscode.window.showWarningMessage('Running a file as an experiment is off until you trust this folder.');
            return;
        }
        const target = uri instanceof vscode.Uri ? uri : vscode.window.activeTextEditor?.document.uri;
        if (!target || target.scheme !== 'file' || !target.fsPath.toLowerCase().endsWith('.py')) {
            void vscode.window.showInformationMessage('Open a Python file to run it as an experiment.');
            return;
        }
        const document = vscode.workspace.textDocuments.find((d) => d.uri.toString() === target.toString());
        if (document?.isDirty && !(await document.save())) {
            return;
        }

        const folder = vscode.workspace.getWorkspaceFolder(target);
        const cwd = folder ? folder.uri.fsPath : path.dirname(target.fsPath);
        const script = path.relative(cwd, target.fsPath) || path.basename(target.fsPath);

        // Where: this computer, or one of the machines of the SSH settings.
        // Asked only when there are machines.
        /** @type {string | null} */
        let where = typeof onMachine === 'string' ? onMachine : null;
        if (typeof onMachine !== 'string') {
            if (machines.machines.length === 0) {
                await machines.refresh();
            }
            if (machines.machines.length > 0) {
                const lastWhere = context.workspaceState.get(`where:${target.toString()}`, '');
                /** @type {(vscode.QuickPickItem & {name: string | null})[]} */
                const choices = [
                    { label: '$(device-desktop) This computer', description: 'here', name: null },
                    ...machines.machines.map((machine) => ({ label: `$(vm) ${machine.name}`, description: describeMachine(machine), name: machine.name })),
                ];
                const first = choices.findIndex((choice) => (choice.name ?? '') === lastWhere);
                if (first > 0) {
                    choices.unshift(...choices.splice(first, 1));
                }
                const picked = await vscode.window.showQuickPick(choices, {
                    title: `Run ${script} where?`,
                    placeHolder: 'On this computer, or on a machine of your SSH settings: the folder is copied there and the run is recorded here',
                    ignoreFocusOut: true,
                });
                if (!picked) {
                    return;
                }
                where = picked.name;
                await context.workspaceState.update(`where:${target.toString()}`, where ?? '');
            }
        }
        if (where !== null) {
            // A machine whose host key is not trusted yet is offered that first.
            const known = machines.find(where);
            if (known?.checked?.problemCode === 'unknown-host-key' && !(await trustMachine(where))) {
                return;
            }
        }

        const remembered = `args:${target.toString()}`;
        const typed = await vscode.window.showInputBox({
            title: where ? `Run ${script} on ${where} as an experiment` : `Run ${script} as an experiment`,
            // It stays open when something else takes the focus, as the
            // editor's own pages do right after a folder is trusted.
            ignoreFocusOut: true,
            prompt: 'Arguments for the script. Named ones, such as --lr 0.001, are recorded as the settings of the run. Leave empty for none.',
            placeHolder: '--epochs 10 --lr 0.001',
            value: context.workspaceState.get(remembered, ''),
            validateInput: (value) => {
                try {
                    args.split(value);
                    return null;
                } catch (error) {
                    return say(error);
                }
            },
        });
        if (typed === undefined) {
            return;
        }
        const scriptArgs = args.split(typed);
        // A line with a secret in it is used once and not kept.
        await context.workspaceState.update(remembered, args.holdsSecret(scriptArgs) ? undefined : typed);

        const before = new Set(runs.runs.map((run) => run.id));
        const task = new vscode.Task(
            where ? { type: 'zernel', script, args: scriptArgs, machine: where } : { type: 'zernel', script, args: scriptArgs },
            folder ?? vscode.TaskScope.Workspace,
            where ? `run ${script} on ${where}` : `run ${script}`,
            'zernel',
            new vscode.ProcessExecution(settings().cli, cli.runArgs(where, script, scriptArgs), { cwd }),
            [],
        );
        task.presentationOptions = {
            reveal: vscode.TaskRevealKind.Always,
            panel: vscode.TaskPanelKind.Dedicated,
            clear: true,
            focus: false,
            showReuseMessage: false,
        };
        try {
            await vscode.tasks.executeTask(task);
        } catch (error) {
            void vscode.window.showErrorMessage(`The run could not be started: ${say(error)}`);
            return;
        }
        void showStarted(before);
    };

    /**
     * Finds the run that has just been started and shows it: in the list,
     * and on its page beside the code.
     * @param {Set<string>} before the runs that were there already
     */
    const showStarted = async (before) => {
        for (let attempt = 0; attempt < 12; attempt++) {
            await new Promise((resolve) => setTimeout(resolve, 500));
            await runs.refresh();
            const started = runs.runs.find((run) => !before.has(run.id));
            if (started) {
                if (settings().openOnStart) {
                    panels.open(started.id, { beside: true, preserveFocus: true });
                }
                return;
            }
        }
    };

    /**
     * A run: the one of a row or a page, or one picked from the list when
     * the command was chosen by name.
     * @param {unknown} target
     * @param {string} title what the pick is for
     * @returns {Promise<import('./src/cli').Run | null>}
     */
    const pickRun = async (target, title) => {
        if (runs.readAt === 0) {
            await runs.refresh();
        }
        const given = typeof target === 'string' ? target : target !== null && typeof target === 'object' ? /** @type {any} */ (target).id : null;
        if (typeof given === 'string') {
            const known = runs.find(given);
            if (known) {
                return known;
            }
            // A run that is in the table and not among the newest of the list.
            try {
                return (await cli.showRun(settings().cli, given, 2)).run;
            } catch {
                return null;
            }
        }
        if (runs.runs.length === 0) {
            void vscode.window.showInformationMessage('There are no runs yet.');
            return null;
        }
        const picked = await vscode.window.showQuickPick(
            runs.runs.map((run) => ({ label: run.name, description: format.runDescription(run), detail: run.id, run })),
            { title, placeHolder: 'A run', matchOnDescription: true, matchOnDetail: true },
        );
        return picked?.run ?? null;
    };

    /** After a note or a tag changed: everything that shows runs reads them again. */
    const runsChanged = async () => {
        await runs.refresh();
        panels.refreshAll();
        if (runsTable.visible()) {
            void runsTable.load();
        }
    };

    /** @param {unknown} [target] */
    const noteRun = async (target) => {
        const run = await pickRun(target, 'Write a note on a run');
        if (!run) {
            return;
        }
        const typed = await vscode.window.showInputBox({
            title: `Note on ${run.name}`,
            prompt: 'What you tried, and what you made of it. Leave empty to take the note away.',
            value: (run.note ?? '').replace(/\s+/g, ' '),
            ignoreFocusOut: true,
            validateInput: (value) => (value.length > cli.NOTE_MAX ? `A note is at most ${cli.NOTE_MAX} characters, and this has ${value.length}.` : null),
        });
        if (typed === undefined) {
            return;
        }
        try {
            await cli.setNote(settings().cli, run.id, typed);
        } catch (error) {
            void vscode.window.showErrorMessage(`The note could not be kept: ${say(error)}`);
            return;
        }
        await runsChanged();
    };

    /** @param {unknown} [target] */
    const tagRun = async (target) => {
        const run = await pickRun(target, 'Tag a run');
        if (!run) {
            return;
        }
        const others = [...new Set(runs.runs.flatMap((other) => other.tags))].filter((tag) => !run.tags.includes(tag)).sort();
        const typed = await vscode.window.showInputBox({
            title: `Tag ${run.name}`,
            prompt: `One tag or several, with spaces between.${others.length > 0 ? ` In use on other runs: ${others.slice(0, 12).join(' ')}` : ''}`,
            placeHolder: 'baseline',
            ignoreFocusOut: true,
            validateInput: (value) => {
                const bad = value.split(/\s+/).filter(Boolean).find((tag) => !cli.RUN_TAG.test(tag));
                return bad ? `"${bad}" cannot be a tag. A tag is up to 32 letters, digits, dots, dashes and underscores, and starts with a letter or a digit.` : null;
            },
        });
        const tags = (typed ?? '').split(/\s+/).filter(Boolean);
        if (tags.length === 0) {
            return;
        }
        try {
            await cli.tagRun(settings().cli, run.id, 'tag', tags);
        } catch (error) {
            void vscode.window.showErrorMessage(`The run could not be tagged: ${say(error)}`);
            return;
        }
        await runsChanged();
    };

    /**
     * @param {unknown} [target]
     * @param {unknown} [tag] the tag to take off, when a page named it
     */
    const untagRun = async (target, tag) => {
        const run = await pickRun(target, 'Take a tag off a run');
        if (!run) {
            return;
        }
        if (run.tags.length === 0) {
            void vscode.window.showInformationMessage(`${run.name} has no tags.`);
            return;
        }
        let off = typeof tag === 'string' && run.tags.includes(tag) ? [tag] : null;
        if (!off) {
            const picked = await vscode.window.showQuickPick(run.tags, { title: `Take tags off ${run.name}`, placeHolder: 'The tags to take off', canPickMany: true });
            off = picked ?? [];
        }
        if (off.length === 0) {
            return;
        }
        try {
            await cli.tagRun(settings().cli, run.id, 'untag', off);
        } catch (error) {
            void vscode.window.showErrorMessage(`The tag could not be taken off: ${say(error)}`);
            return;
        }
        await runsChanged();
    };

    /** @param {unknown} target */
    const showRun = (target) => {
        const id = runId(target);
        if (id) {
            panels.open(id);
        }
    };

    /** @param {unknown} target */
    const openLog = async (target) => {
        const id = runId(target);
        if (!id) {
            return;
        }
        try {
            const detail = await cli.showRun(settings().cli, id, 2);
            if (!detail.logPath) {
                void vscode.window.showInformationMessage('This run has no log: nothing it printed was kept.');
                return;
            }
            const document = await vscode.workspace.openTextDocument(vscode.Uri.file(detail.logPath));
            await vscode.window.showTextDocument(document, { preview: true });
        } catch (error) {
            void vscode.window.showErrorMessage(`The log could not be opened: ${say(error)}`);
        }
    };

    /** @param {unknown} target */
    const compareRuns = async (target) => {
        const id = runId(target);
        if (!id) {
            return;
        }
        if (runs.readAt === 0) {
            await runs.refresh();
        }
        const others = runs.runs.filter((run) => run.id !== id);
        if (others.length === 0) {
            void vscode.window.showInformationMessage('There is no other run to compare with yet.');
            return;
        }
        const first = runs.find(id);
        const picked = await vscode.window.showQuickPick(
            others.map((run) => ({
                label: run.name,
                description: format.runDescription(run),
                detail: run.id,
                id: run.id,
            })),
            {
                title: first ? `Compare ${first.name} with` : 'Compare with',
                placeHolder: 'The run to set beside it',
                matchOnDescription: true,
                matchOnDetail: true,
            },
        );
        if (picked) {
            panels.open(id, { other: picked.id });
        }
    };

    /** @param {unknown} target */
    const copyRunId = async (target) => {
        const id = runId(target);
        if (id) {
            await vscode.env.clipboard.writeText(id);
            vscode.window.setStatusBarMessage('Run ID copied', 2500);
        }
    };

    /** @param {unknown} target */
    const deleteRun = async (target) => {
        const id = runId(target);
        if (!id) {
            return;
        }
        const run = runs.find(id);
        if (run?.state === 'running') {
            void vscode.window.showInformationMessage('This run is still going. Stop it in its terminal first.');
            return;
        }
        const answer = await vscode.window.showWarningMessage(
            `Delete the run "${run?.name ?? id}"?`,
            {
                modal: true,
                detail: 'Its record, its log and its metric history are removed from this machine. This cannot be undone. The script and its checkpoints are not touched.',
            },
            'Delete',
        );
        if (answer !== 'Delete') {
            return;
        }
        try {
            await cli.deleteRun(settings().cli, id);
            panels.close(id);
        } catch (error) {
            void vscode.window.showErrorMessage(`The run could not be deleted: ${say(error)}`);
        }
        await runs.refresh();
    };

    /** @param {import('./src/cli').Model} [model] */
    const revealModel = (model) => {
        if (model?.path) {
            void vscode.commands.executeCommand('revealFileInOS', vscode.Uri.file(model.path));
        }
    };

    /** @param {import('./src/cli').Model} [model] */
    const copyModelPath = async (model) => {
        if (model?.path) {
            await vscode.env.clipboard.writeText(model.path);
            vscode.window.setStatusBarMessage('Model path copied', 2500);
        }
    };

    /**
     * A saved model: the one of a row or a page, or one picked from the
     * list when the command was chosen by name.
     * @param {unknown} target
     * @param {string} title what the pick is for
     * @returns {Promise<{model: import('./src/cli').Model, label: string} | null>}
     */
    const pickModel = async (target, title) => {
        if (models.readAt === 0) {
            await models.refresh();
        }
        /** @type {import('./src/cli').Model | null} */
        let model = null;
        const given = /** @type {any} */ (target);
        if (given !== null && typeof given === 'object' && typeof given.name === 'string' && typeof given.tag === 'string') {
            model = models.find(`${given.name}:${given.tag}`);
        }
        if (!model) {
            if (models.models.length === 0) {
                void vscode.window.showInformationMessage('No models are saved yet. Save a Model keeps a checkpoint your training wrote.');
                return null;
            }
            const picked = await vscode.window.showQuickPick(
                models.models.map((m) => ({ label: `${m.name}:${m.tag}`, description: signatureWords(m, models.checked(m)).words, model: m })),
                { title, placeHolder: 'A saved model' },
            );
            model = picked?.model ?? null;
        }
        // Only a name zernel itself would take is ever put on a command line.
        const label = model ? cli.modelLabel(model) : null;
        return model && label ? { model, label } : null;
    };

    /** @param {unknown} [target] */
    const openModel = async (target) => {
        const picked = await pickModel(target, 'Open a saved model');
        if (picked) {
            modelPanels.open(picked.label);
        }
    };

    /**
     * Opens the page of a model, which checks its signature. A page that
     * is open already checks again.
     * @param {unknown} [target]
     */
    const verifyModel = async (target) => {
        const picked = await pickModel(target, 'Check the signature of a model');
        if (!picked) {
            return;
        }
        const wasOpen = modelPanels.entries.has(picked.label);
        modelPanels.open(picked.label);
        if (wasOpen) {
            modelPanels.recheck(picked.label);
        }
    };

    /**
     * Signs a saved model with a key of the user's own, making that key
     * first when there is none and the user agrees.
     * @param {unknown} [target]
     */
    const signModel = async (target) => {
        const picked = await pickModel(target, 'Sign a model');
        if (!picked) {
            return;
        }
        const { model, label } = picked;
        if (models.signing.available === false) {
            void vscode.window.showWarningMessage('This machine cannot sign: its OpenSSL has no ML-DSA. OpenSSL 3.5 or later is needed.');
            return;
        }
        if (model.signature) {
            // Putting a signature in the place of another is not done
            // with one click.
            void vscode.window.showInformationMessage(
                model.signature.ownKey
                    ? `${label} is signed with your key "${model.signature.keyName}" already.`
                    : `${label} is signed by another key. To put your signature in its place: zernel model sign ${label} --replace`,
            );
            modelPanels.open(label);
            return;
        }
        const binary = settings().cli;
        /** @type {string | null} */
        let key = models.signing.keys.includes('default') ? 'default' : (models.signing.keys[0] ?? null);
        if (models.signing.keys.length > 1 && !models.signing.keys.includes('default')) {
            key = (await vscode.window.showQuickPick(models.signing.keys, { title: `Sign ${label}`, placeHolder: 'The key to sign with' })) ?? null;
            if (!key) {
                return;
            }
        }
        if (!key) {
            const go = 'Make a Key and Sign';
            const answer = await vscode.window.showInformationMessage(
                'Signing needs a key of your own.',
                {
                    modal: true,
                    detail:
                        'zernel pqc keygen makes a signing key named "default" (ML-DSA-65). It is a file in ~/.zernel/pqc that only you can read, and it has no passphrase: anyone who gets the file can sign as you. There is no other copy, so back it up.',
                },
                go,
            );
            if (answer !== go) {
                return;
            }
            try {
                await cli.makeKey(binary);
            } catch (error) {
                void vscode.window.showErrorMessage(`The key could not be made: ${say(error)}`);
                return;
            }
            key = 'default';
        }
        const signWith = key;
        modelPanels.setSigning(label, true);
        try {
            await vscode.window.withProgress({ location: vscode.ProgressLocation.Notification, title: `Signing ${label}` }, () =>
                cli.signModel(binary, label, signWith),
            );
        } catch (error) {
            void vscode.window.showErrorMessage(`${label} could not be signed: ${say(error)}`);
            modelPanels.setSigning(label, false);
            await models.refresh();
            return;
        }
        modelPanels.setSigning(label, false);
        await models.refresh();
        const wasOpen = modelPanels.entries.has(label);
        modelPanels.open(label);
        if (wasOpen) {
            modelPanels.recheck(label);
        }
    };

    /** Endings of checkpoint files, left out of the name a model is offered. */
    const CHECKPOINT_ENDING = /\.(pt|pth|ckpt|safetensors|bin|onnx|gguf|keras|h5|pkl|json)$/i;

    /**
     * Keeps a checkpoint as a model with `zernel model save`, which notes
     * the run that wrote it and signs it when the user has a key.
     * @param {vscode.Uri} [uri] a checkpoint chosen in the list of files
     */
    const saveModel = async (uri) => {
        let source = uri instanceof vscode.Uri && uri.scheme === 'file' ? uri : null;
        const steps = source ? 2 : 3;
        if (!source) {
            const kind = await vscode.window.showQuickPick(
                [
                    { label: '$(file) A checkpoint file', description: 'One file, such as model.pt or model.safetensors', folder: false },
                    { label: '$(folder) A checkpoint folder', description: 'A folder with weights and what goes with them', folder: true },
                ],
                { title: `Save a model (1 of ${steps})`, placeHolder: 'What your training wrote', ignoreFocusOut: true },
            );
            if (!kind) {
                return;
            }
            const project = vscode.workspace.workspaceFolders?.[0]?.uri;
            const usual = project ? vscode.Uri.joinPath(project, 'models') : undefined;
            const chosen = await vscode.window.showOpenDialog({
                canSelectFiles: !kind.folder,
                canSelectFolders: kind.folder,
                canSelectMany: false,
                defaultUri: usual && fs.existsSync(usual.fsPath) ? usual : project,
                openLabel: 'Save as a Model',
                title: 'The checkpoint to keep',
            });
            if (!chosen?.[0]) {
                return;
            }
            source = chosen[0];
        }
        const file = source.fsPath;
        const offered =
            path
                .basename(file)
                .replace(CHECKPOINT_ENDING, '')
                .replace(/[^A-Za-z0-9._-]+/g, '-')
                .replace(/^[^A-Za-z0-9]+/, '')
                .slice(0, 100) || 'model';
        const name = await vscode.window.showInputBox({
            title: `Save a model (${steps - 1} of ${steps})`,
            prompt: `A name for the model kept from ${tilde(file)}.`,
            value: offered,
            ignoreFocusOut: true,
            validateInput: (value) => (cli.MODEL_NAME.test(value) && !value.includes('..') ? null : 'Letters, digits, dots, dashes and underscores, starting with a letter or a digit.'),
        });
        if (!name) {
            return;
        }
        if (models.readAt === 0) {
            await models.refresh();
        }
        const taken = new Set(models.models.filter((m) => m.name === name).map((m) => m.tag));
        let next = taken.size + 1;
        while (taken.has(`v${next}`)) {
            next += 1;
        }
        const tag = await vscode.window.showInputBox({
            title: `Save a model (${steps} of ${steps})`,
            prompt: `A tag, to tell this version of ${name} from others.`,
            value: `v${next}`,
            ignoreFocusOut: true,
            validateInput: (value) => {
                if (!cli.MODEL_TAG.test(value) || value.includes('..')) {
                    return 'Letters, digits, dots, dashes and underscores, starting with a letter or a digit.';
                }
                return taken.has(value)
                    ? { message: `${name}:${value} is there already. Saving puts this checkpoint in its place.`, severity: vscode.InputBoxValidationSeverity.Warning }
                    : null;
            },
        });
        if (!tag) {
            return;
        }
        const label = `${name}:${tag}`;
        if (taken.has(tag)) {
            const replace = 'Replace It';
            const answer = await vscode.window.showWarningMessage(
                `Replace ${label}?`,
                { modal: true, detail: 'The files kept under this name and tag are removed, with their signature, and this checkpoint takes their place.' },
                replace,
            );
            if (answer !== replace) {
                return;
            }
        }
        // In the folder of the project, so that its commit is the one noted.
        const folder = vscode.workspace.getWorkspaceFolder(source);
        const cwd = folder ? folder.uri.fsPath : path.dirname(file);
        let said = '';
        try {
            said = await vscode.window.withProgress({ location: vscode.ProgressLocation.Notification, title: `Saving ${label}` }, () =>
                cli.saveModel(settings().cli, cwd, file, name, tag),
            );
        } catch (error) {
            void vscode.window.showErrorMessage(`The model could not be saved: ${say(error)}`);
            return;
        }
        output.info(`zernel model save ${label}:\n${said.trimEnd()}`);
        await models.refresh();
        const wasOpen = modelPanels.entries.has(label);
        modelPanels.open(label);
        if (wasOpen) {
            modelPanels.recheck(label);
        }
    };

    const doctor = async () => {
        const task = new vscode.Task(
            { type: 'zernel', script: 'doctor' },
            vscode.TaskScope.Workspace,
            'doctor',
            'zernel',
            new vscode.ProcessExecution(settings().cli, ['doctor']),
            [],
        );
        task.presentationOptions = { reveal: vscode.TaskRevealKind.Always, panel: vscode.TaskPanelKind.Dedicated, clear: true };
        try {
            await vscode.tasks.executeTask(task);
        } catch (error) {
            void vscode.window.showErrorMessage(`zernel doctor could not be started: ${say(error)}`);
        }
    };

    /**
     * Installs extensions from the registry this editor is set up with,
     * after saying what and from where. Nothing is installed unasked.
     * @param {string[]} ids
     * @param {string} what
     * @param {string} detail
     */
    const install = async (ids, what, detail) => {
        const missing = ids.filter((id) => !vscode.extensions.getExtension(id));
        if (missing.length === 0) {
            void vscode.window.showInformationMessage(`${what} is already installed.`);
            return false;
        }
        const answer = await vscode.window.showInformationMessage(
            `Install ${what}?`,
            { modal: true, detail: `${detail}\n\nTo be installed from the extension registry of this editor: ${missing.join(', ')}. This needs a network connection.` },
            'Install',
        );
        if (answer !== 'Install') {
            return false;
        }
        try {
            await vscode.window.withProgress(
                { location: vscode.ProgressLocation.Notification, title: `Installing ${what}` },
                async () => {
                    for (const id of missing) {
                        await vscode.commands.executeCommand('workbench.extensions.installExtension', id);
                    }
                },
            );
            return true;
        } catch (error) {
            output.error(`Installing ${missing.join(', ')} failed: ${say(error)}`);
            void vscode.window.showErrorMessage(`${what} could not be installed: ${say(error)}`);
            return false;
        }
    };

    const setupPython = () =>
        install(
            PYTHON_EXTENSIONS,
            'Python and notebook support',
            'These are the Python and Jupyter extensions, published by Microsoft under the MIT licence. They are separate from Zernel ML Studio.',
        );

    const setupAssistant = async () => {
        const installed = await install(
            [ASSISTANT_EXTENSION],
            'the Continue assistant',
            'Continue is an open-source assistant (Apache-2.0), separate from Zernel ML Studio. It has no model of its own: you point it at models running on this machine, for example with Ollama, or at a service you have an account with. With local models your code stays on this machine.',
        );
        if (installed) {
            void vscode.window.showInformationMessage(
                'Continue is installed. It needs a model before it can answer. To run models on this machine: zernel install ollama',
            );
        }
    };

    // ------------------------------------------------- conversations

    /**
     * Opens a conversation: with the model of a row of the list, or with
     * one picked from every server that answers.
     * @param {unknown} [row]
     */
    const openChat = async (row) => {
        const picked = /** @type {any} */ (row);
        if (picked?.kind === 'model' && picked.server?.endpoint && typeof picked.model === 'string') {
            chats.start(picked.server.endpoint, picked.model);
            return;
        }
        const answering = await servers.answering();
        const choices = answering.flatMap(({ endpoint, models: offered }) =>
            offered.map((model) => ({ label: model, description: endpoint.name, detail: chat.destination(endpoint), endpoint, model })),
        );
        if (choices.length === 0) {
            const answer = await vscode.window.showInformationMessage(
                'No model server is answering.',
                {
                    modal: true,
                    detail: 'ML Studio looks on this machine for Ollama, vLLM, llama.cpp and LM Studio. Start one of them, or add the address of a server that runs somewhere else.',
                },
                'Add a Model Server',
            );
            if (answer) {
                await addServer();
            }
            return;
        }
        const choice = await vscode.window.showQuickPick(choices, {
            title: 'Talk to a model',
            placeHolder: 'A model',
            matchOnDescription: true,
        });
        if (choice) {
            chats.start(choice.endpoint, choice.model);
        }
    };

    /**
     * Opens a conversation about a run, with the model looking at it
     * through zernel's tools. The question is written in the box, not
     * sent: what is asked stays the user's to choose.
     * @param {unknown} [target] a row of the list, or the id of a run
     */
    const askAboutRun = async (target) => {
        const run = await pickRun(target, 'Ask a model about a run');
        if (!run) {
            return;
        }
        const answering = await servers.answering();
        // Models on this machine first: with them nothing leaves it.
        const choices = answering
            .flatMap(({ endpoint, models: offered }) =>
                offered.map((model) => ({ label: model, description: endpoint.name, detail: chat.destination(endpoint), endpoint, model })),
            )
            .sort((a, b) => Number(chat.place(b.endpoint.url).local) - Number(chat.place(a.endpoint.url).local));
        if (choices.length === 0) {
            const answer = await vscode.window.showInformationMessage(
                'No model server is answering.',
                {
                    modal: true,
                    detail: "A model looks at the run through zernel's tools. Start a model server on this machine, for example Ollama, or add the address of one that runs somewhere else.",
                },
                'Install Ollama on This Machine',
                'Add a Model Server',
            );
            if (answer === 'Install Ollama on This Machine') {
                await vscode.commands.executeCommand('zernel.tools.installOllama');
            } else if (answer === 'Add a Model Server') {
                await addServer();
            }
            return;
        }
        const choice =
            choices.length === 1
                ? choices[0]
                : await vscode.window.showQuickPick(choices, {
                      title: `Ask which model about ${run.name} (${shortRun(run.id)})?`,
                      placeHolder: 'A model. One that takes tools: most recent ones do',
                      matchOnDescription: true,
                  });
        if (choice) {
            chats.start(choice.endpoint, choice.model, {
                draft: `Look at run ${run.id} and tell me how it went, and whether anything in it looks wrong.`,
            });
        }
    };

    const addServer = async () => {
        const url = await vscode.window.showInputBox({
            title: 'Add a model server (1 of 2)',
            prompt: 'The address its API is under. For most servers it ends in /v1.',
            placeHolder: 'http://192.168.1.20:8000/v1',
            ignoreFocusOut: true,
            validateInput: (value) => {
                try {
                    chat.place(value);
                    return null;
                } catch (error) {
                    return say(error);
                }
            },
        });
        if (url === undefined) {
            return;
        }
        const at = chat.place(url);
        const name = await vscode.window.showInputBox({
            title: 'Add a model server (2 of 2)',
            prompt: 'What to call it in the list.',
            value: at.host,
            ignoreFocusOut: true,
        });
        if (name === undefined) {
            return;
        }
        const endpoint = { name: name.trim() || at.host, url: at.base };
        const list = addedServers().filter((entry) => chat.place(entry.url).base !== at.base);
        await vscode.workspace.getConfiguration('zernel').update('chat.servers', [...list, endpoint], vscode.ConfigurationTarget.Global);
        if (!at.local) {
            const answer = await vscode.window.showInformationMessage(
                `Does ${at.host} need a key?`,
                { modal: true, detail: chat.destination(endpoint) },
                'Enter a Key',
            );
            if (answer) {
                await setKey(endpoint);
            }
        }
        await servers.refresh();
    };

    /** @param {unknown} [target] a row of the list, or a server */
    const serverOf = async (target) => {
        const row = /** @type {any} */ (target);
        if (row?.server?.endpoint) {
            return /** @type {import('./src/chat').Endpoint} */ (row.server.endpoint);
        }
        if (typeof row?.url === 'string') {
            return /** @type {import('./src/chat').Endpoint} */ (row);
        }
        const added = addedServers();
        if (added.length === 0) {
            void vscode.window.showInformationMessage('No model server has been added yet.');
            return null;
        }
        const picked = await vscode.window.showQuickPick(
            added.map((endpoint) => ({ label: endpoint.name, description: endpoint.url, endpoint })),
            { title: 'Which model server?' },
        );
        return picked ? picked.endpoint : null;
    };

    /** @param {unknown} [target] */
    const setKey = async (target) => {
        const endpoint = await serverOf(target);
        if (!endpoint) {
            return;
        }
        const at = chat.place(endpoint.url);
        const key = await vscode.window.showInputBox({
            title: `Key for ${endpoint.name}`,
            prompt: `Kept with the secrets of this editor, and sent only to ${at.origin}. Leave empty to remove the key.`,
            password: true,
            ignoreFocusOut: true,
        });
        if (key === undefined) {
            return;
        }
        if (key.trim() === '') {
            await context.secrets.delete(KEY_PREFIX + at.origin);
        } else {
            await context.secrets.store(KEY_PREFIX + at.origin, key.trim());
        }
        await servers.refresh();
    };

    /** @param {unknown} [target] */
    const removeServer = async (target) => {
        const endpoint = await serverOf(target);
        if (!endpoint) {
            return;
        }
        const at = chat.place(endpoint.url);
        const list = addedServers().filter((entry) => chat.place(entry.url).base !== at.base);
        await vscode.workspace.getConfiguration('zernel').update('chat.servers', list, vscode.ConfigurationTarget.Global);
        // Its key goes with it, unless another server at the same address is kept.
        if (!list.some((entry) => chat.place(entry.url).origin === at.origin)) {
            await context.secrets.delete(KEY_PREFIX + at.origin);
        }
        await servers.refresh();
    };

    // --------------------------------------------- fetching models

    /**
     * Has the Ollama on this machine fetch a model, and shows how far it is.
     * @param {unknown} [target] the row of a server, or nothing
     */
    const pullModel = async (target) => {
        const row = /** @type {any} */ (target);
        if (!row?.server) {
            await servers.refresh();
        }
        /** @type {import('./src/serversView').Server | null} */
        const server = row?.server?.ollama ? row.server : servers.localOllama();
        const origin = server ? ollama.localOrigin(server.endpoint.url) : null;
        if (!server || !origin) {
            const answer = await vscode.window.showInformationMessage(
                'Fetching a model needs Ollama on this machine.',
                { modal: true, detail: 'No Ollama is answering here. ML Studio can install it for you alone, without administrator rights: it downloads about 1.5 GB.' },
                'Install Ollama',
            );
            if (answer) {
                await installTool('ollama');
            }
            return;
        }
        const model = await vscode.window.showInputBox({
            title: 'Fetch a model for Ollama',
            prompt: 'The name of a model in the Ollama library, with its size after a colon where it comes in several. The library is at ollama.com/library.',
            placeHolder: 'smollm2:135m',
            ignoreFocusOut: true,
            validateInput: (value) => (value === '' || ollama.MODEL_NAME.test(value.trim()) ? null : 'A model name looks like smollm2:135m'),
        });
        const name = model?.trim();
        if (!name) {
            return;
        }
        try {
            await vscode.window.withProgress(
                { location: vscode.ProgressLocation.Notification, title: `Fetching ${name}`, cancellable: true },
                async (progress, token) => {
                    const stop = new AbortController();
                    token.onCancellationRequested(() => stop.abort());
                    let shown = 0;
                    await ollama.pull(origin, name, {
                        signal: stop.signal,
                        onProgress: (at) => {
                            if (at.fraction === null) {
                                progress.report({ message: at.status });
                                return;
                            }
                            const percent = Math.floor(at.fraction * 100);
                            progress.report({ increment: percent - shown, message: `${percent}% of ${ollama.size(at.totalBytes)}` });
                            shown = percent;
                        },
                    });
                },
            );
        } catch (error) {
            if (!(error instanceof ollama.OllamaError && error.kind === 'stopped')) {
                void vscode.window.showErrorMessage(say(error));
            }
            await servers.refresh();
            return;
        }
        await servers.refresh();
        const answer = await vscode.window.showInformationMessage(`${name} is ready.`, 'Talk to It');
        if (answer) {
            chats.start(server.endpoint, name);
        }
    };

    /** @param {unknown} [target] the row of a model of the Ollama on this machine */
    const removeModel = async (target) => {
        const row = /** @type {any} */ (target);
        const origin = row?.kind === 'model' && row.server?.ollama ? ollama.localOrigin(row.server.endpoint.url) : null;
        if (!origin || typeof row.model !== 'string') {
            return;
        }
        const answer = await vscode.window.showWarningMessage(
            `Remove ${row.model} from Ollama?`,
            { modal: true, detail: 'The model is deleted from this machine. It can be fetched again.' },
            'Remove',
        );
        if (answer !== 'Remove') {
            return;
        }
        try {
            await ollama.remove(origin, row.model);
        } catch (error) {
            void vscode.window.showErrorMessage(say(error));
        }
        await servers.refresh();
    };

    // ------------------------------------------------------ ML tools

    /**
     * Runs `zernel install` in a tab of the terminal panel, one at a time.
     * @param {string} name
     * @param {string[]} extra further arguments
     * @returns {Promise<number | null>} the exit code, or null when it did not run to an end
     */
    const zernelInstall = async (name, extra) => {
        if (tools.busy !== null) {
            void vscode.window.showInformationMessage(`${tools.busy} is still being worked on. Wait for it to finish, then try again.`);
            return null;
        }
        tools.setBusy(name);
        let code = null;
        try {
            code = await runInPanel(`zernel install ${[...extra, name].join(' ')}`, settings().cli, ['install', ...extra, name]);
        } finally {
            tools.setBusy(null);
        }
        await tools.refresh();
        // A new environment is made the interpreter without waiting for the next look.
        mlEnvironment.lookedAt = 0;
        void chooseMlEnvironment();
        return code;
    };

    /**
     * Installs a tool for the user: the one of a row, the one named, or
     * one picked from those that are not installed.
     * @param {unknown} [target]
     */
    const installTool = async (target) => {
        if (tools.found === null) {
            await tools.refresh();
        }
        let name = typeof target === 'string' ? target : typeof (/** @type {any} */ (target)?.name) === 'string' ? /** @type {any} */ (target).name : null;
        if (!name) {
            const missing = (tools.found?.tools ?? []).filter((tool) => !tool.installed);
            if (missing.length === 0) {
                void vscode.window.showInformationMessage(tools.found ? 'Every ML tool of the list is installed.' : 'The ML tools could not be listed. Is zernel on this machine?');
                return;
            }
            const picked = await vscode.window.showQuickPick(
                missing.map((tool) => ({ label: tool.name, description: cli.toolState(tool, tools.found?.nvidiaGpu ?? 'none'), detail: tool.summary })),
                { title: 'Install an ML tool', placeHolder: 'A tool to install for you alone', matchOnDetail: true },
            );
            if (!picked) {
                return;
            }
            name = picked.label;
        }
        const tool = tools.find(name);
        if (!tool) {
            void vscode.window.showInformationMessage(`${name} is not a tool zernel install knows on this machine.`);
            return;
        }
        if (tool.installed && tool.running !== false) {
            void vscode.window.showInformationMessage(`${tool.name} is already installed.`);
            return;
        }
        /** @type {string[]} */
        const extra = [];
        if (tool.needsNvidiaGpu && tools.found?.nvidiaGpu !== 'working') {
            const answer = await vscode.window.showWarningMessage(
                `${tool.name} is of use only with an NVIDIA GPU, and none was found on this machine.`,
                { modal: true, detail: 'It can be installed all the same. It is a large download.' },
                'Install Anyway',
            );
            if (answer !== 'Install Anyway') {
                return;
            }
            extra.push('--build', 'cuda');
        }
        const code = await zernelInstall(tool.name, extra);
        if (code === null) {
            return;
        }
        if (code !== 0) {
            void vscode.window.showErrorMessage(`${tool.name} was not installed. The terminal says why.`);
            return;
        }
        if (tool.kind === 'server') {
            await servers.refresh();
            const local = servers.localOllama();
            if (local && local.models.length === 0) {
                const answer = await vscode.window.showInformationMessage(`${tool.name} is running on this machine. It has no models yet.`, 'Fetch a Model');
                if (answer) {
                    await pullModel({ kind: 'server', server: local });
                }
            }
            return;
        }
        vscode.window.setStatusBarMessage(`$(check) ${tool.name} is installed`, 6000);
    };

    /** @param {unknown} [target] the row of an installed tool */
    const removeTool = async (target) => {
        const name = typeof (/** @type {any} */ (target)?.name) === 'string' ? /** @type {any} */ (target).name : null;
        const tool = name ? tools.find(name) : null;
        if (!tool) {
            return;
        }
        const detail =
            tool.kind === 'server'
                ? 'Its service is stopped and the program removed. Models it fetched stay on this machine.'
                : 'It is taken out of your ML environment. Packages it brought along stay.';
        const answer = await vscode.window.showWarningMessage(`Remove ${tool.name}?`, { modal: true, detail }, 'Remove');
        if (answer !== 'Remove') {
            return;
        }
        const code = await zernelInstall(tool.name, ['--remove']);
        if (code !== null && code !== 0) {
            void vscode.window.showErrorMessage(`${tool.name} was not removed. The terminal says why.`);
        }
        if (tool.kind === 'server') {
            await servers.refresh();
        }
    };

    // --------------------------------------------------- new project

    /** Where "a project was just made here" is kept until its window opens. */
    const NEW_PROJECT = 'zernel.newProject';
    const PROJECTS_FOLDER = 'zernel.projectsFolder';

    /**
     * Makes a project folder with `zernel init` and opens it. The editor
     * then asks whether the folder is trusted: that question is the
     * editor's own and cannot be answered for the user.
     */
    const newProject = async () => {
        const typed = await vscode.window.showInputBox({
            title: 'New ML project (1 of 2)',
            prompt: 'A name for the project. It becomes a folder with a training script that runs as it is.',
            placeHolder: 'my-experiment',
            ignoreFocusOut: true,
            validateInput: (value) =>
                value === '' || cli.PROJECT_NAME.test(value) ? null : 'Letters, digits, dots, dashes and underscores, starting with a letter or a digit.',
        });
        if (!typed) {
            return;
        }
        const usual = context.globalState.get(PROJECTS_FOLDER, path.join(os.homedir(), 'zernel-projects'));
        const place = await vscode.window.showQuickPick(
            [
                { label: `$(folder) ${tilde(usual)}`, description: 'The folder for your projects', parent: /** @type {string | null} */ (usual) },
                { label: '$(folder-opened) Choose another folder', description: '', parent: null },
            ],
            { title: 'New ML project (2 of 2)', placeHolder: `Where the folder ${typed} goes`, ignoreFocusOut: true },
        );
        if (!place) {
            return;
        }
        let parent = place.parent;
        if (!parent) {
            const chosen = await vscode.window.showOpenDialog({ canSelectFolders: true, canSelectFiles: false, canSelectMany: false, openLabel: 'Put the Project Here' });
            if (!chosen?.[0]) {
                return;
            }
            parent = chosen[0].fsPath;
        }
        const project = path.join(parent, typed);
        if (fs.existsSync(project)) {
            void vscode.window.showErrorMessage(`${tilde(project)} is already there. Choose another name.`);
            return;
        }
        try {
            await fs.promises.mkdir(parent, { recursive: true });
            await cli.initProject(settings().cli, parent, typed);
        } catch (error) {
            void vscode.window.showErrorMessage(`The project could not be made: ${say(error)}`);
            return;
        }
        await context.globalState.update(PROJECTS_FOLDER, parent);
        await context.globalState.update(NEW_PROJECT, { path: project, at: Date.now() });
        await vscode.commands.executeCommand('vscode.openFolder', vscode.Uri.file(project), { forceNewWindow: false });
    };

    /**
     * In the window of a project that was just made: opens its training
     * script and, once the folder is trusted, asks for the arguments to run
     * it with. That question stays until it is answered or dismissed. A
     * notice would be gone after a few seconds, and the guide of the editor
     * may have come back in front of the script by then.
     */
    const greetNewProject = async () => {
        /** @type {{path?: string, at?: number} | undefined} */
        const made = context.globalState.get(NEW_PROJECT);
        const folder = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
        if (!made?.path || !folder || !pyenv.samePath(made.path, folder)) {
            return;
        }
        await context.globalState.update(NEW_PROJECT, undefined);
        if (Date.now() - (made.at ?? 0) > 10 * 60 * 1000) {
            return;
        }
        const script = vscode.Uri.file(path.join(folder, 'train.py'));
        try {
            await vscode.window.showTextDocument(script, { preview: false });
        } catch {
            return;
        }
        const offer = async () => {
            try {
                await vscode.window.showTextDocument(script, { preview: false });
            } catch {
                return;
            }
            await runFile(script);
        };
        if (vscode.workspace.isTrusted) {
            void offer();
            return;
        }
        const once = vscode.workspace.onDidGrantWorkspaceTrust(() => {
            once.dispose();
            void offer();
        });
        context.subscriptions.push(once);
        void askForTrust(path.basename(folder));
    };

    /**
     * Asks the user to trust a folder ML Studio has just made for them.
     *
     * The editor opens a folder it has not seen before in Restricted Mode,
     * and on its own shows no more than a thin bar at the top. The answer
     * is the user's to give, so it is asked for here, once, in plain
     * words. The editor's own question is used where this editor lets an
     * extension that comes with it ask (an API that is still a proposal).
     * Where it does not, a notice leads to the editor's trust page.
     * @param {string} name
     */
    const askForTrust = async (name) => {
        /** @type {any} */
        const workspace = vscode.workspace;
        if (typeof workspace.requestWorkspaceTrust === 'function') {
            try {
                await workspace.requestWorkspaceTrust({
                    message: `ML Studio made the folder "${name}" for you a moment ago. Trusting it lets its training script run.`,
                });
                return;
            } catch {
                // Not allowed here: asked the other way, below.
            }
        }
        if (vscode.workspace.isTrusted) {
            return;
        }
        const answer = await vscode.window.showInformationMessage(
            `${name} is open in Restricted Mode, like every folder the editor has not seen before. Trust it to run its script.`,
            'Trust This Folder',
        );
        if (answer) {
            await vscode.commands.executeCommand('workbench.trust.manage');
        }
    };

    // ------------------------------------------------------ datasets

    /** @param {unknown} [target] a file from a list or a menu */
    const openDataset = async (target) => {
        let uri = target instanceof vscode.Uri ? target : /** @type {any} */ (target)?.uri instanceof vscode.Uri ? /** @type {any} */ (target).uri : undefined;
        uri ??= vscode.window.activeTextEditor?.document.uri;
        if (!uri || uri.scheme !== 'file' || !isDataFile(uri.fsPath)) {
            const picked = await vscode.window.showOpenDialog({
                title: 'Summarise a dataset',
                openLabel: 'Summarise',
                canSelectMany: false,
                filters: { 'Data files': DATA_EXTENSIONS },
            });
            uri = picked?.[0];
        }
        if (uri) {
            datasetPanels.open(uri.fsPath);
        }
    };

    // ------------------------------------------------------------ machines

    /**
     * The machine a command was given: a row of the list, a name, or the
     * one selected.
     * @param {unknown} target
     * @returns {string | null}
     */
    const machineName = (target) => {
        if (typeof target === 'string') {
            return target;
        }
        if (target !== null && typeof target === 'object' && typeof (/** @type {any} */ (target).name) === 'string') {
            return /** @type {any} */ (target).name;
        }
        return machinesTree.selection[0]?.name ?? null;
    };

    /**
     * Shows the host key a machine offers and trusts it on a yes. The person
     * is asked to check the fingerprint with whoever runs the machine:
     * nothing here can tell a real key from one shown by someone in between.
     * @param {string} name
     * @returns {Promise<boolean>} true when the key is trusted
     */
    const trustMachine = async (name) => {
        let key;
        try {
            key = await vscode.window.withProgress(
                { location: vscode.ProgressLocation.Notification, title: `Asking ${name} for its host key` },
                () => cli.readHostKey(settings().cli, name),
            );
        } catch (error) {
            void vscode.window.showErrorMessage(`The host key of ${name} could not be read: ${say(error)}`);
            return false;
        }
        if (key.known) {
            void vscode.window.showWarningMessage(
                `ssh knows a host key for ${name} already, and it is not the one ${name} shows now. Ask whoever runs the machine why. If the change is expected, remove the old key in a terminal with ssh-keygen -R, then trust the new one.`,
                { modal: true },
            );
            return false;
        }
        const kind = key.kind ? key.kind.toLowerCase() : 'ed25519';
        const yes = 'Trust This Key';
        const answer = await vscode.window.showWarningMessage(
            `Trust the host key of ${name}?`,
            {
                modal: true,
                detail: `${key.address} shows this ${key.kind || ''} host key:\n\n${key.fingerprint}\n\nCheck it with whoever runs the machine before you trust it. On the machine, ssh-keygen -l -f /etc/ssh/ssh_host_${kind}_key.pub shows it. Once trusted, ML Studio connects to ${name} only while it shows this key.`,
            },
            yes,
        );
        if (answer !== yes) {
            return false;
        }
        try {
            await cli.trustHostKey(settings().cli, name, key.fingerprint);
        } catch (error) {
            void vscode.window.showErrorMessage(`The key was not trusted: ${say(error)}`);
            return false;
        }
        await checkMachine(name, { quiet: true });
        return true;
    };

    /**
     * Logs in to a machine, looks at it, and says what was found.
     * @param {string} name
     * @param {{quiet?: boolean}} [options] quiet: say only what is wrong
     */
    const checkMachine = async (name, options = {}) => {
        let machine;
        try {
            machine = await machines.check(name);
        } catch (error) {
            void vscode.window.showErrorMessage(`${name} could not be checked: ${say(error)}`);
            return;
        }
        const checked = machine.checked;
        // What the person asked to know is answered in a dialog: a notice
        // with a button goes away after a few seconds and is easily missed.
        if (checked?.problemCode === 'unknown-host-key') {
            // The dialog of trustMachine shows the key and says why.
            await trustMachine(name);
            return;
        }
        if (!checked || !checked.reachable || checked.problem) {
            void vscode.window.showWarningMessage(`${name} cannot be used now.`, { modal: true, detail: checked?.problem ?? 'The check gave no reason.' });
            return;
        }
        if (checked.pythonMissing) {
            const set = 'Set the Python…';
            const answer = await vscode.window.showWarningMessage(
                `${machine.python} was not found on ${name}.`,
                { modal: true, detail: 'Runs on a machine start with the Python set for it. Set a command or a path that is there, such as ~/venvs/train/bin/python.' },
                set,
            );
            if (answer === set) {
                await setMachinePython(name);
            }
            return;
        }
        if (!options.quiet) {
            void vscode.window.showInformationMessage(`${name} can be used. ${describeMachine(machine)}.`);
        }
    };

    /** @param {string} name */
    const setMachinePython = async (name) => {
        const known = machines.find(name);
        const python = await vscode.window.showInputBox({
            title: `The Python that runs on ${name} start with`,
            prompt: 'A command such as python3, or a path there such as ~/venvs/train/bin/python or /opt/conda/envs/train/bin/python.',
            value: known?.python ?? 'python3',
            ignoreFocusOut: true,
            validateInput: (value) => (/^[A-Za-z0-9_.~/+][A-Za-z0-9_.~/+-]{0,255}$/.test(value.trim()) ? null : 'A command name or a path, without spaces.'),
        });
        if (python === undefined) {
            return;
        }
        try {
            await cli.setMachinePython(settings().cli, name, python.trim());
        } catch (error) {
            void vscode.window.showErrorMessage(say(error));
            return;
        }
        await checkMachine(name);
    };

    const addMachine = async () => {
        const name = await vscode.window.showInputBox({
            title: 'Add a machine (1 of 4): a name',
            prompt: 'What to call it here, such as gpu-box. It is added to your SSH settings under this name.',
            ignoreFocusOut: true,
            validateInput: (value) => (cli.MACHINE_NAME.test(value.trim()) && !value.trim().startsWith('.') && !value.trim().startsWith('-') ? null : 'Letters, digits, dots, dashes and underscores.'),
        });
        if (!name) {
            return;
        }
        const host = await vscode.window.showInputBox({
            title: 'Add a machine (2 of 4): where it is',
            prompt: 'Its host name or address, such as gpu.example.org or 10.0.0.5.',
            ignoreFocusOut: true,
            validateInput: (value) => cli.machineProblem({ name: name.trim(), host: value.trim() }),
        });
        if (!host) {
            return;
        }
        const user = await vscode.window.showInputBox({
            title: 'Add a machine (3 of 4): the user',
            prompt: 'The user to log in as there.',
            value: os.userInfo().username,
            ignoreFocusOut: true,
            validateInput: (value) => cli.machineProblem({ name: name.trim(), host: host.trim(), user: value.trim() }),
        });
        if (user === undefined) {
            return;
        }
        const port = await vscode.window.showInputBox({
            title: 'Add a machine (4 of 4): the port',
            prompt: 'The port of its SSH server.',
            value: '22',
            ignoreFocusOut: true,
            validateInput: (value) => cli.machineProblem({ name: name.trim(), host: host.trim(), port: Number(value.trim()) }),
        });
        if (port === undefined) {
            return;
        }
        const machine = { name: name.trim(), host: host.trim(), user: user.trim() || undefined, port: Number(port.trim()) === 22 ? undefined : Number(port.trim()) };
        try {
            await cli.addMachine(settings().cli, machine);
        } catch (error) {
            void vscode.window.showErrorMessage(`${machine.name} was not added: ${say(error)}`);
            return;
        }
        await machines.refresh();
        await checkMachine(machine.name);
    };

    /**
     * Runs zernel in a tab of the terminal panel, then reads the runs again.
     * @param {string} title
     * @param {string[]} zernelArgs
     */
    const zernelInPanel = async (title, zernelArgs) => {
        await runInPanel(title, settings().cli, zernelArgs, { cwd: os.homedir() });
        await runs.refresh();
        panels.refreshAll();
    };

    context.subscriptions.push(
        machinesTree,
        vscode.commands.registerCommand('zernel.machines.refresh', () => machines.refresh()),
        vscode.commands.registerCommand('zernel.machines.add', addMachine),
        vscode.commands.registerCommand('zernel.machines.check', (target) => {
            const name = machineName(target);
            return name ? checkMachine(name) : undefined;
        }),
        vscode.commands.registerCommand('zernel.machines.trust', (target) => {
            const name = machineName(target);
            return name ? trustMachine(name) : undefined;
        }),
        vscode.commands.registerCommand('zernel.machines.setPython', (target) => {
            const name = machineName(target);
            return name ? setMachinePython(name) : undefined;
        }),
        vscode.commands.registerCommand('zernel.machines.run', (target) => {
            const name = machineName(target);
            return name ? runFile(undefined, name) : undefined;
        }),
        vscode.commands.registerCommand('zernel.machines.terminal', (target) => {
            const name = machineName(target);
            if (!name || !cli.MACHINE_NAME.test(name)) {
                return;
            }
            // The user's own ssh, in a terminal: it asks there what it asks.
            const terminal = vscode.window.createTerminal({ name: `ssh ${name}`, shellPath: 'ssh', shellArgs: ['--', name] });
            terminal.show();
        }),
        vscode.commands.registerCommand('zernel.machines.editConfig', async () => {
            const file = path.join(os.homedir(), '.ssh', 'config');
            if (!fs.existsSync(file)) {
                void vscode.window.showInformationMessage('There are no SSH settings yet. Add a Machine makes them.');
                return;
            }
            await vscode.window.showTextDocument(vscode.Uri.file(file));
        }),
        vscode.commands.registerCommand('zernel.runs.follow', (target) => {
            const id = runId(target);
            if (id && /^exp-[A-Za-z0-9-]{1,60}$/.test(id)) {
                return zernelInPanel(`follow ${id}`, ['run', '--attach', id]);
            }
            return undefined;
        }),
        vscode.commands.registerCommand('zernel.runs.fetch', (target, file) => {
            const id = runId(target);
            if (!id || typeof file !== 'string') {
                return undefined;
            }
            let fetchArgs;
            try {
                fetchArgs = cli.fetchArgs(id, file);
            } catch (error) {
                void vscode.window.showErrorMessage(say(error));
                return undefined;
            }
            return zernelInPanel(`fetch ${file}`, fetchArgs);
        }),
    );

    context.subscriptions.push(
        output,
        runsTree,
        modelsTree,
        gpusTree,
        gpus,
        serversTree,
        datasetsTree,
        dataWatcher,
        vscode.commands.registerCommand('zernel.tools.open', () => toolsPanel.open()),
        vscode.window.registerWebviewPanelSerializer(TOOLS_VIEW_TYPE, {
            /** @param {vscode.WebviewPanel} panel */
            async deserializeWebviewPanel(panel) {
                toolsPanel.adopt(panel);
            },
        }),
        vscode.commands.registerCommand('zernel.tools.install', installTool),
        vscode.commands.registerCommand('zernel.tools.installOllama', () => installTool('ollama')),
        vscode.commands.registerCommand('zernel.tools.remove', removeTool),
        vscode.commands.registerCommand('zernel.servers.pullModel', pullModel),
        vscode.commands.registerCommand('zernel.servers.removeModel', removeModel),
        vscode.commands.registerCommand('zernel.newProject', newProject),
        vscode.commands.registerCommand('zernel.chat.open', openChat),
        vscode.commands.registerCommand('zernel.chat.askAboutRun', askAboutRun),
        toolServer,
        toolbar,
        vscode.commands.registerCommand('zernel.chat.addServer', addServer),
        vscode.commands.registerCommand('zernel.chat.removeServer', removeServer),
        vscode.commands.registerCommand('zernel.chat.setKey', setKey),
        vscode.commands.registerCommand('zernel.dataset.open', openDataset),
        serversTree.onDidChangeVisibility((event) => event.visible && void servers.refresh()),
        datasetsTree.onDidChangeVisibility((event) => event.visible && void datasets.refresh()),
        vscode.workspace.onDidChangeWorkspaceFolders(() => {
            void datasets.refresh();
            // The folders the tools may read data in changed: the server
            // starts again with them when next wanted.
            toolServer.stop();
        }),
        // A .parquet file opens in its page: the editor can show nothing of it.
        vscode.window.registerCustomEditorProvider(PARQUET_EDITOR, datasetPanels.parquetEditor(), {
            supportsMultipleEditorsPerDocument: true,
        }),
        vscode.window.registerWebviewPanelSerializer(DATASET_VIEW_TYPE, {
            /**
             * @param {vscode.WebviewPanel} panel
             * @param {any} state what the page stored: the file it summarised
             */
            async deserializeWebviewPanel(panel, state) {
                if (state && typeof state.file === 'string') {
                    datasetPanels.adopt(panel, state.file);
                } else {
                    panel.dispose();
                }
            },
        }),
        { dispose: () => clearInterval(timer) },
        vscode.commands.registerCommand('zernel.runFile', runFile),
        vscode.commands.registerCommand('zernel.refresh', refreshAll),
        vscode.commands.registerCommand('zernel.showRun', showRun),
        vscode.commands.registerCommand('zernel.openLog', openLog),
        vscode.commands.registerCommand('zernel.runs.table', () => runsTable.open()),
        vscode.commands.registerCommand('zernel.runs.note', noteRun),
        vscode.commands.registerCommand('zernel.runs.tag', tagRun),
        vscode.commands.registerCommand('zernel.runs.untag', untagRun),
        vscode.window.registerWebviewPanelSerializer(RUNS_TABLE_VIEW_TYPE, {
            /**
             * @param {vscode.WebviewPanel} panel
             * @param {any} state what the page stored: what the user chose to see
             */
            async deserializeWebviewPanel(panel, state) {
                runsTable.adopt(panel, state?.view ?? null);
            },
        }),
        vscode.commands.registerCommand('zernel.compareRuns', compareRuns),
        vscode.commands.registerCommand('zernel.copyRunId', copyRunId),
        vscode.commands.registerCommand('zernel.deleteRun', deleteRun),
        vscode.commands.registerCommand('zernel.models.save', saveModel),
        vscode.commands.registerCommand('zernel.models.open', openModel),
        vscode.commands.registerCommand('zernel.models.verify', verifyModel),
        vscode.commands.registerCommand('zernel.models.sign', signModel),
        vscode.window.registerWebviewPanelSerializer(MODEL_VIEW_TYPE, {
            /**
             * @param {vscode.WebviewPanel} panel
             * @param {any} state what the page stored: the model it showed
             */
            async deserializeWebviewPanel(panel, state) {
                const label = state && typeof state.label === 'string' ? state.label : '';
                const [name, tag, ...rest] = label.split(':');
                if (rest.length === 0 && name && tag && cli.modelLabel({ name, tag }) === label) {
                    modelPanels.adopt(panel, label);
                } else {
                    panel.dispose();
                }
            },
        }),
        vscode.commands.registerCommand('zernel.revealModel', revealModel),
        vscode.commands.registerCommand('zernel.copyModelPath', copyModelPath),
        vscode.commands.registerCommand('zernel.doctor', doctor),
        vscode.commands.registerCommand('zernel.setupPython', setupPython),
        vscode.commands.registerCommand('zernel.setupAssistant', setupAssistant),
        vscode.commands.registerCommand('zernel.showOutput', () => output.show(true)),
        vscode.commands.registerCommand('zernel.openSettings', () =>
            vscode.commands.executeCommand('workbench.action.openSettings', '@ext:dyber.zernel-ml-studio'),
        ),
        vscode.commands.registerCommand('zernel.openWalkthrough', () =>
            vscode.commands.executeCommand('workbench.action.openWalkthrough', 'dyber.zernel-ml-studio#zernel.start', false),
        ),
        // A list that comes into view is read at once, not at the next tick.
        runsTree.onDidChangeVisibility((event) => event.visible && void runs.refresh()),
        modelsTree.onDidChangeVisibility((event) => event.visible && void models.refresh()),
        gpusTree.onDidChangeVisibility((event) => event.visible && void gpus.refresh()),
        vscode.window.onDidChangeWindowState((state) => state.focused && tick()),
        // A folder that has just been trusted gets its interpreter as soon
        // as the Python extension is back.
        vscode.workspace.onDidGrantWorkspaceTrust(() => void chooseMlEnvironment()),
        vscode.extensions.onDidChange(() => void chooseMlEnvironment()),
        // The end of a run started from here is news for the list and for
        // the page of that run.
        vscode.tasks.onDidEndTaskProcess((event) => {
            if (event.execution.task.definition.type === 'zernel') {
                void runs.refresh().then(() => panels.refreshAll());
            }
        }),
        vscode.workspace.onDidChangeConfiguration((event) => {
            if (event.affectsConfiguration('zernel')) {
                refreshAll();
            }
            if (event.affectsConfiguration('zernel.cliPath')) {
                toolServer.stop();
            }
            if (event.affectsConfiguration('zernel.toolbar.show')) {
                toolbar.update();
            }
        }),
        // Pages that were open when the editor was closed come back.
        vscode.window.registerWebviewPanelSerializer(VIEW_TYPE, {
            /**
             * @param {vscode.WebviewPanel} panel
             * @param {any} state what the page stored: the ids of the runs it showed
             */
            async deserializeWebviewPanel(panel, state) {
                const id = state && typeof state.id === 'string' ? state.id : null;
                if (!id) {
                    panel.dispose();
                    return;
                }
                panels.adopt(panel, id, typeof state.other === 'string' ? state.other : null);
            },
        }),
    );

    void runs.refresh();
    void machines.refresh();
    void gpus.refresh();
    void models.refresh();
    void datasets.refresh();
    void chooseMlEnvironment();
    void greetNewProject();

    // The first time the editor is started with ML Studio in it, show what
    // it adds. Once: after that the guide is under Help, Get Started.
    void showGuideOnce(context);
}

/**
 * Opens the guide to ML Studio the first time, and makes sure it did open.
 * On a slow first start the editor can take the request before it knows
 * the guides its extensions bring, and then opens nothing and reports
 * nothing. So the request is repeated until a tab has appeared.
 * @param {vscode.ExtensionContext} context
 */
async function showGuideOnce(context) {
    if (context.globalState.get('zernel.guideShown')) {
        return;
    }
    const tabs = () => vscode.window.tabGroups.all.reduce((count, group) => count + group.tabs.length, 0);
    for (let attempt = 0; attempt < 5; attempt++) {
        const before = tabs();
        try {
            await vscode.commands.executeCommand('workbench.action.openWalkthrough', 'dyber.zernel-ml-studio#zernel.start', false);
        } catch {
            // Tried again below.
        }
        await new Promise((resolve) => setTimeout(resolve, 2500));
        if (tabs() > before) {
            break;
        }
    }
    await context.globalState.update('zernel.guideShown', true);
}

function deactivate() {}

module.exports = { activate, deactivate };
