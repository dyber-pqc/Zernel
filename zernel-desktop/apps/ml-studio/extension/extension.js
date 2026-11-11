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
const path = require('node:path');
const pyenv = require('./src/pyenv');
const cli = require('./src/cli');
const args = require('./src/args');
const format = require('./src/format');
const { RunsView } = require('./src/runsView');
const { ModelsView } = require('./src/modelsView');
const { GpuView } = require('./src/gpuView');
const { RunPanels, VIEW_TYPE } = require('./src/runPanel');
const chat = require('./src/chat');
const { ServersView } = require('./src/serversView');
const { ChatPanels } = require('./src/chatPanel');
const { DatasetsView, EXTENSIONS: DATA_EXTENSIONS, PATTERN: DATA_PATTERN, isDataFile } = require('./src/datasetsView');
const { DatasetPanels, VIEW_TYPE: DATASET_VIEW_TYPE } = require('./src/datasetPanel');

/** How often things are read again, in ms. */
const EVERY = {
    tick: 2000,
    runsWhileRunning: 2500,
    runsIdle: 20000,
    gpus: 4000,
    gpusIdle: 30000,
    models: 30000,
    servers: 20000,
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
    const panels = new RunPanels(context, settings, output);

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
    const chats = new ChatPanels(context, keyFor, () => servers.answering(), output);

    const datasets = new DatasetsView();
    const datasetsTree = vscode.window.createTreeView('zernel.datasets', { treeDataProvider: datasets });
    const datasetPanels = new DatasetPanels(context, settings, output);
    const dataWatcher = vscode.workspace.createFileSystemWatcher(DATA_PATTERN, false, true, false);
    dataWatcher.onDidCreate(() => void datasets.refresh());
    dataWatcher.onDidDelete(() => void datasets.refresh());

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
        panels.refreshLive();
    };
    const timer = setInterval(tick, EVERY.tick);

    const refreshAll = () => {
        void runs.refresh();
        void models.refresh();
        void gpus.refresh();
        void servers.refresh();
        void datasets.refresh();
        panels.refreshAll();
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

    /** @param {vscode.Uri} [uri] */
    const runFile = async (uri) => {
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

        const remembered = `args:${target.toString()}`;
        const typed = await vscode.window.showInputBox({
            title: `Run ${script} as an experiment`,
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
            { type: 'zernel', script, args: scriptArgs },
            folder ?? vscode.TaskScope.Workspace,
            `run ${script}`,
            'zernel',
            new vscode.ProcessExecution(settings().cli, ['run', script, ...scriptArgs], { cwd }),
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

    context.subscriptions.push(
        output,
        runsTree,
        modelsTree,
        gpusTree,
        gpus,
        serversTree,
        datasetsTree,
        dataWatcher,
        vscode.commands.registerCommand('zernel.chat.open', openChat),
        vscode.commands.registerCommand('zernel.chat.addServer', addServer),
        vscode.commands.registerCommand('zernel.chat.removeServer', removeServer),
        vscode.commands.registerCommand('zernel.chat.setKey', setKey),
        vscode.commands.registerCommand('zernel.dataset.open', openDataset),
        serversTree.onDidChangeVisibility((event) => event.visible && void servers.refresh()),
        datasetsTree.onDidChangeVisibility((event) => event.visible && void datasets.refresh()),
        vscode.workspace.onDidChangeWorkspaceFolders(() => void datasets.refresh()),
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
        vscode.commands.registerCommand('zernel.compareRuns', compareRuns),
        vscode.commands.registerCommand('zernel.copyRunId', copyRunId),
        vscode.commands.registerCommand('zernel.deleteRun', deleteRun),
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
    void gpus.refresh();
    void models.refresh();
    void datasets.refresh();
    void chooseMlEnvironment();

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
