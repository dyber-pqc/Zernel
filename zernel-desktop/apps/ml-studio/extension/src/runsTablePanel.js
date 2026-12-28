// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const crypto = require('node:crypto');
const cli = require('./cli');
const { DEFAULT_VIEW, runsTable, toView } = require('./runsTable');

/**
 * @typedef {import('./runsView').Settings} Settings
 * @typedef {import('./runsTable').View} View
 */

const VIEW_TYPE = 'zernel.runsTable';
/** How many of the newest runs the table asks zernel for. */
const LIMIT = 500;
/** How often the table is read again while a run is going, and otherwise. */
const EVERY_LIVE_MS = 4000;
const EVERY_IDLE_MS = 60000;

/**
 * The table of all runs: one tab, with a column for every result and
 * setting, ordered and filtered as the user chooses.
 *
 * The page asks; zernel lists the runs and src/runsTable.js decides what
 * the table holds.
 */
class RunsTablePanel {
    /**
     * @param {vscode.ExtensionContext} context
     * @param {() => Settings} settings
     * @param {vscode.LogOutputChannel} output
     * @param {{openRun: (id: string) => void, compare: (a: string, b: string) => void}} act
     */
    constructor(context, settings, output, act) {
        this.context = context;
        this.settings = settings;
        this.output = output;
        this.act = act;
        /** @type {vscode.WebviewPanel | null} */
        this.panel = null;
        this.ready = false;
        /** @type {import('./cli').Run[]} */
        this.runs = [];
        /** @type {View} */
        this.view = toView(DEFAULT_VIEW);
        this.readAt = 0;
        this.reading = false;
        /** @type {string | null} */
        this.problem = null;
    }

    /** True while the page is on screen. */
    visible() {
        return this.panel?.visible ?? false;
    }

    /** Opens the page, or brings it forward when it is open. */
    open() {
        if (this.panel) {
            this.panel.reveal();
            return;
        }
        this.adopt(vscode.window.createWebviewPanel(VIEW_TYPE, 'Runs', vscode.ViewColumn.Active, this.options()), null);
    }

    /**
     * @param {vscode.WebviewPanel} panel
     * @param {unknown} view what the page kept from the last session
     */
    adopt(panel, view) {
        this.panel = panel;
        this.ready = false;
        this.view = toView(view ?? DEFAULT_VIEW);
        panel.iconPath = vscode.Uri.joinPath(this.context.extensionUri, 'media', 'ml-studio.svg');
        panel.webview.options = this.options();
        panel.onDidDispose(() => {
            this.panel = null;
            this.ready = false;
        });
        panel.onDidChangeViewState(() => {
            if (panel.visible && this.ready) {
                void this.load();
            }
        });
        panel.webview.onDidReceiveMessage((message) => this.receive(message));
        panel.webview.html = this.html(panel.webview);
    }

    /** @param {any} message */
    receive(message) {
        // Messages come from the page. Only runs that are in the table can
        // be acted on, whatever a message says.
        const listed = (/** @type {unknown} */ id) => typeof id === 'string' && this.runs.some((run) => run.id === id);
        switch (message?.type) {
            case 'ready':
                this.ready = true;
                void this.load();
                break;
            case 'refresh':
                void this.load();
                break;
            case 'view':
                this.view = toView(message.view);
                this.show();
                break;
            case 'openRun':
                if (listed(message.id)) {
                    this.act.openRun(message.id);
                }
                break;
            case 'compare':
                if (listed(message.a) && listed(message.b) && message.a !== message.b) {
                    this.act.compare(message.a, message.b);
                }
                break;
            default:
                break;
        }
    }

    /**
     * Reads the table again where it is due: often while a run is going,
     * seldom otherwise.
     * @param {number} now
     */
    tick(now) {
        if (!this.visible() || !this.ready) {
            return;
        }
        const live = this.runs.some((run) => run.state === 'running');
        if (now - this.readAt >= (live ? EVERY_LIVE_MS : EVERY_IDLE_MS)) {
            void this.load();
        }
    }

    /** Asks zernel for the runs and shows them. */
    async load() {
        if (this.reading || !this.panel) {
            return;
        }
        this.reading = true;
        try {
            this.runs = await cli.listRuns(this.settings().cli, LIMIT);
            this.problem = null;
        } catch (error) {
            this.runs = [];
            this.problem = problem(error);
            this.output.warn(`Reading the runs for the table failed: ${error instanceof Error ? error.message : String(error)}`);
        } finally {
            this.reading = false;
            this.readAt = Date.now();
            this.show();
        }
    }

    /** Sends the page what there is to show now. */
    show() {
        if (!this.panel || !this.ready) {
            return;
        }
        if (this.problem !== null) {
            void this.panel.webview.postMessage({ type: 'problem', text: this.problem });
            return;
        }
        void this.panel.webview.postMessage({ type: 'table', table: runsTable(this.runs, this.view), view: this.view, limit: LIMIT });
    }

    /** @returns {vscode.WebviewOptions} */
    options() {
        return {
            enableScripts: true,
            localResourceRoots: [vscode.Uri.joinPath(this.context.extensionUri, 'media')],
        };
    }

    /** @param {vscode.Webview} webview */
    html(webview) {
        const media = vscode.Uri.joinPath(this.context.extensionUri, 'media');
        const uri = (/** @type {string} */ file) => webview.asWebviewUri(vscode.Uri.joinPath(media, file));
        const nonce = crypto.randomBytes(16).toString('base64');
        const policy = ["default-src 'none'", `style-src ${webview.cspSource}`, `script-src 'nonce-${nonce}'`].join('; ');
        return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="${policy}">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="${uri('page.css')}">
<link rel="stylesheet" href="${uri('runs.css')}">
<title>Runs</title>
</head>
<body>
<main id="runs"><p class="quiet">Asking zernel for the runs.</p></main>
<script nonce="${nonce}" src="${uri('runs.js')}"></script>
</body>
</html>`;
    }
}

/** @param {unknown} error */
function problem(error) {
    if (error instanceof cli.CliError) {
        if (error.kind === 'missing') {
            return 'The zernel command was not found, so the runs cannot be read.';
        }
        if (error.kind === 'old') {
            return 'The zernel command on this machine is older than ML Studio needs. Update Zernel.';
        }
        return `The runs could not be read: ${error.message}`;
    }
    return 'The runs could not be read. The reason is in the Zernel ML Studio output.';
}

module.exports = { RunsTablePanel, VIEW_TYPE };
