// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const crypto = require('node:crypto');
const path = require('node:path');
const cli = require('./cli');
const page = require('./page');

/**
 * @typedef {import('./runsView').Settings} Settings
 *
 * @typedef {Object} Entry
 * @property {vscode.WebviewPanel} panel
 * @property {string} id the run shown
 * @property {string | null} other the run it is compared with, if any
 * @property {boolean} ready the page has loaded and asked for its content
 * @property {boolean} live a run shown is still going
 * @property {boolean} loading
 * @property {import('./cli').RunDetail | null} detail the run as it was last read
 */

const VIEW_TYPE = 'zernel.run';

/** The pages of runs that are open in the editor. */
class RunPanels {
    /**
     * @param {vscode.ExtensionContext} context
     * @param {() => Settings} settings
     * @param {vscode.LogOutputChannel} output
     */
    constructor(context, settings, output) {
        this.context = context;
        this.settings = settings;
        this.output = output;
        /** @type {Map<string, Entry>} */
        this.entries = new Map();
    }

    /**
     * Opens the page of a run, or brings it forward when it is open.
     * @param {string} id
     * @param {{other?: string | null, beside?: boolean, preserveFocus?: boolean}} [options]
     */
    open(id, options = {}) {
        const other = options.other ?? null;
        const existing = this.entries.get(key(id, other));
        if (existing) {
            existing.panel.reveal(undefined, options.preserveFocus ?? false);
            void this.load(existing);
            return;
        }
        const panel = vscode.window.createWebviewPanel(
            VIEW_TYPE,
            other ? 'Compare runs' : 'Run',
            {
                viewColumn: options.beside ? vscode.ViewColumn.Beside : vscode.ViewColumn.Active,
                preserveFocus: options.preserveFocus ?? false,
            },
            this.webviewOptions(),
        );
        this.adopt(panel, id, other);
    }

    /**
     * Takes over a page: a new one, or one the editor kept from the last
     * session.
     * @param {vscode.WebviewPanel} panel
     * @param {string} id
     * @param {string | null} other
     */
    adopt(panel, id, other) {
        /** @type {Entry} */
        const entry = { panel, id, other, ready: false, live: false, loading: false, detail: null };
        this.entries.set(key(id, other), entry);
        panel.webview.options = this.webviewOptions();
        panel.onDidDispose(() => this.entries.delete(key(id, other)));
        panel.onDidChangeViewState(() => {
            if (panel.visible && entry.ready) {
                void this.load(entry);
            }
        });
        panel.webview.onDidReceiveMessage((message) => this.receive(entry, message));
        panel.webview.html = this.html(panel.webview);
    }

    /** Brings the pages of runs that are still going up to date. */
    refreshLive() {
        for (const entry of this.entries.values()) {
            if (entry.live && entry.ready && entry.panel.visible) {
                void this.load(entry);
            }
        }
    }

    /** Brings every visible page up to date. */
    refreshAll() {
        for (const entry of this.entries.values()) {
            if (entry.ready && entry.panel.visible) {
                void this.load(entry);
            }
        }
    }

    /**
     * Closes the pages that show a run, after it has been deleted.
     * @param {string} id
     */
    close(id) {
        for (const entry of [...this.entries.values()]) {
            if (entry.id === id || entry.other === id) {
                entry.panel.dispose();
            }
        }
    }

    /** @returns {vscode.WebviewOptions} */
    webviewOptions() {
        return {
            enableScripts: true,
            localResourceRoots: [vscode.Uri.joinPath(this.context.extensionUri, 'media')],
        };
    }

    /**
     * @param {Entry} entry
     * @param {{type?: string, id?: string, tag?: string, path?: string}} message
     */
    receive(entry, message) {
        // Messages come from the page. Only the two runs the page shows
        // can be acted on, whatever a message says.
        const id = entry.other !== null && message.id === entry.other ? entry.other : entry.id;
        switch (message.type) {
            case 'ready':
                entry.ready = true;
                void this.load(entry);
                break;
            case 'openLog':
                void vscode.commands.executeCommand('zernel.openLog', id);
                break;
            case 'compare':
                void vscode.commands.executeCommand('zernel.compareRuns', id);
                break;
            case 'openRun':
                this.open(id);
                break;
            case 'copyId':
                void vscode.env.clipboard.writeText(id).then(() => {
                    vscode.window.setStatusBarMessage('Run ID copied', 2500);
                });
                break;
            case 'addTag':
                void vscode.commands.executeCommand('zernel.runs.tag', entry.id);
                break;
            case 'removeTag':
                // Only a tag the run has can be taken off it.
                if (typeof message.tag === 'string' && entry.detail?.run.tags.includes(message.tag)) {
                    void vscode.commands.executeCommand('zernel.runs.untag', entry.id, message.tag);
                }
                break;
            case 'editNote':
                void vscode.commands.executeCommand('zernel.runs.note', entry.id);
                break;
            case 'askModel':
                void vscode.commands.executeCommand('zernel.chat.askAboutRun', id);
                break;
            case 'follow':
                if (entry.detail?.run.state === 'unfollowed') {
                    void vscode.commands.executeCommand('zernel.runs.follow', entry.id);
                }
                break;
            case 'fetch': {
                // Only a file the run is listed to have written on its machine.
                const listed = entry.detail?.outputs;
                if (listed?.machine && listed.files.some((f) => f.path === message.path && f.here !== true)) {
                    void vscode.commands.executeCommand('zernel.runs.fetch', entry.id, message.path);
                }
                break;
            }
            case 'saveModel': {
                // Only a file the run is listed to have written, in the
                // folder it was started in.
                const detail = entry.detail;
                const file = detail?.outputs?.files.find((f) => f.checkpoint && f.path === message.path);
                if (detail?.cwd && file) {
                    void vscode.commands.executeCommand('zernel.models.save', vscode.Uri.file(path.join(detail.cwd, ...file.path.split('/'))));
                }
                break;
            }
            default:
                break;
        }
    }

    /**
     * Reads the run again and sends the page its content.
     * @param {Entry} entry
     */
    async load(entry) {
        if (entry.loading) {
            return;
        }
        entry.loading = true;
        const binary = this.settings().cli;
        try {
            const first = await cli.showRun(binary, entry.id);
            entry.detail = first;
            const second = entry.other ? await cli.showRun(binary, entry.other) : null;
            const content = second ? page.comparePage(first, second) : page.runPage(first);
            entry.live = content.live;
            entry.panel.title = second ? `Compare: ${content.title}` : content.title;
            void entry.panel.webview.postMessage({
                type: 'page',
                page: content,
                state: { id: entry.id, other: entry.other },
            });
        } catch (error) {
            entry.live = false;
            const text = problem(error);
            this.output.warn(`Reading run ${entry.id} failed: ${error instanceof Error ? error.message : String(error)}`);
            void entry.panel.webview.postMessage({ type: 'problem', text });
        } finally {
            entry.loading = false;
        }
    }

    /** @param {vscode.Webview} webview */
    html(webview) {
        const media = vscode.Uri.joinPath(this.context.extensionUri, 'media');
        const uri = (/** @type {string} */ file) => webview.asWebviewUri(vscode.Uri.joinPath(media, file));
        const nonce = crypto.randomBytes(16).toString('base64');
        // The page may load its own style sheet and the two scripts named
        // here, and nothing else: no network, no inline script, no images.
        const policy = [
            "default-src 'none'",
            `style-src ${webview.cspSource}`,
            `script-src 'nonce-${nonce}'`,
        ].join('; ');
        return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="${policy}">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="${uri('page.css')}">
<title>Run</title>
</head>
<body>
<main id="page"><p class="quiet">Reading the run.</p></main>
<script nonce="${nonce}" src="${uri('chart.js')}"></script>
<script nonce="${nonce}" src="${uri('page.js')}"></script>
</body>
</html>`;
    }
}

/**
 * @param {string} id
 * @param {string | null} other
 */
function key(id, other) {
    return other ? `${id}|${other}` : id;
}

/** @param {unknown} error */
function problem(error) {
    if (error instanceof cli.CliError) {
        if (error.kind === 'missing') {
            return 'The zernel command was not found, so the run cannot be read.';
        }
        if (error.kind === 'old') {
            return 'The zernel command on this machine is older than ML Studio needs. Update Zernel.';
        }
        if (/not found/i.test(error.message)) {
            return 'This run is no longer in the records of zernel. It may have been deleted.';
        }
        return `The run could not be read: ${error.message}`;
    }
    return 'The run could not be read. The reason is in the Zernel ML Studio output.';
}

module.exports = { RunPanels, VIEW_TYPE };
