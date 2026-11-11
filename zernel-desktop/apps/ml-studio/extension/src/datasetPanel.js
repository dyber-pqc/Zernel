// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const crypto = require('node:crypto');
const path = require('node:path');
const cli = require('./cli');
const { datasetPage } = require('./datasetPage');

/**
 * @typedef {import('./runsView').Settings} Settings
 * @typedef {{panel: vscode.WebviewPanel, file: string, ready: boolean, reading: boolean}} Entry
 */

const VIEW_TYPE = 'zernel.dataset';

/** The summaries of data files that are open in the editor. */
class DatasetPanels {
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
     * Opens the summary of a file, or brings it forward when it is open.
     * @param {string} file
     */
    open(file) {
        const existing = this.entries.get(file);
        if (existing) {
            existing.panel.reveal();
            return;
        }
        const panel = vscode.window.createWebviewPanel(VIEW_TYPE, path.basename(file), vscode.ViewColumn.Active, this.options());
        this.adopt(panel, file);
    }

    /**
     * @param {vscode.WebviewPanel} panel
     * @param {string} file
     */
    adopt(panel, file) {
        /** @type {Entry} */
        const entry = { panel, file, ready: false, reading: false };
        this.entries.set(file, entry);
        panel.webview.options = this.options();
        panel.onDidDispose(() => this.entries.delete(file));
        panel.webview.onDidReceiveMessage((message) => {
            if (message?.type === 'ready') {
                entry.ready = true;
                void this.load(entry);
            } else if (message?.type === 'again') {
                void this.load(entry);
            } else if (message?.type === 'openFile') {
                void vscode.commands.executeCommand('vscode.open', vscode.Uri.file(entry.file));
            }
        });
        panel.webview.html = this.html(panel.webview);
    }

    /** @returns {vscode.WebviewOptions} */
    options() {
        return {
            enableScripts: true,
            localResourceRoots: [vscode.Uri.joinPath(this.context.extensionUri, 'media')],
        };
    }

    /** @param {Entry} entry */
    async load(entry) {
        if (entry.reading) {
            return;
        }
        entry.reading = true;
        void entry.panel.webview.postMessage({ type: 'reading', file: path.basename(entry.file) });
        try {
            const dataset = await cli.profileDataset(this.settings().cli, entry.file);
            void entry.panel.webview.postMessage({ type: 'dataset', page: datasetPage(dataset), state: { file: entry.file } });
        } catch (error) {
            const text =
                error instanceof cli.CliError && error.kind === 'missing'
                    ? 'The zernel command was not found, so the file cannot be summarised.'
                    : error instanceof cli.CliError && error.kind === 'old'
                      ? 'The zernel command on this machine is older than ML Studio needs: it cannot summarise datasets. Update Zernel.'
                      : `The file could not be summarised: ${error instanceof Error ? error.message : String(error)}`;
            this.output.warn(`Summarising ${entry.file} failed: ${error instanceof Error ? error.message : String(error)}`);
            void entry.panel.webview.postMessage({ type: 'problem', text, file: path.basename(entry.file) });
        } finally {
            entry.reading = false;
        }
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
<link rel="stylesheet" href="${uri('dataset.css')}">
<title>Dataset</title>
</head>
<body>
<main id="dataset" class="wide"><p class="quiet">Reading the file.</p></main>
<script nonce="${nonce}" src="${uri('dataset.js')}"></script>
</body>
</html>`;
    }
}

module.exports = { DatasetPanels, VIEW_TYPE };
