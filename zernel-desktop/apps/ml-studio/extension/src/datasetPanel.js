// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const crypto = require('node:crypto');
const path = require('node:path');
const cli = require('./cli');
const { datasetPage } = require('./datasetPage');
const { PAGE_ROWS, rowsGrid } = require('./rowsGrid');

/**
 * @typedef {import('./runsView').Settings} Settings
 *
 * @typedef {Object} Entry
 * @property {vscode.WebviewPanel} panel
 * @property {string} file
 * @property {boolean} ready the page has loaded and asked for its content
 * @property {boolean} reading the summary is being made
 * @property {number} rowsAsked counts the pages of rows asked for, so that only the last answer is shown
 * @property {import('./cli').RowsPage | null} rows the page of rows shown
 * @property {number | null} counted the rows of the file as the summary counted them
 */

const VIEW_TYPE = 'zernel.dataset';
/** The editor a .parquet file opens in: the same page. */
const PARQUET_EDITOR = 'zernel.parquet';
/** The furthest row "Go to row" can ask for. */
const MAX_ROW = Number.MAX_SAFE_INTEGER;

/**
 * The pages of data files that are open in the editor: a summary of the
 * whole file, and under it the rows, a page at a time.
 */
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
     * Opens the page of a file, or brings it forward when it is open.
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
     * Takes over a page: a new one, one the editor kept from the last
     * session, or the editor of a .parquet file.
     * @param {vscode.WebviewPanel} panel
     * @param {string} file
     */
    adopt(panel, file) {
        /** @type {Entry} */
        const entry = { panel, file, ready: false, reading: false, rowsAsked: 0, rows: null, counted: null };
        this.entries.set(file, entry);
        panel.webview.options = this.options();
        // A file can be open twice, as a page and as the editor of a
        // .parquet file. Closing one leaves the other in the list.
        panel.onDidDispose(() => {
            if (this.entries.get(file) === entry) {
                this.entries.delete(file);
            }
        });
        panel.webview.onDidReceiveMessage((message) => {
            switch (message?.type) {
                case 'ready':
                    entry.ready = true;
                    // The first rows are quick to read, and the summary of a
                    // large file is not: both are asked for at once.
                    void this.loadRows(entry, 0);
                    void this.load(entry);
                    break;
                case 'again':
                    void this.loadRows(entry, entry.rows?.from ?? 0);
                    void this.load(entry);
                    break;
                case 'rows': {
                    const from = message.from;
                    if (Number.isSafeInteger(from) && from >= 0 && from <= MAX_ROW) {
                        void this.loadRows(entry, from);
                    }
                    break;
                }
                case 'openFile':
                    void vscode.commands.executeCommand('vscode.open', vscode.Uri.file(entry.file));
                    break;
                default:
                    break;
            }
        });
        panel.webview.html = this.html(panel.webview);
    }

    /**
     * The provider of the editor a .parquet file opens in. The editor can
     * show nothing of such a file itself: it is not text.
     * @returns {vscode.CustomReadonlyEditorProvider<vscode.CustomDocument>}
     */
    parquetEditor() {
        return {
            openCustomDocument: (uri) => ({ uri, dispose: () => {} }),
            resolveCustomEditor: (document, panel) => {
                if (document.uri.scheme !== 'file') {
                    panel.webview.html = '<!DOCTYPE html><html lang="en"><body><p>Only a file on this machine can be read.</p></body></html>';
                    return;
                }
                this.adopt(panel, document.uri.fsPath);
            },
        };
    }

    /** @returns {vscode.WebviewOptions} */
    options() {
        return {
            enableScripts: true,
            localResourceRoots: [vscode.Uri.joinPath(this.context.extensionUri, 'media')],
        };
    }

    /**
     * Has zernel summarise the whole file.
     * @param {Entry} entry
     */
    async load(entry) {
        if (entry.reading) {
            return;
        }
        entry.reading = true;
        void entry.panel.webview.postMessage({ type: 'reading', file: path.basename(entry.file) });
        try {
            const dataset = await cli.profileDataset(this.settings().cli, entry.file);
            entry.counted = dataset.rows;
            void entry.panel.webview.postMessage({ type: 'dataset', page: datasetPage(dataset), state: { file: entry.file } });
            // A page of rows of a CSV file does not know how many rows there
            // are until it reaches the end. The summary does.
            if (entry.rows && entry.rows.total === null) {
                void entry.panel.webview.postMessage({ type: 'rows', grid: rowsGrid(entry.rows, entry.counted, PAGE_ROWS) });
            }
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

    /**
     * Has zernel read a page of rows. Only the page asked for last is
     * shown: an answer to an earlier question that comes later is dropped.
     * @param {Entry} entry
     * @param {number} from
     */
    async loadRows(entry, from) {
        const asked = ++entry.rowsAsked;
        void entry.panel.webview.postMessage({ type: 'rowsReading', from });
        try {
            const page = await cli.readRows(this.settings().cli, entry.file, from, PAGE_ROWS);
            if (asked !== entry.rowsAsked) {
                return;
            }
            entry.rows = page;
            void entry.panel.webview.postMessage({ type: 'rows', grid: rowsGrid(page, entry.counted, PAGE_ROWS) });
        } catch (error) {
            if (asked !== entry.rowsAsked) {
                return;
            }
            const said = error instanceof Error ? error.message : String(error);
            const text =
                error instanceof cli.CliError && error.kind === 'missing'
                    ? 'The zernel command was not found, so the rows cannot be read.'
                    : /unrecognized subcommand|unexpected argument/i.test(said)
                      ? 'The zernel command on this machine is older than ML Studio needs to show rows. Update Zernel.'
                      : `The rows could not be read: ${said}`;
            this.output.warn(`Reading rows of ${entry.file} failed: ${said}`);
            void entry.panel.webview.postMessage({ type: 'rowsProblem', text });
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

module.exports = { DatasetPanels, PARQUET_EDITOR, VIEW_TYPE };
