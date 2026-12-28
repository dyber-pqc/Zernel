// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const crypto = require('node:crypto');
const os = require('node:os');
const cli = require('./cli');
const { modelPage } = require('./modelPage');

/**
 * @typedef {import('./runsView').Settings} Settings
 * @typedef {import('./cli').ModelCheck} ModelCheck
 *
 * @typedef {Object} Entry
 * @property {vscode.WebviewPanel} panel
 * @property {string} label the model shown: name:tag
 * @property {boolean} ready the page has loaded and asked for its content
 * @property {ModelCheck | null} check what the last check found
 * @property {'checking' | 'signing' | null} busy
 * @property {string | null} problem why there is nothing to show
 */

const VIEW_TYPE = 'zernel.model';

/**
 * The pages of saved models: whether the signature of a model holds, who
 * signed it, and where the signer says it came from.
 *
 * A page asks; `zernel model verify` checks. Opening a page checks at
 * once, because a page that showed a signature without having checked it
 * would say more than is known.
 */
class ModelPanels {
    /**
     * @param {vscode.ExtensionContext} context
     * @param {() => Settings} settings
     * @param {import('./modelsView').ModelsView} models
     * @param {vscode.LogOutputChannel} output
     */
    constructor(context, settings, models, output) {
        this.context = context;
        this.settings = settings;
        this.models = models;
        this.output = output;
        /** @type {Map<string, Entry>} */
        this.entries = new Map();
        // A model that was signed, saved again or removed shows as such.
        context.subscriptions.push(
            models.onDidChangeTreeData(() => {
                for (const entry of this.entries.values()) {
                    if (entry.ready && entry.check === null && entry.busy === null && entry.problem === null && models.find(entry.label)) {
                        // The page asked before the list had been read,
                        // so its model could not be checked then.
                        void this.check(entry);
                    } else {
                        this.show(entry);
                    }
                }
            }),
        );
    }

    /**
     * Opens the page of a model, or brings it forward when it is open.
     * @param {string} label name:tag
     */
    open(label) {
        const existing = this.entries.get(label);
        if (existing) {
            existing.panel.reveal();
            return;
        }
        this.adopt(vscode.window.createWebviewPanel(VIEW_TYPE, label, vscode.ViewColumn.Active, this.webviewOptions()), label);
    }

    /**
     * Takes over a page: a new one, or one the editor kept from the last
     * session.
     * @param {vscode.WebviewPanel} panel
     * @param {string} label
     */
    adopt(panel, label) {
        /** @type {Entry} */
        const entry = { panel, label, ready: false, check: null, busy: null, problem: null };
        this.entries.set(label, entry);
        panel.title = label;
        panel.iconPath = vscode.Uri.joinPath(this.context.extensionUri, 'media', 'ml-studio.svg');
        panel.webview.options = this.webviewOptions();
        panel.onDidDispose(() => this.entries.delete(label));
        panel.webview.onDidReceiveMessage((message) => this.receive(entry, message));
        panel.webview.html = this.html(panel.webview, label);
    }

    /**
     * Checks the model of an open page again, after it was signed or saved.
     * @param {string} label
     */
    recheck(label) {
        const entry = this.entries.get(label);
        if (entry?.ready) {
            void this.check(entry);
        }
    }

    /**
     * Says on an open page that its model is being signed, or no longer.
     * @param {string} label
     * @param {boolean} signing
     */
    setSigning(label, signing) {
        const entry = this.entries.get(label);
        if (!entry) {
            return;
        }
        entry.busy = signing ? 'signing' : null;
        this.show(entry);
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
     * @param {{type?: string}} message
     */
    receive(entry, message) {
        // Messages come from the page. Only the model the page shows can be
        // acted on, whatever a message says.
        const model = this.models.find(entry.label);
        switch (message?.type) {
            case 'ready':
                entry.ready = true;
                // Where the list has not been read in this window yet, the
                // check starts when it has been: see the constructor.
                void this.check(entry);
                if (this.models.readAt === 0) {
                    void this.models.refresh();
                }
                break;
            case 'verify':
                void this.models.refresh().then(() => this.check(entry));
                break;
            case 'sign':
                if (model) {
                    void vscode.commands.executeCommand('zernel.models.sign', model);
                }
                break;
            case 'openFolder':
                if (model) {
                    void vscode.commands.executeCommand('zernel.revealModel', model);
                }
                break;
            case 'openRun': {
                const run = entry.check?.origin?.run?.id;
                if (run && entry.check?.runKnownHere === true) {
                    void vscode.commands.executeCommand('zernel.showRun', run);
                }
                break;
            }
            default:
                break;
        }
    }

    /**
     * Has zernel check the model and shows what it found.
     * @param {Entry} entry
     */
    async check(entry) {
        if (entry.busy !== null) {
            return;
        }
        const model = this.models.find(entry.label);
        if (!model) {
            this.show(entry);
            return;
        }
        entry.busy = 'checking';
        entry.problem = null;
        this.show(entry);
        try {
            entry.check = await cli.verifyModel(this.settings().cli, entry.label);
            this.models.noteCheck(model, entry.check.state);
        } catch (error) {
            entry.check = null;
            entry.problem = problem(error);
            this.output.warn(`Checking ${entry.label} failed: ${error instanceof Error ? error.message : String(error)}`);
        } finally {
            entry.busy = null;
            this.show(entry);
        }
    }

    /**
     * Sends the page what there is to show now.
     * @param {Entry} entry
     */
    show(entry) {
        if (!entry.ready) {
            return;
        }
        const model = this.models.find(entry.label);
        if (!model) {
            const text =
                this.models.readAt === 0
                    ? 'Reading the saved models.'
                    : `${entry.label} is not among the saved models any more. The list is in the Models view.`;
            void entry.panel.webview.postMessage({ type: 'problem', title: entry.label, text, waiting: this.models.readAt === 0 });
            return;
        }
        if (entry.problem !== null && entry.busy === null) {
            void entry.panel.webview.postMessage({ type: 'problem', title: entry.label, text: entry.problem, waiting: false });
            return;
        }
        void entry.panel.webview.postMessage({
            type: 'page',
            page: modelPage(model, entry.check, { signing: this.models.signing, busy: entry.busy, home: os.homedir() }),
            state: { label: entry.label },
        });
    }

    /**
     * @param {vscode.Webview} webview
     * @param {string} label
     */
    html(webview, label) {
        const media = vscode.Uri.joinPath(this.context.extensionUri, 'media');
        const uri = (/** @type {string} */ file) => webview.asWebviewUri(vscode.Uri.joinPath(media, file));
        const nonce = crypto.randomBytes(16).toString('base64');
        // The page may load its style sheets and the one script named
        // here, and nothing else: no network, no inline script, no images.
        const policy = ["default-src 'none'", `style-src ${webview.cspSource}`, `script-src 'nonce-${nonce}'`].join('; ');
        const title = label.replace(/[^A-Za-z0-9._:-]/g, '');
        return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="${policy}">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="${uri('page.css')}">
<link rel="stylesheet" href="${uri('model.css')}">
<title>${title}</title>
</head>
<body>
<main id="model"><p class="quiet">Reading the model.</p></main>
<script nonce="${nonce}" src="${uri('model.js')}"></script>
</body>
</html>`;
    }
}

/** @param {unknown} error */
function problem(error) {
    if (error instanceof cli.CliError) {
        if (error.kind === 'missing') {
            return 'The zernel command was not found, so the model cannot be checked.';
        }
        if (error.kind === 'old' || /unrecognized subcommand|unexpected argument/i.test(error.message)) {
            return 'The zernel command on this machine is older than ML Studio needs to check a model. Update Zernel.';
        }
        return `The model could not be checked: ${error.message}`;
    }
    return 'The model could not be checked. The reason is in the Zernel ML Studio output.';
}

module.exports = { ModelPanels, VIEW_TYPE };
