// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const crypto = require('node:crypto');
const os = require('node:os');
const { toolsPage } = require('./toolsPage');

const VIEW_TYPE = 'zernel.tools';

/**
 * The ML tools page: one tab that lists what `zernel install` knows, with
 * a button for each tool, and the models of the Ollama on this machine.
 *
 * The page asks; the commands of the extension do the work, the same ones
 * the side bar uses.
 */
class ToolsPanel {
    /**
     * @param {vscode.ExtensionContext} context
     * @param {import('./toolsView').ToolsView} tools
     * @param {import('./serversView').ServersView} servers
     */
    constructor(context, tools, servers) {
        this.context = context;
        this.tools = tools;
        this.servers = servers;
        /** @type {vscode.WebviewPanel | null} */
        this.panel = null;
        this.ready = false;
        context.subscriptions.push(
            tools.onDidChange(() => this.show()),
            servers.onDidChangeTreeData(() => this.show()),
        );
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
        this.adopt(vscode.window.createWebviewPanel(VIEW_TYPE, 'ML tools', vscode.ViewColumn.Active, this.options()));
    }

    /** @param {vscode.WebviewPanel} panel */
    adopt(panel) {
        this.panel = panel;
        this.ready = false;
        panel.iconPath = vscode.Uri.joinPath(this.context.extensionUri, 'media', 'ml-studio.svg');
        panel.webview.options = this.options();
        panel.onDidDispose(() => {
            this.panel = null;
            this.ready = false;
        });
        panel.webview.onDidReceiveMessage((message) => {
            const name = typeof message?.name === 'string' ? message.name : null;
            switch (message?.type) {
                case 'ready':
                    this.ready = true;
                    this.show();
                    void this.tools.refresh();
                    void this.servers.refresh();
                    break;
                case 'refresh':
                    void this.tools.refresh();
                    void this.servers.refresh();
                    break;
                case 'install':
                    // Only a tool zernel named is ever asked for.
                    if (name && this.tools.find(name)) {
                        void vscode.commands.executeCommand('zernel.tools.install', name);
                    }
                    break;
                case 'remove':
                    if (name && this.tools.find(name)) {
                        void vscode.commands.executeCommand('zernel.tools.remove', { name });
                    }
                    break;
                case 'fetchModel':
                    void vscode.commands.executeCommand('zernel.servers.pullModel');
                    break;
                case 'talk':
                case 'removeModel': {
                    const server = this.servers.localOllama();
                    if (name && server?.models.includes(name)) {
                        void vscode.commands.executeCommand(message.type === 'talk' ? 'zernel.chat.open' : 'zernel.servers.removeModel', {
                            kind: 'model',
                            server,
                            model: name,
                        });
                    }
                    break;
                }
                default:
                    break;
            }
        });
        panel.webview.html = this.html(panel.webview);
    }

    /** Sends the page what there is to show now. */
    show() {
        if (!this.panel || !this.ready) {
            return;
        }
        const found = this.tools.found;
        if (!found) {
            void this.panel.webview.postMessage({ type: 'problem', text: this.tools.problem(), waiting: this.tools.status === 'loading' });
            return;
        }
        const server = this.servers.localOllama();
        void this.panel.webview.postMessage({
            type: 'tools',
            page: toolsPage(found, { busy: this.tools.busy, ollama: server ? { models: server.models } : null, home: os.homedir() }),
        });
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
<link rel="stylesheet" href="${uri('tools.css')}">
<title>ML tools</title>
</head>
<body>
<main id="tools"><p class="quiet">Asking zernel which ML tools are installed.</p></main>
<script nonce="${nonce}" src="${uri('tools.js')}"></script>
</body>
</html>`;
    }
}

module.exports = { ToolsPanel, VIEW_TYPE };
