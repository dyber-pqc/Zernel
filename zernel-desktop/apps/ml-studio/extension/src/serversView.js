// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const chat = require('./chat');

/**
 * @typedef {import('./chat').Endpoint} Endpoint
 * @typedef {{endpoint: Endpoint, configured: boolean, models: string[], problem: string | null}} Server
 * @typedef {{kind: 'server', server: Server} | {kind: 'model', server: Server, model: string}} Row
 */

/**
 * The Model servers list of the side bar: every server that answers on
 * this machine, the ones added by hand, and the models each offers.
 * @implements {vscode.TreeDataProvider<Row>}
 */
class ServersView {
    /**
     * @param {() => Endpoint[]} configured the servers added by hand
     * @param {(endpoint: Endpoint) => Promise<string | undefined>} keyFor
     */
    constructor(configured, keyFor) {
        this.configured = configured;
        this.keyFor = keyFor;
        /** @type {Server[]} */
        this.servers = [];
        this.readAt = 0;
        /** @type {Promise<void> | null} */
        this.reading = null;
        /** @type {vscode.EventEmitter<void>} */
        this.changed = new vscode.EventEmitter();
        this.onDidChangeTreeData = this.changed.event;
        setStatus('loading');
    }

    /** Looks for servers again. Calls made while a look is under way wait for it. */
    refresh() {
        this.reading ??= (async () => {
            try {
                this.servers = await chat.discover(this.configured(), this.keyFor);
                setStatus(this.servers.length === 0 ? 'none' : 'listed');
            } finally {
                this.reading = null;
                this.readAt = Date.now();
                this.changed.fire();
            }
        })();
        return this.reading;
    }

    /** The servers that answered, with their models. */
    async answering() {
        await this.refresh();
        return this.servers.filter((server) => server.problem === null && server.models.length > 0);
    }

    /** @param {Row} row */
    getTreeItem(row) {
        if (row.kind === 'model') {
            const item = new vscode.TreeItem(row.model, vscode.TreeItemCollapsibleState.None);
            item.id = `${row.server.endpoint.url}#${row.model}`;
            item.iconPath = new vscode.ThemeIcon('comment-discussion');
            item.contextValue = 'chatModel';
            item.tooltip = `Open a conversation with ${row.model}. ${chat.destination(row.server.endpoint)}`;
            item.command = { command: 'zernel.chat.open', title: 'Open Conversation', arguments: [row] };
            return item;
        }
        const { endpoint, problem, models, configured } = row.server;
        const item = new vscode.TreeItem(
            endpoint.name,
            problem === null && models.length > 0 ? vscode.TreeItemCollapsibleState.Expanded : vscode.TreeItemCollapsibleState.None,
        );
        item.id = endpoint.url;
        item.contextValue = configured ? 'chatServer.added' : 'chatServer.found';
        if (problem !== null) {
            item.description = 'not answering';
            item.iconPath = new vscode.ThemeIcon('warning', new vscode.ThemeColor('list.warningForeground'));
            item.tooltip = problem;
            return item;
        }
        let where = endpoint.url;
        try {
            const at = chat.place(endpoint.url);
            where = at.local ? `this machine, ${at.host}` : at.host;
        } catch {
            // Shown as it was typed.
        }
        item.description = models.length === 0 ? `${where} · no models` : where;
        item.iconPath = new vscode.ThemeIcon('server');
        item.tooltip = chat.destination(endpoint);
        return item;
    }

    /**
     * @param {Row} [parent]
     * @returns {Row[]}
     */
    getChildren(parent) {
        if (!parent) {
            return this.servers.map((server) => ({ kind: 'server', server }));
        }
        if (parent.kind === 'server') {
            return parent.server.models.map((model) => ({ kind: 'model', server: parent.server, model }));
        }
        return [];
    }
}

/** @param {'loading' | 'listed' | 'none'} status */
function setStatus(status) {
    void vscode.commands.executeCommand('setContext', 'zernel.servers', status);
}

module.exports = { ServersView };
