// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const path = require('node:path');
const format = require('./format');

/** The kinds of file zernel can summarise. */
const EXTENSIONS = ['csv', 'tsv', 'tab', 'jsonl', 'ndjson', 'parquet'];
const PATTERN = `**/*.{${EXTENSIONS.join(',')}}`;
/** Folders that hold no data of the user's own. */
const SKIP = '**/{node_modules,.git,.venv,venv,env,__pycache__,.ipynb_checkpoints,site-packages}/**';
const LIMIT = 300;

/**
 * @typedef {{uri: vscode.Uri, size: number | null}} DataFile
 */

/**
 * True for a file zernel can summarise, judging by its name.
 * @param {string} file
 */
function isDataFile(file) {
    return EXTENSIONS.includes(path.extname(file).slice(1).toLowerCase());
}

/**
 * The Datasets list of the side bar: the data files in the open folder.
 * @implements {vscode.TreeDataProvider<DataFile>}
 */
class DatasetsView {
    constructor() {
        /** @type {DataFile[]} */
        this.files = [];
        this.reading = false;
        this.readAt = 0;
        /** @type {vscode.EventEmitter<void>} */
        this.changed = new vscode.EventEmitter();
        this.onDidChangeTreeData = this.changed.event;
        setStatus('loading');
    }

    async refresh() {
        if (this.reading) {
            return;
        }
        this.reading = true;
        try {
            if (!vscode.workspace.workspaceFolders?.length) {
                this.files = [];
                setStatus('no-folder');
                return;
            }
            const found = await vscode.workspace.findFiles(PATTERN, SKIP, LIMIT);
            const files = await Promise.all(
                found.map(async (uri) => {
                    try {
                        return { uri, size: (await vscode.workspace.fs.stat(uri)).size };
                    } catch {
                        return { uri, size: null };
                    }
                }),
            );
            this.files = files.sort((a, b) => vscode.workspace.asRelativePath(a.uri).localeCompare(vscode.workspace.asRelativePath(b.uri)));
            setStatus(this.files.length === 0 ? 'empty' : 'listed');
        } finally {
            this.reading = false;
            this.readAt = Date.now();
            this.changed.fire();
        }
    }

    /** @param {DataFile} file */
    getTreeItem(file) {
        const item = new vscode.TreeItem(path.basename(file.uri.fsPath), vscode.TreeItemCollapsibleState.None);
        item.id = file.uri.toString();
        item.resourceUri = file.uri;
        const folder = path.dirname(vscode.workspace.asRelativePath(file.uri, false));
        const parts = [];
        if (folder !== '.') {
            parts.push(folder);
        }
        if (file.size !== null) {
            parts.push(format.memory(file.size));
        }
        item.description = parts.join(' · ');
        item.iconPath = new vscode.ThemeIcon('table');
        item.contextValue = 'dataset';
        item.tooltip = file.uri.fsPath;
        item.command = { command: 'zernel.dataset.open', title: 'Summarise Dataset', arguments: [file.uri] };
        return item;
    }

    /** @param {DataFile} [parent] */
    getChildren(parent) {
        return parent ? [] : this.files;
    }
}

/** @param {'loading' | 'listed' | 'empty' | 'no-folder'} status */
function setStatus(status) {
    void vscode.commands.executeCommand('setContext', 'zernel.datasets', status);
}

module.exports = { DatasetsView, EXTENSIONS, PATTERN, isDataFile };
