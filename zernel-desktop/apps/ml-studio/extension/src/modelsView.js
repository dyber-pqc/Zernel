// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const cli = require('./cli');
const format = require('./format');

/**
 * @typedef {import('./cli').Model} Model
 * @typedef {import('./runsView').Settings} Settings
 */

/**
 * The Models list of the side bar: the checkpoints kept with
 * `zernel model save`.
 * @implements {vscode.TreeDataProvider<Model>}
 */
class ModelsView {
    /**
     * @param {() => Settings} settings
     * @param {vscode.LogOutputChannel} output
     */
    constructor(settings, output) {
        this.settings = settings;
        this.output = output;
        /** @type {Model[]} */
        this.models = [];
        this.readAt = 0;
        this.reading = false;
        /** @type {vscode.EventEmitter<void>} */
        this.changed = new vscode.EventEmitter();
        this.onDidChangeTreeData = this.changed.event;
    }

    async refresh() {
        if (this.reading) {
            return;
        }
        this.reading = true;
        try {
            const models = await cli.listModels(this.settings().cli);
            // Newest first: the one just saved is the one looked for.
            this.models = models.sort((a, b) => b.savedAt.localeCompare(a.savedAt));
            setStatus(this.models.length === 0 ? 'empty' : 'listed');
        } catch (error) {
            this.models = [];
            const kind = error instanceof cli.CliError ? error.kind : 'failed';
            setStatus(kind === 'missing' ? 'missing' : kind === 'old' ? 'old' : 'error');
            this.output.warn(`Reading the models failed: ${error instanceof Error ? error.message : String(error)}`);
        } finally {
            this.reading = false;
            this.readAt = Date.now();
            this.changed.fire();
        }
    }

    /** @param {Model} model */
    getTreeItem(model) {
        const item = new vscode.TreeItem(`${model.name}:${model.tag}`, vscode.TreeItemCollapsibleState.None);
        item.id = `${model.name}:${model.tag}`;
        const parts = [];
        if (model.version) {
            parts.push(`v${model.version}`);
        }
        parts.push(format.memory(model.sizeBytes));
        const saved = format.when(model.savedAt);
        if (saved) {
            parts.push(`saved ${saved}`);
        }
        item.description = parts.join(' · ');
        item.iconPath = new vscode.ThemeIcon('package');
        item.contextValue = 'model';
        const md = new vscode.MarkdownString();
        md.appendMarkdown(`**${model.name}:${model.tag}**\n\n`);
        md.appendMarkdown(`Folder: \`${model.path.replace(/`/g, "'")}\`  \n`);
        if (model.gitCommit) {
            md.appendMarkdown(`Git commit: \`${model.gitCommit.replace(/`/g, "'")}\`  \n`);
        }
        md.appendMarkdown(`Saved: ${format.dateTime(model.savedAt)}`);
        item.tooltip = md;
        return item;
    }

    /** @param {Model} [parent] */
    getChildren(parent) {
        return parent ? [] : this.models;
    }
}

/** @param {'listed' | 'empty' | 'missing' | 'old' | 'error'} status */
function setStatus(status) {
    void vscode.commands.executeCommand('setContext', 'zernel.models', status);
}

module.exports = { ModelsView };
