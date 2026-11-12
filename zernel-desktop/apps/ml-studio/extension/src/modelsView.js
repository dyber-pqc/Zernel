// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const cli = require('./cli');
const format = require('./format');
const { signatureWords } = require('./modelPage');

/**
 * @typedef {import('./cli').Model} Model
 * @typedef {import('./cli').ModelCheck} ModelCheck
 * @typedef {import('./cli').Signing} Signing
 * @typedef {import('./runsView').Settings} Settings
 */

/** @type {Record<string, string | undefined>} */
const TONE_COLOURS = {
    good: 'testing.iconPassed',
    bad: 'list.errorForeground',
    warn: 'list.warningForeground',
};

/**
 * The Models list of the side bar: the checkpoints kept with
 * `zernel model save`, each with what is known of its signature.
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
        /** @type {Signing} */
        this.signing = { available: null, keys: [] };
        /**
         * What the last check of a model found, with what the model was
         * then. A model that was saved or signed again since is not the
         * one that was checked.
         * @type {Map<string, {state: ModelCheck['state'], of: string}>}
         */
        this.checks = new Map();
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
            const found = await cli.readModels(this.settings().cli);
            // Newest first: the one just saved is the one looked for.
            this.models = found.models.sort((a, b) => b.savedAt.localeCompare(a.savedAt));
            this.signing = found.signing;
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

    /**
     * The saved model with this label, if it is in the list.
     * @param {string} label name:tag
     */
    find(label) {
        return this.models.find((model) => `${model.name}:${model.tag}` === label) ?? null;
    }

    /**
     * Keeps what a check of `model` found, for its row in the list.
     * @param {Model} model
     * @param {ModelCheck['state']} state
     */
    noteCheck(model, state) {
        this.checks.set(`${model.name}:${model.tag}`, { state, of: identity(model) });
        this.changed.fire();
    }

    /**
     * What the last check of `model` found, if it was this model that was
     * checked.
     * @param {Model} model
     */
    checked(model) {
        const check = this.checks.get(`${model.name}:${model.tag}`);
        return check && check.of === identity(model) ? check.state : null;
    }

    /** @param {Model} model */
    getTreeItem(model) {
        const label = `${model.name}:${model.tag}`;
        const item = new vscode.TreeItem(label, vscode.TreeItemCollapsibleState.None);
        item.id = label;
        const signature = signatureWords(model, this.checked(model));
        const parts = [signature.words, format.memory(model.sizeBytes)];
        const saved = format.when(model.savedAt);
        if (saved) {
            parts.push(`saved ${saved}`);
        }
        item.description = parts.join(' · ');
        const colour = TONE_COLOURS[signature.tone];
        item.iconPath = new vscode.ThemeIcon(signature.icon, colour ? new vscode.ThemeColor(colour) : undefined);
        item.contextValue = model.signature ? 'model.signed' : 'model.unsigned';
        item.command = { command: 'zernel.models.open', title: 'Open Model', arguments: [model] };
        item.accessibilityInformation = { label: `${label}, ${parts.join(', ')}` };
        const md = new vscode.MarkdownString();
        md.appendMarkdown(`**${label}**\n\n`);
        md.appendMarkdown(`Signature: ${signature.words}  \n`);
        if (model.version) {
            md.appendMarkdown(`Version: ${model.version}  \n`);
        }
        if (model.runId) {
            md.appendMarkdown(`Run: \`${model.runId}\`  \n`);
        }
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

/**
 * What tells one saving and signing of a model from the next.
 * @param {Model} model
 */
function identity(model) {
    return `${model.savedAt}|${model.signature?.keyId ?? ''}`;
}

/** @param {'listed' | 'empty' | 'missing' | 'old' | 'error'} status */
function setStatus(status) {
    void vscode.commands.executeCommand('setContext', 'zernel.models', status);
}

module.exports = { ModelsView };
