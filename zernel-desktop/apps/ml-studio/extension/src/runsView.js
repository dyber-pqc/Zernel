// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const cli = require('./cli');
const format = require('./format');

/**
 * @typedef {import('./cli').Run} Run
 * @typedef {{cli: string, port: number, limit: number, openOnStart: boolean}} Settings
 */

/** The icon and its colour for each state. The state is also given in words. */
const ICONS = {
    running: ['sync~spin', 'charts.blue'],
    done: ['pass', 'testing.iconPassed'],
    failed: ['error', 'testing.iconFailed'],
    interrupted: ['debug-stop', 'charts.yellow'],
    queued: ['clock', 'descriptionForeground'],
    unfollowed: ['debug-disconnect', 'charts.purple'],
};

/**
 * The Runs list of the side bar: the most recent runs zernel has recorded.
 * @implements {vscode.TreeDataProvider<Run>}
 */
class RunsView {
    /**
     * @param {() => Settings} settings
     * @param {vscode.LogOutputChannel} output
     */
    constructor(settings, output) {
        this.settings = settings;
        this.output = output;
        /** @type {Run[]} */
        this.runs = [];
        /** When the list was last read, in ms, or 0 for never. */
        this.readAt = 0;
        this.reading = false;
        /** @type {vscode.EventEmitter<void>} */
        this.changed = new vscode.EventEmitter();
        this.onDidChangeTreeData = this.changed.event;
        setStatus('loading');
    }

    /** True while a recorded run is still going. */
    get hasRunning() {
        return this.runs.some((run) => run.state === 'running');
    }

    /**
     * Reads the list again. Calls made while one is under way are dropped:
     * the one under way already brings the news.
     */
    async refresh() {
        if (this.reading) {
            return;
        }
        this.reading = true;
        try {
            this.runs = await cli.listRuns(this.settings().cli, this.settings().limit);
            setStatus(this.runs.length === 0 ? 'empty' : 'listed');
        } catch (error) {
            const kind = error instanceof cli.CliError ? error.kind : 'failed';
            this.output.warn(`Reading the runs failed: ${error instanceof Error ? error.message : String(error)}`);
            // One failed read (zernel busy, a slow disk) does not empty a
            // list that was read before. Anything else does: what is shown
            // must not outlive the command it came from.
            if (kind !== 'failed' || this.runs.length === 0) {
                this.runs = [];
                setStatus(kind === 'missing' ? 'missing' : kind === 'old' ? 'old' : 'error');
            }
        } finally {
            this.reading = false;
            this.readAt = Date.now();
            this.changed.fire();
        }
    }

    /** @param {string} id */
    find(id) {
        return this.runs.find((run) => run.id === id);
    }

    /** @param {Run} run */
    getTreeItem(run) {
        const item = new vscode.TreeItem(run.name, vscode.TreeItemCollapsibleState.None);
        item.id = run.id;
        // Tags come first: they are what the owner of the run called it.
        item.description = [...run.tags, format.runDescription(run)].filter(Boolean).join(' · ');
        const [icon, colour] = ICONS[/** @type {keyof typeof ICONS} */ (run.state)] ?? ['circle-outline', 'descriptionForeground'];
        item.iconPath = new vscode.ThemeIcon(icon, new vscode.ThemeColor(colour));
        item.contextValue = run.state === 'running' ? 'run.running' : run.state === 'unfollowed' ? 'run.unfollowed' : 'run.finished';
        item.tooltip = tooltip(run);
        item.accessibilityInformation = {
            label: [run.name, format.stateLabel(run.state), run.tags.length > 0 ? `tagged ${run.tags.join(', ')}` : '', format.runDescription(run)].filter(Boolean).join(', '),
        };
        item.command = { command: 'zernel.showRun', title: 'Open Run', arguments: [run] };
        return item;
    }

    /** @param {Run} [parent] */
    getChildren(parent) {
        return parent ? [] : this.runs;
    }
}

/** @param {Run} run */
function tooltip(run) {
    const md = new vscode.MarkdownString();
    md.appendMarkdown(`**${escapeMd(run.name)}** · ${format.stateLabel(run.state)}\n\n`);
    /** @type {[string, string][]} */
    const rows = [
        ['Script', run.script ?? ''],
        ['Started', format.dateTime(run.created_at)],
        ['Duration', format.duration(run.duration_secs)],
        ['Git commit', run.git_commit ?? ''],
        ['ID', run.id],
    ];
    for (const [label, value] of rows) {
        if (value) {
            md.appendMarkdown(`${label}: \`${value.replace(/`/g, "'")}\`  \n`);
        }
    }
    return md;
}

/** @param {string} value */
function escapeMd(value) {
    return value.replace(/[\\`*_{}[\]()#+\-.!|<>]/g, '\\$&');
}

/** @param {'loading' | 'listed' | 'empty' | 'missing' | 'old' | 'error'} status */
function setStatus(status) {
    void vscode.commands.executeCommand('setContext', 'zernel.runs', status);
}

module.exports = { RunsView };
