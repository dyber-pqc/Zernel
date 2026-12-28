// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const gpu = require('./gpu');
const format = require('./format');

/**
 * @typedef {import('./gpu').Telemetry} Telemetry
 * @typedef {import('./gpu').Gpu} Gpu
 * @typedef {import('./runsView').Settings} Settings
 * @typedef {{kind: 'gpu', gpu: Gpu, simulated: boolean} | {kind: 'note', text: string, detail: string, icon: string}} Row
 */

/**
 * The GPU memory list of the side bar, and the entry in the status bar.
 * @implements {vscode.TreeDataProvider<Row>}
 */
class GpuView {
    /** @param {() => Settings} settings */
    constructor(settings) {
        this.settings = settings;
        /** @type {Telemetry} */
        this.telemetry = gpu.OFF;
        this.readAt = 0;
        this.reading = false;
        /** @type {vscode.EventEmitter<void>} */
        this.changed = new vscode.EventEmitter();
        this.onDidChangeTreeData = this.changed.event;
        this.status = vscode.window.createStatusBarItem('zernel.gpu', vscode.StatusBarAlignment.Right, 90);
        this.status.name = 'Zernel GPU memory';
        this.status.command = 'zernel.gpus.focus';
        setStatus('loading');
    }

    dispose() {
        this.status.dispose();
        this.changed.dispose();
    }

    async refresh() {
        if (this.reading) {
            return;
        }
        this.reading = true;
        try {
            const next = await gpu.read(this.settings().port);
            const same = JSON.stringify(next) === JSON.stringify(this.telemetry);
            this.telemetry = next;
            if (!same || this.readAt === 0) {
                // Why there are no figures, when there are none, is said by
                // the welcome texts of the view (package.json): an empty
                // list alone would read as "no memory in use".
                setStatus(next.kind);
                this.changed.fire();
                this.showStatus();
            }
        } finally {
            this.reading = false;
            this.readAt = Date.now();
        }
    }

    /**
     * The status bar shows GPU memory only when there is some to show. On
     * a machine without a GPU it stays out of the way.
     */
    showStatus() {
        const { kind, gpus } = this.telemetry;
        if ((kind !== 'measured' && kind !== 'simulated') || gpus.length === 0) {
            this.status.hide();
            return;
        }
        const used = gpus.reduce((sum, g) => sum + g.usedBytes, 0);
        if (kind === 'simulated') {
            this.status.text = '$(beaker) GPU memory: simulated';
            this.status.tooltip = 'zerneld was started with --simulate. Its figures are invented and do not describe this machine.';
        } else {
            const total = gpus.reduce((sum, g) => sum + (g.totalBytes ?? 0), 0);
            const count = gpus.length > 1 ? ` on ${gpus.length} GPUs` : '';
            this.status.text = `$(chip) GPU memory ${format.memory(used)} of ${format.memory(total)}${count}`;
            this.status.tooltip = 'GPU memory in use on this machine, read from nvidia-smi by zerneld.';
        }
        this.status.show();
    }

    /** @param {Row} row */
    getTreeItem(row) {
        if (row.kind === 'note') {
            const item = new vscode.TreeItem(row.text, vscode.TreeItemCollapsibleState.None);
            item.iconPath = new vscode.ThemeIcon(row.icon);
            item.tooltip = row.detail;
            item.accessibilityInformation = { label: `${row.text}. ${row.detail}` };
            return item;
        }
        const g = row.gpu;
        const item = new vscode.TreeItem(`GPU ${g.id}`, vscode.TreeItemCollapsibleState.None);
        item.id = `gpu-${g.id}`;
        const share = gpu.percent(g);
        if (row.simulated) {
            item.description = `${format.memory(g.usedBytes)} (simulated)`;
            item.iconPath = new vscode.ThemeIcon('beaker');
            item.tooltip = 'An invented figure from zerneld --simulate. It does not describe this machine.';
        } else {
            item.description =
                g.totalBytes && share !== null
                    ? `${format.memory(g.usedBytes)} of ${format.memory(g.totalBytes)} in use · ${share}%`
                    : `${format.memory(g.usedBytes)} in use`;
            // Close to full is worth a look before the next run starts.
            item.iconPath =
                share !== null && share >= 90
                    ? new vscode.ThemeIcon('warning', new vscode.ThemeColor('charts.yellow'))
                    : new vscode.ThemeIcon('chip');
            item.tooltip = 'Memory in use on this GPU, read from nvidia-smi by zerneld.';
        }
        return item;
    }

    /**
     * @param {Row} [parent]
     * @returns {Row[]}
     */
    getChildren(parent) {
        if (parent) {
            return [];
        }
        const { kind, gpus } = this.telemetry;
        if (kind === 'measured' || kind === 'simulated') {
            /** @type {Row[]} */
            const rows = [];
            if (kind === 'simulated') {
                rows.push({
                    kind: 'note',
                    text: 'Simulated: these figures are invented',
                    detail: 'zerneld was started with --simulate. Nothing below describes this machine.',
                    icon: 'warning',
                });
            }
            if (gpus.length === 0) {
                rows.push({
                    kind: 'note',
                    text: 'No GPU reported yet',
                    detail: 'zerneld is running and has not reported a GPU so far.',
                    icon: 'loading~spin',
                });
            }
            for (const g of gpus) {
                rows.push({ kind: 'gpu', gpu: g, simulated: kind === 'simulated' });
            }
            return rows;
        }
        return [];
    }
}

/** @param {Telemetry['kind'] | 'loading'} status */
function setStatus(status) {
    void vscode.commands.executeCommand('setContext', 'zernel.gpus', status);
}

module.exports = { GpuView };
