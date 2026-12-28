// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const cli = require('./cli');
const { describe, account } = require('./machineWords');

/**
 * @typedef {import('./cli').Machine} Machine
 */

/**
 * The Machines list of the side bar: the hosts of ~/.ssh/config, with what
 * the last check of each found.
 * @implements {vscode.TreeDataProvider<Machine>}
 */
class MachinesView {
    /** @param {() => string} binary */
    constructor(binary) {
        this.binary = binary;
        /** @type {Machine[]} */
        this.machines = [];
        /** @type {string | null} */
        this.problem = null;
        /** @type {Set<string>} */
        this.checking = new Set();
        /** @type {vscode.EventEmitter<void>} */
        this.changed = new vscode.EventEmitter();
        this.onDidChangeTreeData = this.changed.event;
        /** @type {Promise<void> | null} */
        this.reading = null;
    }

    /** Reads the list again. Calls made while it is being read wait for it. */
    refresh() {
        this.reading ??= (async () => {
            try {
                this.machines = await cli.listMachines(this.binary());
                this.problem = null;
            } catch (error) {
                this.machines = [];
                this.problem = error instanceof Error ? error.message : String(error);
            } finally {
                this.reading = null;
                void vscode.commands.executeCommand('setContext', 'zernel.machines', this.machines.length > 0 ? 'listed' : 'none');
                this.changed.fire();
            }
        })();
        return this.reading;
    }

    /**
     * Checks a machine and shows what was found.
     * @param {string} name
     */
    async check(name) {
        this.checking.add(name);
        this.changed.fire();
        try {
            const machine = await cli.checkMachine(this.binary(), name);
            const at = this.machines.findIndex((m) => m.name === name);
            if (at >= 0) {
                this.machines[at] = machine;
            }
            return machine;
        } finally {
            this.checking.delete(name);
            this.changed.fire();
        }
    }

    /** @param {string} name */
    find(name) {
        return this.machines.find((machine) => machine.name === name) ?? null;
    }

    /** @param {Machine} machine */
    getTreeItem(machine) {
        const item = new vscode.TreeItem(machine.name, vscode.TreeItemCollapsibleState.None);
        item.id = machine.name;
        const checked = machine.checked;
        const usable = checked !== null && checked.reachable && !checked.problem && !checked.pythonMissing;
        if (this.checking.has(machine.name)) {
            item.description = 'checking…';
            item.iconPath = new vscode.ThemeIcon('loading~spin');
        } else {
            item.description = describe(machine);
            if (checked === null) {
                item.iconPath = new vscode.ThemeIcon('vm-outline');
            } else if (usable) {
                item.iconPath = new vscode.ThemeIcon(machine.postQuantum ? 'vm-active' : 'vm');
            } else {
                item.iconPath = new vscode.ThemeIcon('warning', new vscode.ThemeColor('list.warningForeground'));
            }
        }
        item.tooltip = new vscode.MarkdownString().appendText(account(machine));
        const key = checked?.problemCode === 'unknown-host-key' ? '.unknownKey' : '';
        item.contextValue = `machine${usable ? '.usable' : ''}${key}`;
        // A click does what the machine needs next, if anything.
        if (checked === null) {
            item.command = { command: 'zernel.machines.check', title: 'Check Machine', arguments: [machine] };
        } else if (checked.problemCode === 'unknown-host-key') {
            item.command = { command: 'zernel.machines.trust', title: 'Trust Host Key', arguments: [machine] };
        }
        return item;
    }

    getChildren() {
        return this.machines;
    }
}

module.exports = { MachinesView, describe, account };
