// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const cli = require('./cli');

/**
 * @typedef {import('./cli').Tool} Tool
 * @typedef {import('./cli').Tools} Tools
 */

/**
 * What is known about the ML tools of this user: what `zernel install`
 * knows, which of it is installed, and which tool is being worked on.
 *
 * It decides nothing itself. `zernel install --list --json` says what
 * there is and in which state, and `zernel install` does the work
 * (extension.js starts it and shows what it prints). The ML tools page
 * (src/toolsPanel.js) shows what is held here.
 */
class ToolsView {
    /**
     * @param {() => {cli: string}} settings
     * @param {vscode.LogOutputChannel} output
     */
    constructor(settings, output) {
        this.settings = settings;
        this.output = output;
        /** @type {Tools | null} */
        this.found = null;
        /** Why there is nothing to show, when there is not. @type {'loading' | 'listed' | 'missing' | 'old' | 'error'} */
        this.status = 'loading';
        /** The tool being installed or removed just now, by name. @type {string | null} */
        this.busy = null;
        this.readAt = 0;
        /** @type {Promise<void> | null} */
        this.reading = null;
        /** @type {vscode.EventEmitter<void>} */
        this.changed = new vscode.EventEmitter();
        this.onDidChange = this.changed.event;
    }

    /** Asks zernel again. Calls made while it is being asked wait for that answer. */
    refresh() {
        this.reading ??= (async () => {
            try {
                this.found = await cli.listTools(this.settings().cli);
                this.status = 'listed';
            } catch (error) {
                this.found = null;
                const kind = error instanceof cli.CliError ? error.kind : 'failed';
                this.status = kind === 'missing' ? 'missing' : kind === 'old' ? 'old' : 'error';
                if (kind !== 'missing') {
                    this.output.warn(`The ML tools could not be listed: ${error instanceof Error ? error.message : String(error)}`);
                }
            } finally {
                this.reading = null;
                this.readAt = Date.now();
                this.changed.fire();
            }
        })();
        return this.reading;
    }

    /** @param {string | null} name */
    setBusy(name) {
        this.busy = name;
        this.changed.fire();
    }

    /** @param {string} name */
    find(name) {
        return this.found?.tools.find((tool) => tool.name === name) ?? null;
    }

    /** What to say in place of the list when there is none. */
    problem() {
        switch (this.status) {
            case 'loading':
                return 'Asking zernel which ML tools are installed.';
            case 'missing':
                return 'The zernel command was not found on this machine. ML tools are installed by zernel install, so there is nothing to list without it.';
            case 'old':
                return 'The zernel command on this machine is older than ML Studio needs: it cannot list its tools as JSON. Update Zernel.';
            default:
                return 'The ML tools could not be listed. The reason is in the Zernel ML Studio output.';
        }
    }
}

module.exports = { ToolsView };
