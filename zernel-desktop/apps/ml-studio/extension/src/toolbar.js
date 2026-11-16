// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * The ML Studio buttons along the status bar: the one bar an extension
 * can fill in every window of the editor. Each runs a command that is
 * also in the Command Palette, so nothing here can only be done here.
 *
 * The buttons are plain data so that a test can check them without the
 * editor; `Toolbar` puts them on the bar.
 */

/** @typedef {{id: string, text: string, tooltip: string, command: string}} Button */

/** @type {readonly Button[]} */
const BUTTONS = Object.freeze([
    { id: 'zernel.toolbar.run', text: '$(play) Run', tooltip: 'Run the open Python file as an experiment', command: 'zernel.runFile' },
    { id: 'zernel.toolbar.runs', text: '$(table) Runs', tooltip: 'Open the Runs Table: every run side by side', command: 'zernel.runs.table' },
    { id: 'zernel.toolbar.datasets', text: '$(database) Datasets', tooltip: 'Show the data files of this folder', command: 'zernel.datasets.focus' },
    { id: 'zernel.toolbar.chat', text: '$(comment-discussion) Talk to a Model', tooltip: 'Open a conversation with a model a server offers', command: 'zernel.chat.open' },
    { id: 'zernel.toolbar.tools', text: '$(tools) ML Tools', tooltip: 'Install PyTorch, Ollama and the other tools zernel knows', command: 'zernel.tools.open' },
]);

/** Where on the bar they go: left, after the editor's own items (its count of problems is at 50), in this order. */
const FIRST_PRIORITY = 40;

class Toolbar {
    /**
     * @param {typeof import('vscode')} vscode
     * @param {() => boolean} shown whether the setting asks for the buttons
     */
    constructor(vscode, shown) {
        this.shown = shown;
        this.items = BUTTONS.map((button, i) => {
            const item = vscode.window.createStatusBarItem(button.id, vscode.StatusBarAlignment.Left, FIRST_PRIORITY - i);
            item.name = `Zernel ML Studio: ${button.tooltip}`;
            item.text = button.text;
            item.tooltip = button.tooltip;
            item.command = button.command;
            item.accessibilityInformation = { label: button.tooltip, role: 'button' };
            return item;
        });
        this.update();
    }

    /** Shows or hides the buttons as the setting says. */
    update() {
        for (const item of this.items) {
            if (this.shown()) {
                item.show();
            } else {
                item.hide();
            }
        }
    }

    dispose() {
        for (const item of this.items) {
            item.dispose();
        }
    }
}

module.exports = { BUTTONS, Toolbar };
