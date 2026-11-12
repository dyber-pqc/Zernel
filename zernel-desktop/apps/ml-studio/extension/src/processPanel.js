// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const { spawn } = require('node:child_process');

/**
 * Runs a program in a tab of the terminal panel and says how it ended.
 *
 * The program is started directly with the arguments given: nothing passes
 * through a shell. What it prints is shown as it comes, and the tab stays
 * open afterwards so that it can be read. Ctrl+C in the tab, or closing the
 * tab, stops the program.
 *
 * This is used where the editor's tasks will not do: a task is refused in a
 * folder that is not trusted, and installing a tool for the user has
 * nothing to do with the folder that happens to be open.
 *
 * @param {string} title the name of the tab
 * @param {string} program
 * @param {string[]} args
 * @param {{cwd?: string}} [options]
 * @returns {Promise<number | null>} the exit code, or null when the program
 *   could not be started or was stopped
 */
function runInPanel(title, program, args, options = {}) {
    return new Promise((resolve) => {
        /** @type {vscode.EventEmitter<string>} */
        const write = new vscode.EventEmitter();
        /** @type {import('node:child_process').ChildProcess | null} */
        let child = null;
        let over = false;
        /** @param {number | null} code */
        const finish = (code) => {
            if (!over) {
                over = true;
                resolve(code);
            }
        };
        /** @param {Buffer | string} chunk */
        const show = (chunk) => write.fire(chunk.toString().replace(/\r?\n/g, '\r\n'));

        /** @type {vscode.Pseudoterminal} */
        const pty = {
            onDidWrite: write.event,
            open() {
                write.fire(`\x1b[1m${[program, ...args].join(' ')}\x1b[0m\r\n\r\n`);
                try {
                    child = spawn(program, args, {
                        cwd: options.cwd,
                        // Python tools print as they go when told not to buffer.
                        env: { ...process.env, PYTHONUNBUFFERED: '1' },
                        stdio: ['ignore', 'pipe', 'pipe'],
                    });
                } catch (error) {
                    write.fire(`It could not be started: ${error instanceof Error ? error.message : String(error)}\r\n`);
                    finish(null);
                    return;
                }
                child.stdout?.on('data', show);
                child.stderr?.on('data', show);
                child.on('error', (error) => {
                    write.fire(`It could not be started: ${error.message}\r\n`);
                    finish(null);
                });
                child.on('close', (code) => {
                    const how = code === 0 ? 'Finished.' : code === null ? 'Stopped.' : `It ended with an error (exit code ${code}).`;
                    write.fire(`\r\n${how} This tab can be closed.\r\n`);
                    finish(code);
                });
            },
            close() {
                child?.kill();
                finish(null);
            },
            handleInput(data) {
                if (data === '\x03') {
                    child?.kill('SIGINT');
                }
            },
        };
        const terminal = vscode.window.createTerminal({ name: title, pty, iconPath: new vscode.ThemeIcon('tools') });
        terminal.show(true);
    });
}

module.exports = { runInPanel };
