// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const { spawn } = require('node:child_process');

/**
 * Talking to `zernel mcp`, the tool server of zernel, as a client of the
 * Model Context Protocol: JSON-RPC 2.0, one message per line on its
 * standard input and output.
 *
 * The server is started the first time a tool is wanted and kept for the
 * next conversation. If it ends, the next call starts it again. Its tools
 * only read: what is recorded about runs, saved models and data files.
 *
 * Nothing here touches the editor, so it is tested with plain Node against
 * a server that stands in for zernel.
 */

/** The version of the protocol asked for. zernel answers in it. */
const PROTOCOL = '2025-11-25';
/** How long starting the server and listing its tools may take, in ms. */
const START_MS = 20_000;
/** How long one tool may take, in ms. Summarising a large data file is slow. */
const CALL_MS = 180_000;
/** Lines of what the server wrote on its error output that are kept, to say why it ended. */
const KEPT_ERROR_LINES = 20;

/**
 * @typedef {Object} ListedTool
 * @property {string} name
 * @property {string} description
 * @property {Record<string, unknown>} inputSchema
 *
 * @typedef {Object} ToolAnswer
 * @property {string} text what the tool gave, for the model
 * @property {boolean} isError true when the tool could not do what was asked
 */

/** What went wrong with the server itself, in words fit to show. */
class ToolError extends Error {
    /**
     * @param {'start' | 'ended' | 'timeout' | 'protocol' | 'stopped'} kind
     * @param {string} message
     */
    constructor(kind, message) {
        super(message);
        this.name = 'ToolError';
        this.kind = kind;
    }
}

class ToolServer {
    /**
     * @param {() => {command: string, args: string[], cwd?: string}} how how to start it, asked again at each start
     * @param {{log?: (line: string) => void, version?: string, startMs?: number, callMs?: number}} [options]
     */
    constructor(how, options = {}) {
        this.how = how;
        this.log = options.log ?? (() => {});
        this.version = options.version ?? '0';
        this.startMs = options.startMs ?? START_MS;
        this.callMs = options.callMs ?? CALL_MS;
        /** @type {import('node:child_process').ChildProcessWithoutNullStreams | null} */
        this.child = null;
        /** @type {Promise<ListedTool[]> | null} */
        this.starting = null;
        /** @type {Map<number, {resolve: (value: any) => void, reject: (error: Error) => void, timer: NodeJS.Timeout}>} */
        this.pending = new Map();
        this.next = 1;
        this.rest = '';
        /** @type {string[]} */
        this.errorLines = [];
        /** @type {ListedTool[]} */
        this.tools = [];
    }

    /**
     * The tools the server offers, starting it if it is not running.
     * @returns {Promise<ListedTool[]>}
     */
    list() {
        if (!this.starting) {
            this.starting = this.open().catch((error) => {
                this.stop();
                throw error;
            });
        }
        return this.starting;
    }

    /** @returns {Promise<ListedTool[]>} */
    async open() {
        const { command, args, cwd } = this.how();
        this.errorLines = [];
        this.rest = '';
        const child = spawn(command, args, { cwd, stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true });
        this.child = child;
        child.stdout.setEncoding('utf8');
        child.stdout.on('data', (/** @type {string} */ text) => this.take(text));
        child.stderr.setEncoding('utf8');
        child.stderr.on('data', (/** @type {string} */ text) => {
            for (const line of text.split(/\r?\n/)) {
                if (line.trim() !== '') {
                    this.errorLines.push(line.trim());
                    this.log(line.trim());
                }
            }
            this.errorLines = this.errorLines.slice(-KEPT_ERROR_LINES);
        });
        child.stdin.on('error', () => {
            // A server that has ended cannot be written to: its end is
            // reported below.
        });
        child.on('error', (/** @type {NodeJS.ErrnoException} */ error) => {
            const why =
                error.code === 'ENOENT'
                    ? `${command} was not found. Is zernel installed, or is the setting Zernel: Cli Path right?`
                    : `${command} could not be started: ${error.message}`;
            this.ended(child, new ToolError('start', why));
        });
        child.on('exit', (code, signal) => {
            const said = this.errorLines.find((line) => /error|unrecognized|not found/i.test(line)) ?? this.errorLines[0] ?? '';
            const how = signal ? `was ended (${signal})` : `ended with exit code ${code}`;
            let why = `zernel's tool server ${how}.`;
            if (/unrecognized subcommand|unexpected argument|invalid subcommand/i.test(said)) {
                why = 'This zernel has no tool server (zernel mcp): it is older than ML Studio needs.';
            } else if (said) {
                why += ` It said: ${said}`;
            }
            this.ended(child, new ToolError('ended', why));
        });

        await this.request('initialize', {
            protocolVersion: PROTOCOL,
            capabilities: {},
            clientInfo: { name: 'zernel-ml-studio', title: 'Zernel ML Studio', version: this.version },
        }, this.startMs);
        this.notify('notifications/initialized', {});
        const listed = await this.request('tools/list', {}, this.startMs);
        const tools = Array.isArray(listed?.tools) ? listed.tools : [];
        this.tools = tools
            .filter((/** @type {any} */ tool) => tool && typeof tool.name === 'string' && /^[A-Za-z0-9_-]{1,64}$/.test(tool.name))
            .map((/** @type {any} */ tool) => ({
                name: tool.name,
                description: typeof tool.description === 'string' ? tool.description : '',
                inputSchema: tool.inputSchema && typeof tool.inputSchema === 'object' ? tool.inputSchema : { type: 'object', properties: {} },
            }));
        return this.tools;
    }

    /**
     * Calls a tool.
     * @param {string} name
     * @param {Record<string, unknown>} args
     * @param {AbortSignal} [signal] to stop waiting for it
     * @returns {Promise<ToolAnswer>}
     */
    async call(name, args, signal) {
        await this.list();
        const result = await this.request('tools/call', { name, arguments: args }, this.callMs, signal);
        const content = Array.isArray(result?.content) ? result.content : [];
        const text = content
            .filter((/** @type {any} */ item) => item?.type === 'text' && typeof item.text === 'string')
            .map((/** @type {any} */ item) => item.text)
            .join('\n');
        return { text: text || '(The tool gave nothing.)', isError: result?.isError === true };
    }

    /**
     * Sends a request and waits for its answer.
     * @param {string} method
     * @param {Record<string, unknown>} params
     * @param {number} timeoutMs
     * @param {AbortSignal} [signal]
     * @returns {Promise<any>}
     */
    request(method, params, timeoutMs, signal) {
        const child = this.child;
        if (!child) {
            return Promise.reject(new ToolError('ended', "zernel's tool server is not running."));
        }
        const id = this.next++;
        return new Promise((resolve, reject) => {
            if (signal?.aborted) {
                reject(new ToolError('stopped', 'Stopped.'));
                return;
            }
            const timer = setTimeout(() => {
                this.pending.delete(id);
                reject(new ToolError('timeout', `zernel's tool server did not answer ${method} within ${Math.round(timeoutMs / 1000)} s.`));
            }, timeoutMs);
            const onAbort = () => {
                if (this.pending.delete(id)) {
                    clearTimeout(timer);
                    this.notify('notifications/cancelled', { requestId: id, reason: 'Stopped by the user' });
                    reject(new ToolError('stopped', 'Stopped.'));
                }
            };
            signal?.addEventListener('abort', onAbort, { once: true });
            this.pending.set(id, {
                resolve: (value) => {
                    signal?.removeEventListener('abort', onAbort);
                    resolve(value);
                },
                reject: (error) => {
                    signal?.removeEventListener('abort', onAbort);
                    reject(error);
                },
                timer,
            });
            this.write({ jsonrpc: '2.0', id, method, params });
        });
    }

    /**
     * @param {string} method
     * @param {Record<string, unknown>} params
     */
    notify(method, params) {
        this.write({ jsonrpc: '2.0', method, params });
    }

    /** @param {unknown} message */
    write(message) {
        if (this.child && this.child.stdin.writable) {
            this.child.stdin.write(`${JSON.stringify(message)}\n`);
        }
    }

    /**
     * Takes what the server wrote, a line per message.
     * @param {string} text
     */
    take(text) {
        this.rest += text;
        for (;;) {
            const end = this.rest.indexOf('\n');
            if (end === -1) {
                break;
            }
            const line = this.rest.slice(0, end).trim();
            this.rest = this.rest.slice(end + 1);
            if (line === '') {
                continue;
            }
            let message;
            try {
                message = JSON.parse(line);
            } catch {
                this.log(`Not a message of the protocol: ${line.slice(0, 200)}`);
                continue;
            }
            if (message && typeof message === 'object' && typeof message.method === 'string') {
                if (message.id !== undefined) {
                    // This client offers the server nothing to ask for.
                    this.write({ jsonrpc: '2.0', id: message.id, error: { code: -32601, message: 'Method not found' } });
                }
                continue;
            }
            const waiting = typeof message?.id === 'number' ? this.pending.get(message.id) : undefined;
            if (!waiting) {
                continue;
            }
            this.pending.delete(message.id);
            clearTimeout(waiting.timer);
            if (message.error) {
                const said = typeof message.error.message === 'string' ? message.error.message : 'no reason given';
                waiting.reject(new ToolError('protocol', `zernel's tool server refused: ${said}`));
            } else {
                waiting.resolve(message.result);
            }
        }
    }

    /**
     * The server is gone: everything waiting for it fails with `error`, and
     * the next call starts it again.
     * @param {import('node:child_process').ChildProcess} child
     * @param {ToolError} error
     */
    ended(child, error) {
        if (this.child !== child) {
            return;
        }
        this.child = null;
        this.starting = null;
        for (const [id, waiting] of this.pending) {
            clearTimeout(waiting.timer);
            waiting.reject(error);
            this.pending.delete(id);
        }
    }

    /** Ends the server, if it runs. */
    stop() {
        const child = this.child;
        if (child) {
            this.ended(child, new ToolError('ended', "zernel's tool server was stopped."));
            child.stdin.end();
            child.kill();
        }
        this.starting = null;
    }

    dispose() {
        this.stop();
    }
}

module.exports = { PROTOCOL, ToolError, ToolServer };
