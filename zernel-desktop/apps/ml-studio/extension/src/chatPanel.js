// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const crypto = require('node:crypto');
const chat = require('./chat');
const markdown = require('./markdown');

/**
 * @typedef {import('./chat').Endpoint} Endpoint
 *
 * @typedef {Object} Turn
 * @property {'user' | 'assistant'} role
 * @property {string} text
 * @property {string} note how the reply went: length, speed
 * @property {string} problem what went wrong, when something did
 * @property {boolean} pending still being written
 *
 * @typedef {Object} Conversation
 * @property {vscode.WebviewPanel} panel
 * @property {Endpoint} endpoint
 * @property {string} model
 * @property {string} system
 * @property {number | null} temperature
 * @property {number | null} maxTokens
 * @property {Turn[]} turns
 * @property {AbortController | null} writing
 * @property {boolean} ready
 */

const VIEW_TYPE = 'zernel.chat';
/** A reply that is arriving is shown again at most this often, in ms. */
const SHOW_EVERY = 80;

/** Conversations with models, each in a tab of its own. */
class ChatPanels {
    /**
     * @param {vscode.ExtensionContext} context
     * @param {(endpoint: Endpoint) => Promise<string | undefined>} keyFor
     * @param {() => Promise<{endpoint: Endpoint, models: string[]}[]>} servers
     * @param {vscode.LogOutputChannel} output
     */
    constructor(context, keyFor, servers, output) {
        this.context = context;
        this.keyFor = keyFor;
        this.servers = servers;
        this.output = output;
        /** @type {Set<Conversation>} */
        this.open = new Set();
    }

    /**
     * Opens a new conversation with a model.
     * @param {Endpoint} endpoint
     * @param {string} model
     */
    start(endpoint, model) {
        const panel = vscode.window.createWebviewPanel(
            VIEW_TYPE,
            model,
            { viewColumn: vscode.ViewColumn.Active },
            {
                enableScripts: true,
                // The conversation lives in this file, but what is typed
                // and not yet sent lives in the page.
                retainContextWhenHidden: true,
                localResourceRoots: [vscode.Uri.joinPath(this.context.extensionUri, 'media')],
            },
        );
        /** @type {Conversation} */
        const conversation = {
            panel,
            endpoint,
            model,
            system: '',
            temperature: null,
            maxTokens: null,
            turns: [],
            writing: null,
            ready: false,
        };
        this.open.add(conversation);
        panel.onDidDispose(() => {
            conversation.writing?.abort();
            this.open.delete(conversation);
        });
        panel.webview.onDidReceiveMessage((message) => this.receive(conversation, message));
        panel.webview.html = this.html(panel.webview);
    }

    /**
     * @param {Conversation} conversation
     * @param {any} message
     */
    receive(conversation, message) {
        switch (message?.type) {
            case 'ready':
                conversation.ready = true;
                this.show(conversation);
                break;
            case 'send':
                if (typeof message.text === 'string') {
                    void this.say(conversation, message.text);
                }
                break;
            case 'stop':
                conversation.writing?.abort();
                break;
            case 'clear':
                conversation.writing?.abort();
                conversation.turns = [];
                this.show(conversation);
                break;
            case 'options':
                conversation.system = typeof message.system === 'string' ? message.system : '';
                conversation.temperature = within(message.temperature, 0, 2);
                conversation.maxTokens = within(message.maxTokens, 1, 1_000_000, true);
                break;
            case 'changeModel':
                void this.changeModel(conversation);
                break;
            case 'copy':
                if (typeof message.text === 'string') {
                    void vscode.env.clipboard.writeText(message.text).then(() => {
                        vscode.window.setStatusBarMessage('Copied', 2000);
                    });
                }
                break;
            default:
                break;
        }
    }

    /**
     * Sends what was typed, with the conversation so far, and shows the
     * reply as it is written.
     * @param {Conversation} conversation
     * @param {string} text
     */
    async say(conversation, text) {
        const said = text.trim();
        if (said === '' || conversation.writing) {
            return;
        }
        conversation.turns.push({ role: 'user', text: said, note: '', problem: '', pending: false });
        /** @type {Turn} */
        const reply = { role: 'assistant', text: '', note: '', problem: '', pending: true };
        conversation.turns.push(reply);
        const stop = new AbortController();
        conversation.writing = stop;
        this.show(conversation);

        /** @type {import('./chat').Message[]} */
        const messages = [];
        if (conversation.system.trim() !== '') {
            messages.push({ role: 'system', content: conversation.system.trim() });
        }
        for (const turn of conversation.turns) {
            // A reply that failed or is not written yet is not part of what
            // the model is told was said.
            if (turn !== reply && turn.problem === '' && turn.text !== '') {
                messages.push({ role: turn.role, content: turn.text });
            }
        }

        let shownAt = 0;
        try {
            const result = await chat.send({
                endpoint: conversation.endpoint,
                model: conversation.model,
                key: await this.keyFor(conversation.endpoint),
                messages,
                temperature: conversation.temperature,
                maxTokens: conversation.maxTokens,
                signal: stop.signal,
                onText: (piece) => {
                    reply.text += piece;
                    if (Date.now() - shownAt >= SHOW_EVERY) {
                        shownAt = Date.now();
                        this.showTurn(conversation, reply);
                    }
                },
            });
            reply.text = result.text;
            reply.note = chat.summary(result);
            if (result.text === '' && result.finish !== 'stopped') {
                reply.problem = 'The model answered with nothing.';
            }
        } catch (error) {
            const stopped = error instanceof chat.ChatError && error.kind === 'stopped';
            reply.problem = stopped ? '' : error instanceof Error ? error.message : String(error);
            reply.note = stopped ? 'stopped' : '';
            if (!stopped) {
                this.output.warn(`Chat with ${conversation.model} failed: ${reply.problem}`);
            }
        } finally {
            reply.pending = false;
            conversation.writing = null;
            this.show(conversation);
        }
    }

    /** @param {Conversation} conversation */
    async changeModel(conversation) {
        const servers = await this.servers();
        const choices = servers.flatMap(({ endpoint, models }) =>
            models.map((model) => ({
                label: model,
                description: endpoint.name,
                detail: chat.destination(endpoint),
                endpoint,
                model,
            })),
        );
        if (choices.length === 0) {
            void vscode.window.showInformationMessage('No model server is answering right now.');
            return;
        }
        const picked = await vscode.window.showQuickPick(choices, {
            title: 'Continue this conversation with',
            placeHolder: 'A model',
            matchOnDescription: true,
        });
        if (picked) {
            conversation.endpoint = picked.endpoint;
            conversation.model = picked.model;
            this.show(conversation);
        }
    }

    /** @param {Conversation} conversation */
    show(conversation) {
        if (!conversation.ready) {
            return;
        }
        conversation.panel.title = conversation.model;
        void conversation.panel.webview.postMessage({
            type: 'conversation',
            model: conversation.model,
            server: conversation.endpoint.name,
            destination: chat.destination(conversation.endpoint),
            local: chat.place(conversation.endpoint.url).local,
            system: conversation.system,
            temperature: conversation.temperature,
            maxTokens: conversation.maxTokens,
            writing: conversation.writing !== null,
            turns: conversation.turns.map(turnForPage),
        });
    }

    /**
     * @param {Conversation} conversation
     * @param {Turn} turn
     */
    showTurn(conversation, turn) {
        if (!conversation.ready) {
            return;
        }
        void conversation.panel.webview.postMessage({
            type: 'turn',
            index: conversation.turns.indexOf(turn),
            turn: turnForPage(turn),
        });
    }

    /** @param {vscode.Webview} webview */
    html(webview) {
        const media = vscode.Uri.joinPath(this.context.extensionUri, 'media');
        const uri = (/** @type {string} */ file) => webview.asWebviewUri(vscode.Uri.joinPath(media, file));
        const nonce = crypto.randomBytes(16).toString('base64');
        // The page loads its own style sheets and script and nothing else.
        // It cannot reach the network: every message to a model goes
        // through the extension.
        const policy = ["default-src 'none'", `style-src ${webview.cspSource}`, `script-src 'nonce-${nonce}'`].join('; ');
        return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="${policy}">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="${uri('page.css')}">
<link rel="stylesheet" href="${uri('chat.css')}">
<title>Chat</title>
</head>
<body class="chat">
<main id="chat"></main>
<script nonce="${nonce}" src="${uri('chat.js')}"></script>
</body>
</html>`;
    }
}

/**
 * A turn as the page shows it: the reply of a model as blocks of plain
 * data (src/markdown.js), what the user typed as it was typed.
 * @param {Turn} turn
 */
function turnForPage(turn) {
    return {
        role: turn.role,
        blocks: turn.role === 'assistant' ? markdown.parse(turn.text) : [{ type: 'paragraph', spans: [{ type: 'text', text: turn.text }] }],
        raw: turn.text,
        note: turn.note,
        problem: turn.problem,
        pending: turn.pending,
    };
}

/**
 * A number typed into the page, if it is one and in range.
 * @param {unknown} value
 * @param {number} low
 * @param {number} high
 * @param {boolean} [whole]
 */
function within(value, low, high, whole = false) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < low || value > high) {
        return null;
    }
    return whole ? Math.floor(value) : value;
}

module.exports = { ChatPanels };
