// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const vscode = require('vscode');
const crypto = require('node:crypto');
const assistant = require('./assistant');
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
 * @property {import('./assistant').Step[]} steps the tools the model used for this reply
 *
 * @typedef {Object} Conversation
 * @property {vscode.WebviewPanel} panel
 * @property {Endpoint} endpoint
 * @property {string} model
 * @property {string} system
 * @property {number | null} temperature
 * @property {number | null} maxTokens
 * @property {boolean} tools the model may look at runs, models and data files
 * @property {string} draft put in the box to write in, once
 * @property {Turn[]} turns
 * @property {AbortController | null} writing
 * @property {boolean} ready
 */

const VIEW_TYPE = 'zernel.chat';
/** A reply that is arriving is shown again at most this often, in ms. */
const SHOW_EVERY = 80;
/** Characters of what a tool gave that the page shows. The model gets all of it. */
const STEP_SHOWN = 8000;

/** Conversations with models, each in a tab of its own. */
class ChatPanels {
    /**
     * @param {vscode.ExtensionContext} context
     * @param {(endpoint: Endpoint) => Promise<string | undefined>} keyFor
     * @param {() => Promise<{endpoint: Endpoint, models: string[]}[]>} servers
     * @param {vscode.LogOutputChannel} output
     * @param {import('./toolServer').ToolServer} toolServer zernel's tools, which only read
     */
    constructor(context, keyFor, servers, output, toolServer) {
        this.context = context;
        this.keyFor = keyFor;
        this.servers = servers;
        this.output = output;
        this.toolServer = toolServer;
        /** @type {Set<Conversation>} */
        this.open = new Set();
    }

    /**
     * Opens a new conversation with a model. The model may look at runs,
     * models and data files when it runs on this machine; one somewhere
     * else may only when the user says so on the page, since what the
     * tools give then leaves the machine.
     * @param {Endpoint} endpoint
     * @param {string} model
     * @param {{draft?: string}} [options]
     */
    start(endpoint, model, options = {}) {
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
            tools: chat.place(endpoint.url).local,
            draft: options.draft ?? '',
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
            case 'tools':
                conversation.tools = message.on === true;
                this.show(conversation);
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
        conversation.turns.push({ role: 'user', text: said, note: '', problem: '', pending: false, steps: [] });
        /** @type {Turn} */
        const reply = { role: 'assistant', text: '', note: '', problem: '', pending: true, steps: [] };
        conversation.turns.push(reply);
        const stop = new AbortController();
        conversation.writing = stop;
        this.show(conversation);

        // zernel's tools, when the model may use them. Without them the
        // conversation goes on as before.
        /** @type {import('./assistant').ModelTool[]} */
        let tools = [];
        if (conversation.tools) {
            try {
                tools = assistant.toolsForModel(await this.toolServer.list());
            } catch (error) {
                const why = error instanceof Error ? error.message : String(error);
                this.output.warn(`zernel's tools could not be started: ${why}`);
                reply.steps.push({ name: '', label: "zernel's tools could not be started", result: why, failed: true, pending: false });
            }
        }

        /** @param {boolean} guided @returns {import('./chat').Message[]} */
        const conversationSoFar = (guided) => {
            /** @type {import('./chat').Message[]} */
            const messages = [];
            const system = [guided ? assistant.GUIDE : '', conversation.system.trim()].filter((part) => part !== '');
            if (system.length > 0) {
                messages.push({ role: 'system', content: system.join('\n\n') });
            }
            for (const turn of conversation.turns) {
                // A reply that failed or is not written yet is not part of
                // what the model is told was said. What tools gave in
                // earlier replies is not sent again: the model can look
                // again, and a small model has little room.
                if (turn !== reply && turn.problem === '' && turn.text !== '') {
                    messages.push({ role: turn.role, content: turn.text });
                }
            }
            return messages;
        };

        let shownAt = 0;
        const key = await this.keyFor(conversation.endpoint);
        /** @type {(messages: any[], offered: any[] | undefined) => Promise<import('./chat').Reply>} */
        const send = (messages, offered) => {
            // Each round is a reply of its own: what is shown is the one
            // being written.
            reply.text = '';
            return chat.send({
                endpoint: conversation.endpoint,
                model: conversation.model,
                key,
                messages,
                tools: offered,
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
        };
        const talk = (/** @type {import('./assistant').ModelTool[]} */ offered) =>
            assistant.converse({
                send,
                call: (name, args) => this.toolServer.call(name, args, stop.signal),
                messages: conversationSoFar(offered.length > 0),
                tools: offered,
                steps: reply.steps,
                onStep: () => this.showTurn(conversation, reply),
                stopped: () => stop.signal.aborted,
            });

        try {
            let refused = '';
            let outcome;
            try {
                outcome = await talk(tools);
            } catch (error) {
                if (!(error instanceof chat.ChatError && error.kind === 'tools' && tools.length > 0)) {
                    throw error;
                }
                // The model or its server takes no tools: it answers
                // without looking anything up, and says so.
                refused = 'answered without zernel\'s tools: this model or its server does not take tools';
                this.output.info(`${conversation.model} took no tools: ${error.message}`);
                outcome = await talk([]);
            }
            const result = outcome.reply;
            reply.text = result.text;
            reply.note = [refused, chat.summary(result)].filter((part) => part !== '').join(' · ');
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
            // Looking was allowed for where messages went before, not for
            // a server somewhere else.
            if (!chat.place(picked.endpoint.url).local) {
                conversation.tools = false;
            }
            this.show(conversation);
        }
    }

    /** @param {Conversation} conversation */
    show(conversation) {
        if (!conversation.ready) {
            return;
        }
        conversation.panel.title = conversation.model;
        const at = chat.place(conversation.endpoint.url);
        void conversation.panel.webview.postMessage({
            type: 'conversation',
            model: conversation.model,
            server: conversation.endpoint.name,
            destination: chat.destination(conversation.endpoint),
            local: at.local,
            system: conversation.system,
            temperature: conversation.temperature,
            maxTokens: conversation.maxTokens,
            tools: conversation.tools,
            toolsHint: at.local
                ? "It asks zernel's tool server, which only reads, and shows what it looked at. Nothing leaves this machine."
                : `What the tools give, such as settings, results, lines of logs and rows of data, is sent to ${at.host} with your messages.`,
            draft: conversation.draft,
            writing: conversation.writing !== null,
            turns: conversation.turns.map(turnForPage),
        });
        // The draft goes in the box once, not again on every change.
        conversation.draft = '';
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
        steps: turn.steps.map((step) => ({
            label: step.label,
            result: step.result.length > STEP_SHOWN ? `${step.result.slice(0, STEP_SHOWN)}\n(The rest is not shown here. The model was given all of it.)` : step.result,
            failed: step.failed,
            pending: step.pending,
        })),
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
