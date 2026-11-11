// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * Talking to a model server.
 *
 * ML Studio speaks one protocol: the chat completions API that Ollama,
 * vLLM, llama.cpp, LM Studio and most hosted services answer under
 * `<address>/v1`. A model you trained and serve with any of them, a model
 * someone else serves, and a hosted one are all reached the same way.
 *
 * Nothing here touches the editor, so all of it is tested with plain Node
 * against a server that stands in for a model.
 */

/**
 * @typedef {Object} Endpoint
 * @property {string} name what to call it
 * @property {string} url the address the API is under, usually ending in /v1
 *
 * @typedef {Object} Place
 * @property {string} base the address without a trailing slash
 * @property {string} origin scheme, host and port: what a key belongs to
 * @property {string} host host and port, for showing
 * @property {boolean} local true when it is this machine
 * @property {boolean} encrypted true when the connection is HTTPS
 *
 * @typedef {{role: 'system' | 'user' | 'assistant', content: string}} Message
 *
 * @typedef {Object} Reply
 * @property {string} text
 * @property {number | null} promptTokens as the server counted them, if it said
 * @property {number | null} replyTokens
 * @property {number | null} firstMs time until the first piece of the reply
 * @property {number} totalMs
 * @property {string | null} finish why the server stopped: "stop", "length" and so on
 */

/** Where model servers usually listen on the machine they run on. */
const USUAL_PLACES = Object.freeze([
    { name: 'Ollama', url: 'http://127.0.0.1:11434/v1' },
    { name: 'vLLM', url: 'http://127.0.0.1:8000/v1' },
    { name: 'Model server on port 8080', url: 'http://127.0.0.1:8080/v1' },
    { name: 'LM Studio', url: 'http://127.0.0.1:1234/v1' },
]);

/** What went wrong, in words fit to show. */
class ChatError extends Error {
    /**
     * @param {'address' | 'unreachable' | 'refused' | 'answer' | 'stopped'} kind
     * @param {string} message
     */
    constructor(kind, message) {
        super(message);
        this.name = 'ChatError';
        this.kind = kind;
    }
}

/**
 * Checks an address and says where it leads.
 * @param {string} url
 * @returns {Place}
 */
function place(url) {
    /** @type {URL} */
    let parsed;
    try {
        parsed = new URL(String(url).trim());
    } catch {
        throw new ChatError('address', `"${url}" is not an address. An example: http://127.0.0.1:11434/v1`);
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
        throw new ChatError('address', 'The address of a model server starts with http:// or https://');
    }
    if (parsed.username || parsed.password) {
        throw new ChatError('address', 'Leave user names and passwords out of the address. A key is asked for separately and kept apart.');
    }
    const host = parsed.hostname.replace(/^\[|\]$/g, '').toLowerCase();
    const local = host === 'localhost' || host === '::1' || /^127(\.\d{1,3}){3}$/.test(host);
    return {
        base: `${parsed.origin}${parsed.pathname.replace(/\/+$/, '')}`,
        origin: parsed.origin,
        host: parsed.host,
        local,
        encrypted: parsed.protocol === 'https:',
    };
}

/**
 * Where messages go, in a sentence. Shown above every conversation.
 * @param {Endpoint} endpoint
 */
function destination(endpoint) {
    const at = place(endpoint.url);
    if (at.local) {
        return `Messages go to ${endpoint.name} on this machine (${at.host}). Nothing leaves it.`;
    }
    if (at.encrypted) {
        return `Messages are sent to ${at.host} and leave this machine.`;
    }
    return `Messages are sent to ${at.host}, leave this machine, and are not encrypted on the way.`;
}

/**
 * @param {string | undefined} key
 * @returns {Record<string, string>}
 */
function headers(key) {
    /** @type {Record<string, string>} */
    const out = { accept: 'application/json, text/event-stream' };
    if (key) {
        out.authorization = `Bearer ${key}`;
    }
    return out;
}

/**
 * The reason a server gave for refusing, from the body of its answer.
 * @param {number} status
 * @param {string} body
 */
function refusal(status, body) {
    let said = '';
    try {
        const json = JSON.parse(body);
        const error = json && typeof json === 'object' ? json.error : null;
        said = typeof error === 'string' ? error : typeof error?.message === 'string' ? error.message : typeof json?.message === 'string' ? json.message : '';
    } catch {
        said = body.trim().split('\n')[0] ?? '';
    }
    said = said.replace(/\s+/g, ' ').trim().slice(0, 300);
    const what =
        status === 401 || status === 403
            ? 'The server did not accept the key'
            : status === 404
              ? 'The server has no such model or address'
              : status === 429
                ? 'The server is refusing requests for now'
                : 'The server refused';
    return new ChatError('refused', said ? `${what} (${status}): ${said}` : `${what} (${status}).`);
}

/**
 * @param {unknown} error
 * @param {Place} at
 */
function unreachable(error, at) {
    if (error instanceof ChatError) {
        return error;
    }
    const name = error instanceof Error ? error.name : '';
    if (name === 'AbortError') {
        return new ChatError('stopped', 'Stopped.');
    }
    if (name === 'TimeoutError') {
        return new ChatError('unreachable', `${at.host} did not answer in time.`);
    }
    return new ChatError('unreachable', `${at.host} could not be reached. Is a model server running there?`);
}

/**
 * The models a server offers.
 * @param {Endpoint} endpoint
 * @param {{key?: string, timeoutMs?: number}} [options]
 * @returns {Promise<string[]>}
 */
async function listModels(endpoint, options = {}) {
    const at = place(endpoint.url);
    let response;
    try {
        response = await fetch(`${at.base}/models`, {
            headers: headers(options.key),
            signal: AbortSignal.timeout(options.timeoutMs ?? 4000),
            redirect: 'error',
        });
    } catch (error) {
        throw unreachable(error, at);
    }
    const body = await response.text();
    if (!response.ok) {
        throw refusal(response.status, body);
    }
    try {
        const json = JSON.parse(body);
        const list = Array.isArray(json?.data) ? json.data : Array.isArray(json?.models) ? json.models : null;
        if (list) {
            return list
                .map((/** @type {any} */ entry) => (typeof entry === 'string' ? entry : (entry?.id ?? entry?.name)))
                .filter((/** @type {unknown} */ id) => typeof id === 'string' && id !== '')
                .sort();
        }
    } catch {
        // Falls through to the error below.
    }
    throw new ChatError('answer', `${at.host} answered, but not with a list of models. Is the address the one its API is under, usually ending in /v1?`);
}

/**
 * Reads a stream of server-sent events piece by piece.
 * `push` takes text as it arrives and gives the data of every event that
 * is now complete.
 */
class EventStream {
    constructor() {
        this.rest = '';
    }

    /**
     * @param {string} text
     * @returns {string[]}
     */
    push(text) {
        this.rest += text;
        /** @type {string[]} */
        const events = [];
        for (;;) {
            const end = this.rest.search(/\r?\n\r?\n/);
            if (end === -1) {
                break;
            }
            const block = this.rest.slice(0, end);
            this.rest = this.rest.slice(end).replace(/^\r?\n\r?\n/, '');
            const data = block
                .split(/\r?\n/)
                .filter((line) => line.startsWith('data:'))
                .map((line) => line.slice(5).replace(/^ /, ''))
                .join('\n');
            if (data !== '') {
                events.push(data);
            }
        }
        return events;
    }
}

/**
 * Sends a conversation and gives the reply as it is written.
 *
 * @param {Object} request
 * @param {Endpoint} request.endpoint
 * @param {string} request.model
 * @param {Message[]} request.messages
 * @param {string} [request.key]
 * @param {number | null} [request.temperature]
 * @param {number | null} [request.maxTokens]
 * @param {AbortSignal} [request.signal] to stop the reply
 * @param {(piece: string) => void} [request.onText] called with each piece of the reply
 * @returns {Promise<Reply>}
 */
async function send(request) {
    const at = place(request.endpoint.url);
    /** @type {Record<string, unknown>} */
    const body = { model: request.model, messages: request.messages, stream: true };
    if (typeof request.temperature === 'number') {
        body.temperature = request.temperature;
    }
    if (typeof request.maxTokens === 'number') {
        body.max_tokens = request.maxTokens;
    }

    const started = Date.now();
    const post = (/** @type {Record<string, unknown>} */ payload) =>
        fetch(`${at.base}/chat/completions`, {
            method: 'POST',
            headers: { ...headers(request.key), 'content-type': 'application/json' },
            body: JSON.stringify(payload),
            signal: request.signal,
            redirect: 'error',
        });

    let response;
    try {
        // Asking for token counts is an addition some servers do not know.
        // One that refuses the request because of it is asked again without.
        response = await post({ ...body, stream_options: { include_usage: true } });
        if (response.status === 400 || response.status === 422) {
            const said = await response.text();
            if (!/stream_options|include_usage|unknown|unrecognized|extra|not permitted|unexpected/i.test(said)) {
                throw refusal(response.status, said);
            }
            response = await post(body);
        }
    } catch (error) {
        throw unreachable(error, at);
    }
    if (!response.ok) {
        throw refusal(response.status, await response.text().catch(() => ''));
    }

    /** @type {Reply} */
    const reply = { text: '', promptTokens: null, replyTokens: null, firstMs: null, totalMs: 0, finish: null };
    const add = (/** @type {unknown} */ piece) => {
        if (typeof piece !== 'string' || piece === '') {
            return;
        }
        if (reply.firstMs === null) {
            reply.firstMs = Date.now() - started;
        }
        reply.text += piece;
        request.onText?.(piece);
    };
    /** @param {any} json */
    const take = (json) => {
        if (json === null || typeof json !== 'object') {
            return;
        }
        if (json.error) {
            const said = typeof json.error === 'string' ? json.error : (json.error.message ?? 'no reason given');
            throw new ChatError('refused', `The server stopped with an error: ${String(said).slice(0, 300)}`);
        }
        const choice = Array.isArray(json.choices) ? json.choices[0] : null;
        if (choice) {
            add(choice.delta?.content ?? choice.message?.content);
            if (typeof choice.finish_reason === 'string') {
                reply.finish = choice.finish_reason;
            }
        }
        if (json.usage && typeof json.usage === 'object') {
            reply.promptTokens = Number.isFinite(json.usage.prompt_tokens) ? json.usage.prompt_tokens : reply.promptTokens;
            reply.replyTokens = Number.isFinite(json.usage.completion_tokens) ? json.usage.completion_tokens : reply.replyTokens;
        }
    };

    try {
        const kind = response.headers.get('content-type') ?? '';
        if (!response.body || kind.includes('application/json')) {
            // A server that does not stream answers in one piece.
            take(JSON.parse(await response.text()));
        } else {
            const events = new EventStream();
            const decoder = new TextDecoder();
            const reader = response.body.getReader();
            for (;;) {
                const { done, value } = await reader.read();
                const text = done ? decoder.decode() + '\n\n' : decoder.decode(value, { stream: true });
                for (const data of events.push(text)) {
                    if (data.trim() === '[DONE]') {
                        continue;
                    }
                    let json;
                    try {
                        json = JSON.parse(data);
                    } catch {
                        continue;
                    }
                    take(json);
                }
                if (done) {
                    break;
                }
            }
        }
    } catch (error) {
        if (error instanceof ChatError) {
            throw error;
        }
        if (error instanceof Error && error.name === 'AbortError') {
            // Stopped on purpose: what was written so far is the reply.
            reply.finish = 'stopped';
        } else if (error instanceof SyntaxError) {
            throw new ChatError('answer', `${at.host} answered with something that is not a chat reply.`);
        } else {
            throw new ChatError('unreachable', `The connection to ${at.host} was lost before the reply was complete.`);
        }
    }
    reply.totalMs = Date.now() - started;
    return reply;
}

/**
 * How a reply went, in a line: its length and speed, as far as the server
 * said. Nothing is estimated: without a token count from the server there
 * is no token count here.
 * @param {Reply} reply
 */
function summary(reply) {
    const seconds = (/** @type {number} */ ms) => `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)} s`;
    const parts = [];
    if (reply.replyTokens !== null && reply.replyTokens > 0) {
        const writing = reply.totalMs - (reply.firstMs ?? 0);
        let line = `${reply.replyTokens.toLocaleString('en-US')} tokens in ${seconds(reply.totalMs)}`;
        if (writing > 200) {
            line += ` (${Math.round(reply.replyTokens / (writing / 1000))} a second)`;
        }
        parts.push(line);
    } else {
        parts.push(seconds(reply.totalMs));
    }
    if (reply.firstMs !== null) {
        parts.push(`first word after ${seconds(reply.firstMs)}`);
    }
    if (reply.finish === 'length') {
        parts.push('cut off at the token limit');
    } else if (reply.finish === 'stopped') {
        parts.push('stopped');
    }
    return parts.join(' · ');
}

/**
 * Looks for model servers: the usual places on this machine, and the ones
 * set up by hand. One that does not answer is left out unless it was set
 * up by hand, in which case it is listed with the reason.
 *
 * @param {Endpoint[]} configured
 * @param {(endpoint: Endpoint) => Promise<string | undefined>} keyFor
 * @param {{timeoutMs?: number, usual?: readonly Endpoint[]}} [options]
 * @returns {Promise<{endpoint: Endpoint, configured: boolean, models: string[], problem: string | null}[]>}
 */
async function discover(configured, keyFor, options = {}) {
    /** @type {Map<string, {endpoint: Endpoint, configured: boolean}>} */
    const wanted = new Map();
    for (const endpoint of configured) {
        try {
            wanted.set(place(endpoint.url).base, { endpoint, configured: true });
        } catch {
            // An address that is not one is reported below.
            wanted.set(`invalid:${endpoint.url}`, { endpoint, configured: true });
        }
    }
    for (const endpoint of options.usual ?? USUAL_PLACES) {
        const base = place(endpoint.url).base;
        if (!wanted.has(base)) {
            wanted.set(base, { endpoint, configured: false });
        }
    }
    const found = await Promise.all(
        [...wanted.values()].map(async ({ endpoint, configured: byHand }) => {
            try {
                const key = byHand ? await keyFor(endpoint) : undefined;
                const models = await listModels(endpoint, { key, timeoutMs: options.timeoutMs ?? (byHand ? 4000 : 1200) });
                return { endpoint, configured: byHand, models, problem: null };
            } catch (error) {
                return { endpoint, configured: byHand, models: [], problem: error instanceof Error ? error.message : String(error) };
            }
        }),
    );
    return found.filter((entry) => entry.configured || entry.problem === null);
}

module.exports = { ChatError, EventStream, USUAL_PLACES, destination, discover, listModels, place, refusal, send, summary };
