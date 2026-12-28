// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * What only Ollama can be asked: to fetch a model and to remove one.
 *
 * The chat of ML Studio speaks the API that many model servers share
 * (src/chat.js). Fetching a model is not part of that API, so this file
 * speaks Ollama's own, and only to an Ollama on this machine: a server
 * somewhere else is its owner's to fill.
 *
 * It does not touch the editor, so it is tested with plain Node.
 */

const chat = require('./chat');

/** A model name as Ollama writes them: name, optional owner, optional tag. */
const MODEL_NAME = /^[A-Za-z0-9][A-Za-z0-9._/-]{0,159}(:[A-Za-z0-9][A-Za-z0-9._-]{0,79})?$/;

/** What went wrong, in words fit to show. */
class OllamaError extends Error {
    /**
     * @param {'name' | 'address' | 'unreachable' | 'refused' | 'stopped'} kind
     * @param {string} message
     */
    constructor(kind, message) {
        super(message);
        this.name = 'OllamaError';
        this.kind = kind;
    }
}

/**
 * The address of the server itself, from the address its chat API is under,
 * and only when that is this machine.
 * @param {string} url for example http://127.0.0.1:11434/v1
 * @returns {string | null} for example http://127.0.0.1:11434
 */
function localOrigin(url) {
    try {
        const at = chat.place(url);
        return at.local ? at.origin : null;
    } catch {
        return null;
    }
}

/**
 * The version of the Ollama at an address, or null when what answers there
 * is not Ollama, or nothing answers.
 * @param {string} origin
 * @param {number} [timeoutMs]
 * @returns {Promise<string | null>}
 */
async function version(origin, timeoutMs = 1500) {
    try {
        const response = await fetch(`${origin}/api/version`, { signal: AbortSignal.timeout(timeoutMs), redirect: 'error' });
        if (!response.ok) {
            return null;
        }
        const json = await response.json();
        return typeof json?.version === 'string' && json.version !== '' ? json.version : null;
    } catch {
        return null;
    }
}

/**
 * How far a fetch has come, from the lines Ollama sends while it works.
 * A model comes in several files, each reported with its own totals.
 */
class PullProgress {
    constructor() {
        /** @type {Map<string, {total: number, completed: number}>} */
        this.files = new Map();
        this.status = '';
    }

    /**
     * @param {unknown} line one line of the answer, parsed
     * @returns {{status: string, fraction: number | null, totalBytes: number}}
     */
    take(line) {
        const l = line !== null && typeof line === 'object' ? /** @type {Record<string, unknown>} */ (line) : {};
        if (typeof l.status === 'string') {
            this.status = l.status;
        }
        if (typeof l.digest === 'string' && typeof l.total === 'number' && l.total > 0) {
            const completed = typeof l.completed === 'number' ? Math.min(l.completed, l.total) : 0;
            this.files.set(l.digest, { total: l.total, completed });
        }
        let total = 0;
        let completed = 0;
        for (const file of this.files.values()) {
            total += file.total;
            completed += file.completed;
        }
        return { status: this.status, fraction: total > 0 ? completed / total : null, totalBytes: total };
    }
}

/**
 * @param {unknown} error
 * @param {string} origin
 */
function explain(error, origin) {
    if (error instanceof OllamaError) {
        return error;
    }
    const name = error instanceof Error ? error.name : '';
    if (name === 'AbortError') {
        return new OllamaError('stopped', 'Stopped.');
    }
    return new OllamaError('unreachable', `Ollama at ${origin.replace(/^https?:\/\//, '')} could not be reached.`);
}

/**
 * The reason Ollama gave, from the body of a refusal.
 * @param {number} status
 * @param {string} body
 */
function refusal(status, body) {
    let said = '';
    try {
        const json = JSON.parse(body);
        said = typeof json?.error === 'string' ? json.error : '';
    } catch {
        said = body.trim().split('\n')[0] ?? '';
    }
    said = said.replace(/\s+/g, ' ').trim().slice(0, 300);
    return new OllamaError('refused', said ? `Ollama refused (${status}): ${said}` : `Ollama refused (${status}).`);
}

/**
 * Has an Ollama on this machine fetch a model from its registry.
 * @param {string} origin
 * @param {string} model
 * @param {{signal?: AbortSignal, onProgress?: (at: {status: string, fraction: number | null, totalBytes: number}) => void}} [options]
 * @returns {Promise<void>} resolves when the model is there
 */
async function pull(origin, model, options = {}) {
    if (!MODEL_NAME.test(model)) {
        throw new OllamaError('name', 'That is not the name of a model. An example: smollm2:135m');
    }
    let response;
    try {
        response = await fetch(`${origin}/api/pull`, {
            method: 'POST',
            headers: { 'content-type': 'application/json' },
            body: JSON.stringify({ model, stream: true }),
            signal: options.signal,
            redirect: 'error',
        });
    } catch (error) {
        throw explain(error, origin);
    }
    if (!response.ok || !response.body) {
        throw refusal(response.status, await response.text().catch(() => ''));
    }

    const progress = new PullProgress();
    const decoder = new TextDecoder();
    let rest = '';
    let succeeded = false;
    /** @param {string} raw */
    const takeLine = (raw) => {
        if (raw.trim() === '') {
            return;
        }
        let line;
        try {
            line = JSON.parse(raw);
        } catch {
            return;
        }
        if (typeof line?.error === 'string') {
            throw new OllamaError('refused', `Ollama could not fetch ${model}: ${line.error.replace(/\s+/g, ' ').trim().slice(0, 300)}`);
        }
        const at = progress.take(line);
        succeeded ||= at.status === 'success';
        options.onProgress?.(at);
    };
    try {
        for await (const chunk of /** @type {AsyncIterable<Uint8Array>} */ (/** @type {unknown} */ (response.body))) {
            rest += decoder.decode(chunk, { stream: true });
            for (;;) {
                const end = rest.indexOf('\n');
                if (end === -1) {
                    break;
                }
                takeLine(rest.slice(0, end));
                rest = rest.slice(end + 1);
            }
        }
        takeLine(rest);
    } catch (error) {
        throw explain(error, origin);
    }
    if (!succeeded) {
        throw new OllamaError('refused', `Ollama stopped before ${model} was complete.`);
    }
}

/**
 * Has an Ollama on this machine delete a model it holds.
 * @param {string} origin
 * @param {string} model
 */
async function remove(origin, model) {
    if (!MODEL_NAME.test(model)) {
        throw new OllamaError('name', 'That is not the name of a model.');
    }
    let response;
    try {
        response = await fetch(`${origin}/api/delete`, {
            method: 'DELETE',
            headers: { 'content-type': 'application/json' },
            body: JSON.stringify({ model }),
            signal: AbortSignal.timeout(20000),
            redirect: 'error',
        });
    } catch (error) {
        throw explain(error, origin);
    }
    if (!response.ok) {
        throw refusal(response.status, await response.text().catch(() => ''));
    }
}

/**
 * A size in words, for the progress line.
 * @param {number} bytes
 */
function size(bytes) {
    if (bytes >= 1e9) {
        return `${(bytes / 1e9).toFixed(1)} GB`;
    }
    if (bytes >= 1e6) {
        return `${Math.round(bytes / 1e6)} MB`;
    }
    return `${Math.max(1, Math.round(bytes / 1e3))} kB`;
}

module.exports = { MODEL_NAME, OllamaError, PullProgress, localOrigin, pull, remove, size, version };
