// Copyright (C) 2026 Dyber, Inc.
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const ollama = require('../src/ollama');

/**
 * A stand-in for Ollama's own API. It holds no model and fetches nothing:
 * it answers the way Ollama does, so that the reading can be tested.
 * @param {(request: http.IncomingMessage, body: string, response: http.ServerResponse) => void} answer
 */
async function standIn(answer) {
    const server = http.createServer((request, response) => {
        let body = '';
        request.on('data', (chunk) => (body += chunk));
        request.on('end', () => answer(request, body, response));
    });
    await new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(undefined)));
    const { port } = /** @type {import('node:net').AddressInfo} */ (server.address());
    return { origin: `http://127.0.0.1:${port}`, close: () => new Promise((resolve) => server.close(() => resolve(undefined))) };
}

test('only a server on this machine has an address to fetch models at', () => {
    assert.equal(ollama.localOrigin('http://127.0.0.1:11434/v1'), 'http://127.0.0.1:11434');
    assert.equal(ollama.localOrigin('http://localhost:11434/v1/'), 'http://localhost:11434');
    assert.equal(ollama.localOrigin('http://192.168.1.20:11434/v1'), null);
    assert.equal(ollama.localOrigin('https://models.example.com/v1'), null);
    assert.equal(ollama.localOrigin('not an address'), null);
});

test('model names are the ones Ollama writes, and nothing else', () => {
    for (const good of ['smollm2:135m', 'llama3.2', 'library/qwen2.5:0.5b', 'hf.co/user/model-GGUF:Q4_K_M']) {
        assert.ok(ollama.MODEL_NAME.test(good), good);
    }
    for (const bad of ['', ' smollm2', 'a b', '-rf', 'model:', 'x;y', 'model:tag:again', '../etc']) {
        assert.ok(!ollama.MODEL_NAME.test(bad), bad);
    }
    assert.ok(!ollama.MODEL_NAME.test('.hidden'));
});

test('what answers is taken for Ollama only when it states a version', async () => {
    const real = await standIn((request, _body, response) => {
        response.setHeader('content-type', 'application/json');
        response.end(request.url === '/api/version' ? '{"version":"0.40.16"}' : '{}');
    });
    const other = await standIn((_request, _body, response) => {
        response.statusCode = 404;
        response.end('not found');
    });
    try {
        assert.equal(await ollama.version(real.origin), '0.40.16');
        assert.equal(await ollama.version(other.origin), null);
        assert.equal(await ollama.version('http://127.0.0.1:9'), null);
    } finally {
        await real.close();
        await other.close();
    }
});

test('the progress of a fetch adds up the files of the model', () => {
    const progress = new ollama.PullProgress();
    assert.deepEqual(progress.take({ status: 'pulling manifest' }), { status: 'pulling manifest', fraction: null, totalBytes: 0 });
    assert.equal(progress.take({ status: 'pulling aaa', digest: 'sha256:aaa', total: 300, completed: 30 }).fraction, 0.1);
    const both = progress.take({ status: 'pulling bbb', digest: 'sha256:bbb', total: 100, completed: 100 });
    assert.equal(both.totalBytes, 400);
    assert.equal(both.fraction, 130 / 400);
    // A later line for the same file replaces the earlier one, and never counts more than the file holds.
    assert.equal(progress.take({ status: 'pulling aaa', digest: 'sha256:aaa', total: 300, completed: 900 }).fraction, 1);
    assert.equal(progress.take('nonsense').status, 'pulling aaa');
});

test('a fetch is followed line by line to its success', async () => {
    /** @type {any} */
    let asked = null;
    const server = await standIn((request, body, response) => {
        asked = { method: request.method, url: request.url, body: JSON.parse(body) };
        response.setHeader('content-type', 'application/x-ndjson');
        // Lines arrive in pieces that do not end where lines end.
        response.write('{"status":"pulling manifest"}\n{"status":"pulling aaa","digest":"sha256:aaa","to');
        response.write('tal":200,"completed":50}\n');
        response.write('{"status":"pulling aaa","digest":"sha256:aaa","total":200,"completed":200}\n{"status":"success"}');
        response.end();
    });
    /** @type {(number | null)[]} */
    const seen = [];
    try {
        await ollama.pull(server.origin, 'smollm2:135m', { onProgress: (at) => seen.push(at.fraction) });
    } finally {
        await server.close();
    }
    assert.deepEqual(asked, { method: 'POST', url: '/api/pull', body: { model: 'smollm2:135m', stream: true } });
    assert.deepEqual(seen, [null, 0.25, 1, 1]);
});

test('a fetch that Ollama gives up on is an error with its reason', async () => {
    const server = await standIn((_request, _body, response) => {
        response.write('{"status":"pulling manifest"}\n');
        response.end('{"error":"pull model manifest: file does not exist"}\n');
    });
    try {
        await assert.rejects(ollama.pull(server.origin, 'no-such-model'), (error) => error instanceof ollama.OllamaError && error.kind === 'refused' && /file does not exist/.test(error.message));
    } finally {
        await server.close();
    }
});

test('a fetch that ends without success is not taken for done', async () => {
    const server = await standIn((_request, _body, response) => {
        response.end('{"status":"pulling manifest"}\n');
    });
    try {
        await assert.rejects(ollama.pull(server.origin, 'smollm2:135m'), /stopped before smollm2:135m was complete/);
    } finally {
        await server.close();
    }
});

test('a name that is not a model name is refused before anything is sent', async () => {
    let asked = false;
    const server = await standIn((_request, _body, response) => {
        asked = true;
        response.end('{"status":"success"}');
    });
    try {
        await assert.rejects(ollama.pull(server.origin, 'two words'), (error) => error instanceof ollama.OllamaError && error.kind === 'name');
        await assert.rejects(ollama.remove(server.origin, '--all'), (error) => error instanceof ollama.OllamaError && error.kind === 'name');
    } finally {
        await server.close();
    }
    assert.equal(asked, false);
});

test('a fetch can be stopped, and nothing answering is said plainly', async () => {
    const server = await standIn((_request, _body, response) => {
        response.write('{"status":"pulling manifest"}\n');
        // Never ends: the caller stops it.
    });
    const stop = new AbortController();
    try {
        const fetching = ollama.pull(server.origin, 'smollm2:135m', { signal: stop.signal, onProgress: () => stop.abort() });
        await assert.rejects(fetching, (error) => error instanceof ollama.OllamaError && error.kind === 'stopped');
    } finally {
        await server.close();
    }
    await assert.rejects(ollama.pull('http://127.0.0.1:9', 'smollm2:135m'), (error) => error instanceof ollama.OllamaError && error.kind === 'unreachable');
});

test('a model is removed with the request Ollama expects', async () => {
    /** @type {any} */
    let asked = null;
    const server = await standIn((request, body, response) => {
        asked = { method: request.method, url: request.url, body: JSON.parse(body) };
        if (asked.body.model === 'gone') {
            response.statusCode = 404;
            response.end('{"error":"model \'gone\' not found"}');
            return;
        }
        response.end();
    });
    try {
        await ollama.remove(server.origin, 'smollm2:135m');
        assert.deepEqual(asked, { method: 'DELETE', url: '/api/delete', body: { model: 'smollm2:135m' } });
        await assert.rejects(ollama.remove(server.origin, 'gone'), /Ollama refused \(404\): model 'gone' not found/);
    } finally {
        await server.close();
    }
});

test('sizes are said in the unit that fits', () => {
    assert.equal(ollama.size(270_000_000), '270 MB');
    assert.equal(ollama.size(4_700_000_000), '4.7 GB');
    assert.equal(ollama.size(1_200), '1 kB');
    assert.equal(ollama.size(10), '1 kB');
});
