// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const chat = require('../src/chat');
const markdown = require('../src/markdown');

/**
 * A server that stands in for a model server.
 * @param {(request: http.IncomingMessage, body: string, response: http.ServerResponse) => void} handler
 * @returns {Promise<{url: string, close: () => Promise<void>}>}
 */
function serve(handler) {
    return new Promise((resolve) => {
        const server = http.createServer((request, response) => {
            let body = '';
            request.on('data', (chunk) => (body += chunk));
            request.on('end', () => handler(request, body, response));
        });
        server.listen(0, '127.0.0.1', () => {
            const address = /** @type {import('node:net').AddressInfo} */ (server.address());
            resolve({
                url: `http://127.0.0.1:${address.port}/v1`,
                close: () =>
                    new Promise((done) => {
                        server.closeAllConnections();
                        server.close(() => done());
                    }),
            });
        });
    });
}

/**
 * @param {http.ServerResponse} response
 * @param {unknown[]} events
 */
function stream(response, events) {
    response.writeHead(200, { 'content-type': 'text/event-stream' });
    for (const event of events) {
        response.write(`data: ${typeof event === 'string' ? event : JSON.stringify(event)}\n\n`);
    }
    response.end();
}

const piece = (/** @type {string} */ content) => ({ choices: [{ delta: { content } }] });

// ------------------------------------------------------------- addresses

test('an address says where it leads', () => {
    assert.deepEqual(chat.place('http://127.0.0.1:11434/v1/'), {
        base: 'http://127.0.0.1:11434/v1',
        origin: 'http://127.0.0.1:11434',
        host: '127.0.0.1:11434',
        local: true,
        encrypted: false,
    });
    assert.equal(chat.place('http://localhost:8000/v1').local, true);
    assert.equal(chat.place('http://[::1]:8000/v1').local, true);
    assert.equal(chat.place('http://192.168.1.20:8000/v1').local, false);
    assert.equal(chat.place('https://api.example.com/v1').encrypted, true);
    // A name that only starts like this machine is not this machine.
    assert.equal(chat.place('http://127.0.0.1.example.com/v1').local, false);
    assert.equal(chat.place('http://localhost.example.com/v1').local, false);
});

test('what is not an address of a model server is refused', () => {
    for (const bad of ['', 'ollama', 'ftp://host/v1', 'file:///etc/passwd', 'javascript:alert(1)', 'http://user:secret@host/v1']) {
        assert.throws(() => chat.place(bad), (/** @type {any} */ error) => error instanceof chat.ChatError && error.kind === 'address', bad);
    }
});

test('every conversation says where its messages go', () => {
    assert.equal(
        chat.destination({ name: 'Ollama', url: 'http://127.0.0.1:11434/v1' }),
        'Messages go to Ollama on this machine (127.0.0.1:11434). Nothing leaves it.',
    );
    assert.equal(
        chat.destination({ name: 'Hosted', url: 'https://api.example.com/v1' }),
        'Messages are sent to api.example.com and leave this machine.',
    );
    assert.match(chat.destination({ name: 'Box', url: 'http://10.0.0.5:8000/v1' }), /leave this machine, and are not encrypted/);
});

// ---------------------------------------------------------------- events

test('events are read whole, however the stream is cut up', () => {
    const events = new chat.EventStream();
    assert.deepEqual(events.push('data: {"a"'), []);
    assert.deepEqual(events.push(':1}\n'), []);
    assert.deepEqual(events.push('\ndata: two\r\n\r\ndata: thr'), ['{"a":1}', 'two']);
    assert.deepEqual(events.push('ee\n\n: a comment\n\nevent: x\ndata: four\n\n'), ['three', 'four']);
    assert.deepEqual(events.push('data: line one\ndata: line two\n\n'), ['line one\nline two']);
});

// ---------------------------------------------------------------- models

test('the models of a server are listed, in either of the usual shapes', async () => {
    const openai = await serve((_, __, response) => response.end(JSON.stringify({ data: [{ id: 'zeta' }, { id: 'alpha' }] })));
    const other = await serve((_, __, response) => response.end(JSON.stringify({ models: [{ name: 'llama' }, 'phi'] })));
    try {
        assert.deepEqual(await chat.listModels({ name: 'a', url: openai.url }), ['alpha', 'zeta']);
        assert.deepEqual(await chat.listModels({ name: 'b', url: other.url }), ['llama', 'phi']);
    } finally {
        await openai.close();
        await other.close();
    }
});

test('a key is sent to the server it is for, as the API expects', async () => {
    /** @type {(string | undefined)[]} */
    const seen = [];
    const server = await serve((request, _, response) => {
        seen.push(request.headers.authorization);
        response.end('{"data":[]}');
    });
    try {
        await chat.listModels({ name: 'a', url: server.url }, { key: 'sk-test' });
        await chat.listModels({ name: 'a', url: server.url });
        assert.deepEqual(seen, ['Bearer sk-test', undefined]);
    } finally {
        await server.close();
    }
});

test('a server that is not there, refuses, or answers something else is told apart', async () => {
    const gone = await serve(() => {});
    const goneUrl = gone.url;
    await gone.close();
    await assert.rejects(chat.listModels({ name: 'x', url: goneUrl }), (/** @type {any} */ e) => e.kind === 'unreachable' && /could not be reached/.test(e.message));

    const refusing = await serve((_, __, response) => {
        response.statusCode = 401;
        response.end(JSON.stringify({ error: { message: 'Incorrect API key provided' } }));
    });
    const page = await serve((_, __, response) => response.end('<html>a web page</html>'));
    try {
        await assert.rejects(
            chat.listModels({ name: 'x', url: refusing.url }),
            (/** @type {any} */ e) => e.kind === 'refused' && e.message === 'The server did not accept the key (401): Incorrect API key provided',
        );
        await assert.rejects(chat.listModels({ name: 'x', url: page.url }), (/** @type {any} */ e) => e.kind === 'answer' && /ending in \/v1/.test(e.message));
    } finally {
        await refusing.close();
        await page.close();
    }
});

// --------------------------------------------------------------- replies

test('a reply is given piece by piece and then whole, with what the server counted', async () => {
    /** @type {any} */
    let asked = null;
    const server = await serve((request, body, response) => {
        asked = { path: request.url, body: JSON.parse(body) };
        stream(response, [
            piece('Hel'),
            piece('lo'),
            { choices: [{ delta: {}, finish_reason: 'stop' }] },
            { choices: [], usage: { prompt_tokens: 12, completion_tokens: 2 } },
            '[DONE]',
        ]);
    });
    try {
        /** @type {string[]} */
        const pieces = [];
        const reply = await chat.send({
            endpoint: { name: 's', url: server.url },
            model: 'my-model',
            messages: [
                { role: 'system', content: 'Be brief.' },
                { role: 'user', content: 'Hi' },
            ],
            temperature: 0.2,
            maxTokens: 64,
            onText: (text) => pieces.push(text),
        });
        assert.deepEqual(pieces, ['Hel', 'lo']);
        assert.equal(reply.text, 'Hello');
        assert.equal(reply.finish, 'stop');
        assert.equal(reply.promptTokens, 12);
        assert.equal(reply.replyTokens, 2);
        assert.ok(reply.firstMs !== null && reply.firstMs >= 0 && reply.totalMs >= reply.firstMs);
        assert.equal(asked.path, '/v1/chat/completions');
        assert.deepEqual(asked.body, {
            model: 'my-model',
            messages: [
                { role: 'system', content: 'Be brief.' },
                { role: 'user', content: 'Hi' },
            ],
            stream: true,
            temperature: 0.2,
            max_tokens: 64,
            stream_options: { include_usage: true },
        });
    } finally {
        await server.close();
    }
});

test('settings left alone are left to the server', async () => {
    /** @type {any} */
    let body = null;
    const server = await serve((_, text, response) => {
        body = JSON.parse(text);
        stream(response, [piece('ok'), '[DONE]']);
    });
    try {
        await chat.send({ endpoint: { name: 's', url: server.url }, model: 'm', messages: [{ role: 'user', content: 'x' }], temperature: null, maxTokens: null });
        assert.equal('temperature' in body, false);
        assert.equal('max_tokens' in body, false);
    } finally {
        await server.close();
    }
});

test('a server that does not know the request for token counts is asked again without it', async () => {
    /** @type {any[]} */
    const bodies = [];
    const server = await serve((_, text, response) => {
        const body = JSON.parse(text);
        bodies.push(body);
        if (body.stream_options) {
            response.statusCode = 400;
            response.end(JSON.stringify({ error: { message: 'Unrecognized request argument supplied: stream_options' } }));
            return;
        }
        stream(response, [piece('fine'), '[DONE]']);
    });
    try {
        const reply = await chat.send({ endpoint: { name: 's', url: server.url }, model: 'm', messages: [{ role: 'user', content: 'x' }] });
        assert.equal(reply.text, 'fine');
        assert.equal(reply.replyTokens, null);
        assert.equal(bodies.length, 2);
        assert.equal('stream_options' in bodies[1], false);
    } finally {
        await server.close();
    }
});

test('a refusal for another reason is reported, not retried', async () => {
    let calls = 0;
    const server = await serve((_, __, response) => {
        calls += 1;
        response.statusCode = 400;
        response.end(JSON.stringify({ error: { message: 'This model has a context of 4096 tokens' } }));
    });
    try {
        await assert.rejects(
            chat.send({ endpoint: { name: 's', url: server.url }, model: 'm', messages: [{ role: 'user', content: 'x' }] }),
            (/** @type {any} */ e) => e.kind === 'refused' && /context of 4096 tokens/.test(e.message),
        );
        assert.equal(calls, 1);
    } finally {
        await server.close();
    }
});

test('a server that answers in one piece is read too', async () => {
    const server = await serve((_, __, response) => {
        response.setHeader('content-type', 'application/json');
        response.end(JSON.stringify({ choices: [{ message: { content: 'All at once.' }, finish_reason: 'stop' }], usage: { prompt_tokens: 3, completion_tokens: 4 } }));
    });
    try {
        const reply = await chat.send({ endpoint: { name: 's', url: server.url }, model: 'm', messages: [{ role: 'user', content: 'x' }] });
        assert.equal(reply.text, 'All at once.');
        assert.equal(reply.replyTokens, 4);
    } finally {
        await server.close();
    }
});

test('an error in the middle of a reply is reported with what the server said', async () => {
    const server = await serve((_, __, response) => stream(response, [piece('Half'), { error: { message: 'CUDA out of memory' } }]));
    try {
        await assert.rejects(
            chat.send({ endpoint: { name: 's', url: server.url }, model: 'm', messages: [{ role: 'user', content: 'x' }] }),
            (/** @type {any} */ e) => e.kind === 'refused' && /CUDA out of memory/.test(e.message),
        );
    } finally {
        await server.close();
    }
});

test('stopping keeps what was written so far', async () => {
    const server = await serve((_, __, response) => {
        response.writeHead(200, { 'content-type': 'text/event-stream' });
        response.write(`data: ${JSON.stringify(piece('The first part'))}\n\n`);
        // And then nothing: the model is still thinking.
    });
    try {
        const stop = new AbortController();
        const reply = await chat.send({
            endpoint: { name: 's', url: server.url },
            model: 'm',
            messages: [{ role: 'user', content: 'x' }],
            signal: stop.signal,
            onText: () => stop.abort(),
        });
        assert.equal(reply.text, 'The first part');
        assert.equal(reply.finish, 'stopped');
    } finally {
        await server.close();
    }
});

test('how a reply went is said with what is known and nothing estimated', () => {
    assert.equal(
        chat.summary({ text: 'x', promptTokens: 10, replyTokens: 120, firstMs: 400, totalMs: 2400, finish: 'stop' }),
        '120 tokens in 2.4 s (60 a second) · first word after 0.4 s',
    );
    assert.equal(chat.summary({ text: 'x', promptTokens: null, replyTokens: null, firstMs: 300, totalMs: 12000, finish: 'stop' }), '12 s · first word after 0.3 s');
    assert.match(chat.summary({ text: 'x', promptTokens: 1, replyTokens: 64, firstMs: 100, totalMs: 900, finish: 'length' }), /cut off at the token limit$/);
    assert.match(chat.summary({ text: 'x', promptTokens: null, replyTokens: null, firstMs: 100, totalMs: 900, finish: 'stopped' }), /stopped$/);
});

// ------------------------------------------------------------- discovery

test('servers that answer are found, and ones added by hand are listed even when they do not', async () => {
    const found = await serve((_, __, response) => response.end('{"data":[{"id":"local-model"}]}'));
    const added = await serve((request, __, response) => {
        if (request.headers.authorization !== 'Bearer the-key') {
            response.statusCode = 401;
            response.end('{"error":"no key"}');
            return;
        }
        response.end('{"data":[{"id":"remote-model"}]}');
    });
    const gone = await serve(() => {});
    const goneUrl = gone.url;
    await gone.close();
    try {
        const servers = await chat.discover(
            [
                { name: 'Mine', url: added.url },
                { name: 'Broken', url: goneUrl },
            ],
            async (endpoint) => (endpoint.name === 'Mine' ? 'the-key' : undefined),
            {
                usual: [
                    { name: 'Found here', url: found.url },
                    { name: 'Not running', url: goneUrl.replace(/:\d+/, ':9') },
                    // One added by hand is not listed a second time as found.
                    { name: 'Duplicate', url: `${added.url}/` },
                ],
            },
        );
        assert.deepEqual(
            servers.map((s) => [s.endpoint.name, s.configured, s.models, s.problem === null]),
            [
                ['Mine', true, ['remote-model'], true],
                ['Broken', true, [], false],
                ['Found here', false, ['local-model'], true],
            ],
        );
    } finally {
        await found.close();
        await added.close();
    }
});

test('a key is never offered to a server that was only found', async () => {
    /** @type {(string | undefined)[]} */
    const seen = [];
    const found = await serve((request, __, response) => {
        seen.push(request.headers.authorization);
        response.end('{"data":[]}');
    });
    try {
        await chat.discover([], async () => 'a-key-for-something-else', { usual: [{ name: 'Found', url: found.url }] });
        assert.deepEqual(seen, [undefined]);
    } finally {
        await found.close();
    }
});

// --------------------------------------------------------------- replies as blocks

test('a reply is read into paragraphs, code, headings, lists and quotes', () => {
    const blocks = markdown.parse(
        ['# Title', '', 'Some **bold** and `code` and *soft* words.', 'Second line.', '', '```python', 'print("<b>hi</b>")', '```', '', '- one', '- two', '  more of two', '', '1. first', '2) second', '', '> quoted', '> again', '', '---'].join(
            '\n',
        ),
    );
    assert.deepEqual(blocks, [
        { type: 'heading', level: 1, spans: [{ type: 'text', text: 'Title' }] },
        {
            type: 'paragraph',
            spans: [
                { type: 'text', text: 'Some ' },
                { type: 'strong', text: 'bold' },
                { type: 'text', text: ' and ' },
                { type: 'code', text: 'code' },
                { type: 'text', text: ' and ' },
                { type: 'em', text: 'soft' },
                { type: 'text', text: ' words.\nSecond line.' },
            ],
        },
        { type: 'code', lang: 'python', text: 'print("<b>hi</b>")', open: false },
        {
            type: 'list',
            ordered: false,
            items: [[{ type: 'text', text: 'one' }], [{ type: 'text', text: 'two\nmore of two' }]],
        },
        { type: 'list', ordered: true, items: [[{ type: 'text', text: 'first' }], [{ type: 'text', text: 'second' }]] },
        { type: 'quote', spans: [{ type: 'text', text: 'quoted\nagain' }] },
        { type: 'rule' },
    ]);
});

test('a numbered list broken by blank lines keeps its numbers', () => {
    const text = ['1. **Loss**: it grew', '', '2. **Accuracy**: it stayed 0', '', '3. Last'].join(String.fromCharCode(10));
    const blocks = markdown.parse(text);
    assert.deepEqual(
        blocks.map((block) => (block.type === 'list' ? block.start ?? 1 : block.type)),
        [1, 2, 3],
    );
});

test('code that is still being written is shown as code already', () => {
    const blocks = markdown.parse('Here:\n```js\nconst a = 1;\n');
    assert.deepEqual(blocks[1], { type: 'code', lang: 'js', text: 'const a = 1;\n', open: true });
});

test('tags and scripts in a reply stay text', () => {
    const blocks = markdown.parse('<script>alert(1)</script> and <img src=x onerror=alert(1)>');
    assert.deepEqual(blocks, [{ type: 'paragraph', spans: [{ type: 'text', text: '<script>alert(1)</script> and <img src=x onerror=alert(1)>' }] }]);
    // Nothing in the output is anything but these kinds of plain data.
    const kinds = new Set(JSON.stringify(blocks).match(/"type":"[a-z]+"/g));
    assert.deepEqual([...kinds], ['"type":"paragraph"', '"type":"text"']);
});

test('a link is written out with its address, never made to click', () => {
    assert.deepEqual(markdown.inline('See [the docs](https://example.com/a) now'), [{ type: 'text', text: 'See the docs (https://example.com/a) now' }]);
    assert.deepEqual(markdown.inline('[click](javascript:alert(1))'), [{ type: 'text', text: 'click (javascript:alert(1))' }]);
});

test('arithmetic and names are not taken for emphasis', () => {
    assert.deepEqual(markdown.inline('2 * 3 * 4 and snake_case_name'), [{ type: 'text', text: '2 * 3 * 4 and snake_case_name' }]);
    assert.deepEqual(markdown.inline('a `b * c` d'), [
        { type: 'text', text: 'a ' },
        { type: 'code', text: 'b * c' },
        { type: 'text', text: ' d' },
    ]);
    assert.deepEqual(markdown.inline('an unclosed `tick'), [{ type: 'text', text: 'an unclosed `tick' }]);
});

test('an empty reply has no blocks', () => {
    assert.deepEqual(markdown.parse(''), []);
    assert.deepEqual(markdown.parse('\n\n'), []);
});

// ------------------------------------------------------------- tools

test('tools go with the request, and calls streamed in pieces are put together', async () => {
    /** @type {any} */
    let asked = null;
    const server = await serve((request, body, response) => {
        asked = JSON.parse(body);
        stream(response, [
            { choices: [{ delta: { role: 'assistant', content: '' } }] },
            { choices: [{ delta: { tool_calls: [{ index: 0, id: 'call_a', type: 'function', function: { name: 'get_run', arguments: '' } }] } }] },
            { choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: '{"run_id": ' } }] } }] },
            { choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: '"ab12cd34"}' } }] } }] },
            { choices: [{ delta: { tool_calls: [{ index: 1, id: 'call_b', function: { name: 'list_runs', arguments: '{}' } }] } }] },
            { choices: [{ delta: {}, finish_reason: 'tool_calls' }] },
            '[DONE]',
        ]);
    });
    try {
        const tools = [{ type: 'function', function: { name: 'get_run', description: 'd', parameters: { type: 'object' } } }];
        const reply = await chat.send({ endpoint: { name: 't', url: server.url }, model: 'm', messages: [{ role: 'user', content: 'hi' }], tools });
        assert.deepEqual(asked.tools, tools);
        assert.equal(reply.finish, 'tool_calls');
        assert.deepEqual(reply.toolCalls, [
            { id: 'call_a', name: 'get_run', arguments: '{"run_id": "ab12cd34"}' },
            { id: 'call_b', name: 'list_runs', arguments: '{}' },
        ]);
        // Without tools nothing about them is sent.
        await chat.send({ endpoint: { name: 't', url: server.url }, model: 'm', messages: [{ role: 'user', content: 'hi' }], tools: [] });
        assert.equal(asked.tools, undefined);
    } finally {
        await server.close();
    }
});

test('calls in a reply that comes in one piece are read, arguments as text or as an object', async () => {
    const server = await serve((request, body, response) => {
        response.writeHead(200, { 'content-type': 'application/json' });
        response.end(
            JSON.stringify({
                choices: [
                    {
                        message: {
                            role: 'assistant',
                            content: null,
                            tool_calls: [
                                { id: 'x', type: 'function', function: { name: 'get_run', arguments: '{"run_id":"r"}' } },
                                { type: 'function', function: { name: 'list_models', arguments: {} } },
                            ],
                        },
                        finish_reason: 'tool_calls',
                    },
                ],
            }),
        );
    });
    try {
        const reply = await chat.send({ endpoint: { name: 't', url: server.url }, model: 'm', messages: [], tools: [{ type: 'function' }] });
        assert.deepEqual(reply.toolCalls, [
            { id: 'x', name: 'get_run', arguments: '{"run_id":"r"}' },
            { id: '', name: 'list_models', arguments: '{}' },
        ]);
    } finally {
        await server.close();
    }
});

test('a model that takes no tools is told apart from other refusals', async () => {
    const server = await serve((request, body, response) => {
        response.writeHead(400, { 'content-type': 'application/json' });
        response.end(JSON.stringify({ error: { message: 'registry.ollama.ai/library/smollm2:135m does not support tools' } }));
    });
    try {
        const endpoint = { name: 't', url: server.url };
        await assert.rejects(
            chat.send({ endpoint, model: 'm', messages: [], tools: [{ type: 'function' }] }),
            (/** @type {any} */ error) => error.kind === 'tools' && /does not support tools/.test(error.message),
        );
        // The same answer to a request without tools is a plain refusal.
        await assert.rejects(chat.send({ endpoint, model: 'm', messages: [] }), (/** @type {any} */ error) => error.kind === 'refused');
    } finally {
        await server.close();
    }
});
