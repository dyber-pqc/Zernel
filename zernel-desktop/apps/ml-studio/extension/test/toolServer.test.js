// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { PROTOCOL, ToolServer } = require('../src/toolServer');

const FAKE = path.join(__dirname, '..', 'fixtures', 'fake-mcp.js');

/** @param {string} how @param {{callMs?: number}} [options] */
function server(how, options = {}) {
    /** @type {string[]} */
    const logged = [];
    const tools = new ToolServer(() => ({ command: process.execPath, args: [FAKE, how] }), { log: (line) => logged.push(line), ...options });
    return { tools, logged };
}

test('the server is started once, asked in this protocol, and its tools are listed', async () => {
    const { tools, logged } = server('good');
    try {
        const listed = await tools.list();
        assert.deepEqual(listed, [{ name: 'get_run', description: 'Look at a run', inputSchema: { type: 'object' } }]);
        assert.ok(logged.includes(`asked for ${PROTOCOL}`));
        const first = tools.child;
        await tools.list();
        assert.equal(tools.child, first, 'not started again');
    } finally {
        tools.dispose();
    }
});

test('a tool gives its text, and a tool that could not do it says so', async () => {
    const { tools } = server('good');
    try {
        assert.deepEqual(await tools.call('get_run', { run_id: 'ab12' }), { text: 'get_run of ab12', isError: false });
        assert.deepEqual(await tools.call('get_run', { run_id: 'none' }), { text: 'There is no run none.', isError: true });
    } finally {
        tools.dispose();
    }
});

test('a server that ends is reported in words and started again for the next call', async () => {
    const { tools } = server('crash');
    try {
        await assert.rejects(tools.call('get_run', { run_id: 'a' }), /ended with exit code 3/);
        // Started again, and ends again: a new process each time.
        await assert.rejects(tools.call('get_run', { run_id: 'a' }), /ended with exit code 3/);
    } finally {
        tools.dispose();
    }
});

test('a zernel without the tool server, and no zernel at all, are told apart', async () => {
    const old = server('old');
    await assert.rejects(old.tools.list(), /older than ML Studio needs/);
    const missing = new ToolServer(() => ({ command: 'zernel-that-is-not-there', args: ['mcp'] }));
    await assert.rejects(missing.list(), /was not found/);
});

test('a call that takes too long, or is stopped, ends the wait', async () => {
    const { tools } = server('slow', { callMs: 300 });
    try {
        await assert.rejects(tools.call('get_run', { run_id: 'a' }), /did not answer tools\/call within/);
        const stop = new AbortController();
        const waiting = tools.call('get_run', { run_id: 'a' }, stop.signal);
        setTimeout(() => stop.abort(), 50);
        await assert.rejects(waiting, /Stopped/);
    } finally {
        tools.dispose();
    }
});
