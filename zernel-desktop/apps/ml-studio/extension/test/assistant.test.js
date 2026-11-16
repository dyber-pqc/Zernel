// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const assistant = require('../src/assistant');

const listed = [
    { name: 'get_run', description: 'Look at a run', inputSchema: { type: 'object', properties: { run_id: { type: 'string' } } } },
    { name: 'list_runs', description: 'List runs', inputSchema: { type: 'object', properties: {} } },
];
const tools = assistant.toolsForModel(listed);

/**
 * A model that answers from a script: each reply in turn.
 * @param {any[]} replies
 */
function scripted(replies) {
    /** @type {{messages: any[], tools: any}[]} */
    const seen = [];
    return {
        seen,
        send: async (/** @type {any[]} */ messages, /** @type {any} */ offered) => {
            seen.push({ messages: structuredClone(messages), tools: offered });
            const next = replies.shift();
            return { text: '', finish: 'stop', toolCalls: [], ...next };
        },
    };
}

test('tools are given to the model as the chat API takes them', () => {
    assert.deepEqual(tools[0], {
        type: 'function',
        function: { name: 'get_run', description: 'Look at a run', parameters: listed[0].inputSchema },
    });
});

test('a model that asks for a tool is given its answer, then answers in words', async () => {
    const model = scripted([
        { toolCalls: [{ id: 'c1', name: 'get_run', arguments: '{"run_id":"exp-20261116-164014-3a2a42a2"}' }], finish: 'tool_calls' },
        { text: 'The loss became NaN at epoch 31.' },
    ]);
    /** @type {any[]} */
    const steps = [];
    /** @type {any[]} */
    const called = [];
    const outcome = await assistant.converse({
        send: model.send,
        call: async (name, args) => {
            called.push({ name, args });
            return { text: 'loss: Not a number from 1.5 s on', isError: false };
        },
        messages: [{ role: 'user', content: 'Why did it diverge?' }],
        tools,
        steps,
    });
    assert.equal(outcome.reply.text, 'The loss became NaN at epoch 31.');
    assert.equal(outcome.rounds, 1);
    assert.deepEqual(called, [{ name: 'get_run', args: { run_id: 'exp-20261116-164014-3a2a42a2' } }]);
    assert.deepEqual(steps, [
        { name: 'get_run', label: 'Looked at run 3a2a42a2', result: 'loss: Not a number from 1.5 s on', failed: false, pending: false },
    ]);
    // The second request carries the call and its answer, matched by id.
    const second = model.seen[1].messages;
    assert.deepEqual(second.slice(-2), [
        {
            role: 'assistant',
            content: '',
            tool_calls: [{ id: 'c1', type: 'function', function: { name: 'get_run', arguments: '{"run_id":"exp-20261116-164014-3a2a42a2"}' } }],
        },
        { role: 'tool', tool_call_id: 'c1', content: 'loss: Not a number from 1.5 s on' },
    ]);
});

test('a tool that does not exist, or arguments that are not JSON, are answered so that the model can try again', async () => {
    const model = scripted([
        {
            toolCalls: [
                { id: '', name: 'delete_run', arguments: '{}' },
                { id: '', name: 'get_run', arguments: 'run_id = 7' },
                { id: '', name: 'get_run', arguments: 'Sure: {"run_id": "ab12cd34"} is the one' },
            ],
        },
        { text: 'Done.' },
    ]);
    /** @type {any[]} */
    const steps = [];
    let calls = 0;
    await assistant.converse({
        send: model.send,
        call: async () => {
            calls += 1;
            return { text: 'ok', isError: false };
        },
        messages: [],
        tools,
        steps,
    });
    assert.equal(calls, 1, 'only the call that could be read was made');
    assert.match(steps[0].result, /There is no tool delete_run\. The tools are: get_run, list_runs\./);
    assert.equal(steps[0].failed, true);
    assert.match(steps[1].result, /not a JSON object/);
    assert.equal(steps[2].label, 'Looked at run ab12cd34');
    // Calls without ids are given ids, and the answers are matched to them.
    const sent = model.seen[1].messages;
    const ids = sent[0].tool_calls.map((/** @type {any} */ c) => c.id);
    assert.deepEqual(ids, ['call_0_0', 'call_0_1', 'call_0_2']);
    assert.deepEqual(sent.slice(1).map((/** @type {any} */ m) => m.tool_call_id), ids);
});

test('a model that keeps asking is made to answer after the last round', async () => {
    const asking = { toolCalls: [{ id: 'c', name: 'list_runs', arguments: '{}' }] };
    const model = scripted([asking, asking, asking, { text: 'Here is what I found.' }]);
    const outcome = await assistant.converse({
        send: model.send,
        call: async () => ({ text: 'runs', isError: false }),
        messages: [],
        tools,
        steps: [],
        maxRounds: 3,
    });
    assert.equal(outcome.reply.text, 'Here is what I found.');
    assert.equal(model.seen.length, 4);
    assert.equal(model.seen[3].tools, undefined, 'the last request offers no tools');
});

test('a tool that fails is an answer like any other, and stopping ends the turn', async () => {
    const model = scripted([{ toolCalls: [{ id: 'c', name: 'list_runs', arguments: '' }] }, { text: 'never' }]);
    let stop = false;
    /** @type {any[]} */
    const steps = [];
    const outcome = await assistant.converse({
        send: model.send,
        call: async () => {
            stop = true;
            throw new Error('zernel was not found.');
        },
        messages: [],
        tools,
        steps,
        stopped: () => stop,
    });
    assert.equal(steps[0].result, 'zernel was not found.');
    assert.equal(steps[0].failed, true);
    assert.equal(outcome.reply.finish, 'stopped');
    assert.equal(model.seen.length, 1);
});

test('what a tool did is said in words, and the guide has no long dashes', () => {
    assert.equal(assistant.label('list_runs', { tag: 'sweep', state: 'failed' }), 'Listed the runs with the tag sweep that are failed');
    assert.equal(assistant.label('list_runs', { order_by: 'loss' }), 'Listed the runs by loss, lowest first');
    assert.equal(assistant.label('list_runs', { order_by: 'accuracy', highest_first: true }), 'Listed the runs by accuracy, highest first');
    assert.equal(assistant.label('compare_runs', { run_ids: ['exp-20261116-100000-aaaa1111', 'bbbb2222'] }), 'Compared runs aaaa1111, bbbb2222');
    assert.equal(assistant.label('get_metric_history', { run_id: 'x', metric: 'loss' }), 'Read the history of loss in run x');
    assert.equal(assistant.label('summarise_dataset', { path: 'data/a.csv' }), 'Summarised data/a.csv');
    assert.equal(assistant.label('something_new', {}), 'Used the tool something_new');
    assert.doesNotMatch(assistant.GUIDE, new RegExp(`[${String.fromCharCode(0x2013, 0x2014, 0x2192)}]`));
    assert.deepEqual(assistant.parseArguments(''), {});
    assert.deepEqual(assistant.parseArguments({ a: 1 }), { a: 1 });
    assert.throws(() => assistant.parseArguments('[1, 2]'));
});
