// Copyright (C) 2026 Dyber, Inc.
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { toolsPage, whereLine, buildsLine, tilde, GROUPS } = require('../src/toolsPage');

/** @returns {import('../src/cli').Tools} */
function found() {
    /** @param {string} name @param {Partial<import('../src/cli').Tool>} [more] */
    const tool = (name, more = {}) => ({ name, summary: `About ${name}`, kind: /** @type {'python'} */ ('python'), installed: false, version: null, running: null, needsNvidiaGpu: false, ...more });
    return {
        environment: { path: '/home/ada/.zernel/ml-env', exists: true, python: '/home/ada/.zernel/ml-env/bin/python', pythonVersion: '3.13.5', source: 'zernel' },
        nvidiaGpu: 'none',
        tools: [
            tool('pytorch', { installed: true, version: '2.15.0+cpu' }),
            tool('jax'),
            tool('vllm', { needsNvidiaGpu: true }),
            tool('newtool'),
            tool('ollama', { kind: 'server', installed: true, version: '0.40.16', running: true }),
        ],
    };
}
const NOW = { busy: null, ollama: null, home: '/home/ada' };

test('tools stand in groups, and one the page does not know goes under Other', () => {
    const page = toolsPage(found(), NOW);
    assert.deepEqual(
        page.groups.map((group) => [group.title, group.rows.map((row) => row.name)]),
        [
            ['Frameworks', ['pytorch', 'jax']],
            ['Language models', ['vllm']],
            ['Model server', ['ollama']],
            ['Other', ['newtool']],
        ],
    );
    // No tool is in two groups.
    const names = GROUPS.flatMap((group) => group.names);
    assert.equal(new Set(names).size, names.length);
});

test('each row says its state in words and offers the one thing that can be done', () => {
    const rows = toolsPage(found(), NOW).groups.flatMap((group) => group.rows);
    const by = Object.fromEntries(rows.map((row) => [row.name, row]));
    assert.deepEqual([by.pytorch.kind, by.pytorch.state, by.pytorch.action], ['installed', '2.15.0+cpu', 'remove']);
    assert.deepEqual([by.jax.kind, by.jax.state, by.jax.action, by.jax.actionLabel], ['missing', 'not installed', 'install', 'Install']);
    assert.deepEqual([by.vllm.kind, by.vllm.state, by.vllm.action], ['blocked', 'needs an NVIDIA GPU', 'install']);
    assert.deepEqual([by.ollama.kind, by.ollama.state], ['installed', '0.40.16, running']);
});

test('while one tool is worked on, no row offers anything', () => {
    const page = toolsPage(found(), { ...NOW, busy: 'jax' });
    assert.equal(page.working, true);
    const rows = page.groups.flatMap((group) => group.rows);
    assert.ok(rows.every((row) => row.action === null));
    const jax = rows.find((row) => row.name === 'jax');
    assert.deepEqual([jax?.kind, jax?.state], ['busy', 'working, see the terminal']);
    assert.equal(toolsPage(found(), NOW).working, false);
});

test('the models of the Ollama on this machine are listed when it answers', () => {
    assert.equal(toolsPage(found(), NOW).models, null);
    const empty = toolsPage(found(), { ...NOW, ollama: { models: [] } }).models;
    assert.ok(empty && empty.names.length === 0 && empty.canFetch);
    assert.match(empty.intro, /no models yet/);
    const two = toolsPage(found(), { ...NOW, ollama: { models: ['smollm2:135m', 'llama3.2'] } }).models;
    assert.deepEqual(two?.names, ['llama3.2', 'smollm2:135m']);
});

test('where tools go and which builds are taken are said in a sentence each', () => {
    const { environment } = found();
    assert.equal(whereLine(environment, '/home/ada'), 'Installed for you alone, in ~/.zernel/ml-env (Python 3.13.5).');
    assert.equal(
        whereLine({ ...environment, exists: false, pythonVersion: null }, '/home/ada'),
        'Nothing is installed yet. The first install makes your ML environment, ~/.zernel/ml-env.',
    );
    assert.match(whereLine({ ...environment, source: 'activated', python: '/home/ada/work/.venv/bin/python' }, '/home/ada'), /^Tools go into ~\/work\/\.venv\/bin\/python \(Python 3\.13\.5\)/);
    assert.match(buildsLine('working'), /builds that use it/);
    assert.match(buildsLine('no_driver'), /no driver reports it/);
    assert.match(buildsLine('none'), /No NVIDIA GPU was found/);
    assert.equal(tilde('/home/adam/x', '/home/ada'), '/home/adam/x');
    assert.equal(tilde('/home/ada', '/home/ada'), '~');
});

test('nothing on the page holds a long dash', () => {
    const text = JSON.stringify(toolsPage(found(), { ...NOW, ollama: { models: [] }, busy: 'jax' }));
    assert.ok(!/[‒-―]/.test(text));
});
