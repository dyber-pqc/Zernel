// Copyright (C) 2026 Dyber, Inc.
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const cli = require('../src/cli');

/** What `zernel install --list --json` prints, shortened. */
const LISTED = JSON.stringify({
    schema: 1,
    environment: { path: '/home/ada/.zernel/ml-env', exists: true, python: '/home/ada/.zernel/ml-env/bin/python', python_version: '3.13.5', source: 'zernel' },
    nvidia_gpu: 'none',
    tools: [
        { name: 'pytorch', summary: 'PyTorch with torchvision and torchaudio', kind: 'python', installed: true, version: '2.15.0+cpu', needs_nvidia_gpu: false },
        { name: 'jax', summary: 'JAX', kind: 'python', installed: false, version: null, needs_nvidia_gpu: false },
        { name: 'vllm', summary: 'vLLM model server', kind: 'python', installed: false, version: null, needs_nvidia_gpu: true },
        { name: 'ollama', summary: 'Ollama model server, run for this user', kind: 'server', installed: true, version: '0.40.16', running: true, needs_nvidia_gpu: false },
    ],
});

test('the list of tools is read with its environment and GPU', () => {
    const found = cli.parseTools(LISTED);
    assert.equal(found.tools.length, 4);
    assert.deepEqual(found.environment, {
        path: '/home/ada/.zernel/ml-env',
        exists: true,
        python: '/home/ada/.zernel/ml-env/bin/python',
        pythonVersion: '3.13.5',
        source: 'zernel',
    });
    assert.equal(found.nvidiaGpu, 'none');
    const [pytorch, jax, vllm, ollama] = found.tools;
    assert.deepEqual(pytorch, {
        name: 'pytorch',
        summary: 'PyTorch with torchvision and torchaudio',
        kind: 'python',
        installed: true,
        version: '2.15.0+cpu',
        running: null,
        needsNvidiaGpu: false,
    });
    assert.equal(jax.installed, false);
    assert.equal(vllm.needsNvidiaGpu, true);
    assert.equal(ollama.kind, 'server');
    assert.equal(ollama.running, true);
});

test('the state of a tool is said in a few words', () => {
    const { tools } = cli.parseTools(LISTED);
    const [pytorch, jax, vllm, ollama] = tools;
    assert.equal(cli.toolState(pytorch, 'none'), '2.15.0+cpu');
    assert.equal(cli.toolState(jax, 'none'), 'not installed');
    assert.equal(cli.toolState(vllm, 'none'), 'needs an NVIDIA GPU');
    assert.equal(cli.toolState(vllm, 'no_driver'), 'needs an NVIDIA GPU');
    assert.equal(cli.toolState(vllm, 'working'), 'not installed');
    assert.equal(cli.toolState(ollama, 'none'), '0.40.16, running');
    assert.equal(cli.toolState({ ...ollama, running: false }, 'none'), '0.40.16, not running');
    assert.equal(cli.toolState({ ...pytorch, version: null }, 'none'), 'installed');
});

test('a tool whose name could not go on a command line is left out', () => {
    const listed = JSON.parse(LISTED);
    listed.tools.push(
        { name: '--remove', summary: 'x', kind: 'python', installed: false },
        { name: 'two words', summary: 'x', kind: 'python', installed: false },
        { name: 'a;b', summary: 'x', kind: 'python', installed: false },
        { summary: 'no name' },
        null,
    );
    const found = cli.parseTools(JSON.stringify(listed));
    assert.deepEqual(
        found.tools.map((tool) => tool.name),
        ['pytorch', 'jax', 'vllm', 'ollama'],
    );
});

test('an answer that is not a list of tools is refused', () => {
    assert.throws(() => cli.parseTools('{"schema":1}'), (error) => error instanceof cli.CliError && error.kind === 'format');
    assert.throws(() => cli.parseTools('{"schema":2,"tools":[]}'), /newer format/);
    assert.throws(() => cli.parseTools('Available tools:'), (error) => error instanceof cli.CliError && error.kind === 'format');
    // Unknown values fall back to the careful reading.
    const odd = cli.parseTools('{"schema":1,"tools":[],"nvidia_gpu":"maybe"}');
    assert.equal(odd.nvidiaGpu, 'none');
    assert.equal(odd.environment.exists, false);
});

test('a project name is a plain folder name', () => {
    for (const good of ['my-experiment', 'run_2', 'a', 'v1.2']) {
        assert.ok(cli.PROJECT_NAME.test(good), good);
    }
    for (const bad of ['', '.hidden', '../up', 'a/b', 'two words', '-flag', 'x'.repeat(65)]) {
        assert.ok(!cli.PROJECT_NAME.test(bad), bad);
    }
});

test('a project with a name that is not plain is never handed to zernel', async () => {
    await assert.rejects(cli.initProject('zernel-that-is-not-there', '/tmp', '../escape'), (error) => error instanceof cli.CliError && /project name/.test(error.message));
});
