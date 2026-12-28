// Copyright (C) 2026 Dyber, Inc.
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const pyenv = require('../src/pyenv');

test('the interpreter is in the home folder unless the environment was moved', () => {
    assert.equal(pyenv.interpreterPath({}, '/home/u'), path.join('/home/u', '.zernel', 'ml-env', 'bin', 'python'));
    assert.equal(pyenv.interpreterPath({ ZERNEL_ML_ENV: '/data/env' }, '/home/u'), path.join('/data/env', 'bin', 'python'));
    assert.equal(pyenv.interpreterPath({ ZERNEL_ML_ENV: '   ' }, '/home/u'), path.join('/home/u', '.zernel', 'ml-env', 'bin', 'python'));
});

test('paths are compared as written, and nothing equals a missing path', () => {
    assert.ok(pyenv.samePath('/home/u/.zernel/ml-env/bin/python', '/home/u/.zernel//ml-env/bin/./python'));
    assert.ok(!pyenv.samePath('/usr/bin/python3', '/home/u/.zernel/ml-env/bin/python'));
    assert.ok(!pyenv.samePath(undefined, '/usr/bin/python3'));
    assert.ok(!pyenv.samePath('', ''));
});

test('the environment is chosen once it exists, and only once for a folder', () => {
    const target = '/home/u/.zernel/ml-env/bin/python';
    const facts = { exists: true, chosenBefore: false, active: '/usr/bin/python3', target };

    assert.equal(pyenv.decide({ ...facts, exists: false }), 'wait');
    assert.equal(pyenv.decide(facts), 'choose');
    assert.equal(pyenv.decide({ ...facts, active: undefined }), 'choose');
    assert.equal(pyenv.decide({ ...facts, active: target }), 'remember');
    // The user picked another interpreter afterwards: it stays theirs.
    assert.equal(pyenv.decide({ ...facts, chosenBefore: true }), 'leave');
    assert.equal(pyenv.decide({ ...facts, chosenBefore: true, exists: false }), 'wait');
});
