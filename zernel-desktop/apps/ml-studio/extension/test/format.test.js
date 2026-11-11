// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const format = require('../src/format');
const args = require('../src/args');
const compare = require('../src/compare');

test('durations read naturally and never round up into the next unit', () => {
    assert.equal(format.duration(0.44), '0.4 s');
    assert.equal(format.duration(12.3), '12 s');
    assert.equal(format.duration(59.9), '60 s');
    assert.equal(format.duration(119.9), '1 min 59 s');
    assert.equal(format.duration(3599), '59 min 59 s');
    assert.equal(format.duration(7140), '1 h 59 min');
    assert.equal(format.duration(49 * 3600), '2 d 1 h');
});

test('a duration that is not known is left empty, not shown as zero', () => {
    assert.equal(format.duration(null), '');
    assert.equal(format.duration(undefined), '');
    assert.equal(format.duration(NaN), '');
    assert.equal(format.duration(-1), '');
});

test('numbers are shortened to four significant digits', () => {
    assert.equal(format.number(0.2), '0.2');
    assert.equal(format.number(0.123456), '0.1235');
    assert.equal(format.number(1234.5678), '1235');
    assert.equal(format.number(0.0003), '0.0003');
    assert.equal(format.number(5), '5');
    assert.equal(format.number(1e-7), '1e-7');
    assert.equal(format.number(4180), '4180');
});

test('memory is given in the units nvidia-smi uses', () => {
    assert.equal(format.memory(4294967296), '4.0 GiB');
    assert.equal(format.memory(25757220864), '24.0 GiB');
    assert.equal(format.memory(536870912), '512 MiB');
    assert.equal(format.memory(2048), '2 KiB');
    assert.equal(format.memory(0), '0 B');
});

test('times are relative for the recent past and dates after that', () => {
    const now = new Date('2026-11-10T12:00:00Z');
    assert.equal(format.when('2026-11-10T11:59:40Z', now), 'just now');
    assert.equal(format.when('2026-11-10T11:55:00Z', now), '5 min ago');
    assert.equal(format.when('2026-11-10T09:00:00Z', now), '3 h ago');
    assert.equal(format.when('2026-11-09T10:00:00Z', now), 'yesterday');
    assert.equal(format.when('2026-11-07T10:00:00Z', now), '3 days ago');
    assert.match(format.when('2026-10-01T12:00:00Z', now), /^\d{1,2} (Sep|Oct) 2026$/);
    assert.equal(format.when('', now), '');
    assert.equal(format.when('not a date', now), '');
});

test('a state this version does not know is shown as it came', () => {
    assert.equal(format.stateLabel('interrupted'), 'Interrupted');
    assert.equal(format.stateLabel('paused'), 'paused');
});

test('the line beside a run leads with what matters', () => {
    const now = new Date('2026-11-10T12:00:00Z');
    const base = { metrics: { loss: 0.2, step: 5 }, duration_secs: 12.3, created_at: '2026-11-10T11:55:00Z' };
    assert.equal(format.runDescription({ ...base, state: 'done' }, now), 'loss 0.2 \u00b7 12 s \u00b7 5 min ago');
    assert.equal(format.runDescription({ ...base, state: 'failed' }, now), 'Failed \u00b7 loss 0.2 \u00b7 12 s \u00b7 5 min ago');
    assert.equal(
        format.runDescription({ ...base, state: 'running', duration_secs: null }, now),
        'Running \u00b7 loss 0.2 \u00b7 started 5 min ago',
    );
    assert.equal(
        format.runDescription({ state: 'interrupted', metrics: {}, duration_secs: 3, created_at: '2026-11-10T11:55:00Z' }, now),
        'Interrupted \u00b7 3.0 s \u00b7 5 min ago',
    );
});

test('the headline metric is loss, then the usual others, never the step', () => {
    assert.deepEqual(format.headlineMetric({ accuracy: 0.9, loss: 0.2 }), ['loss', 0.2]);
    assert.deepEqual(format.headlineMetric({ accuracy: 0.9, step: 4 }), ['accuracy', 0.9]);
    assert.deepEqual(format.headlineMetric({ throughput: 120, epoch: 2 }), ['throughput', 120]);
    assert.equal(format.headlineMetric({ step: 10, epoch: 1 }), null);
});

test('arguments are split the way a shell would', () => {
    assert.deepEqual(args.split('--epochs 10 --lr 0.001'), ['--epochs', '10', '--lr', '0.001']);
    assert.deepEqual(args.split('  --name "run 7"  --tag=\'a b\' '), ['--name', 'run 7', '--tag=a b']);
    assert.deepEqual(args.split('--path C:\\\\data --note "say \\"hi\\""'), ['--path', 'C:\\data', '--note', 'say "hi"']);
    assert.deepEqual(args.split('--empty ""'), ['--empty', '']);
    assert.deepEqual(args.split(''), []);
    assert.deepEqual(args.split('   '), []);
});

test('nothing in the arguments is expanded or run', () => {
    assert.deepEqual(args.split('$(rm -rf ~) `id` $HOME *.py ; ls'), ['$(rm', '-rf', '~)', '`id`', '$HOME', '*.py', ';', 'ls']);
});

test('an open quote is reported, not guessed at', () => {
    assert.throws(() => args.split('--name "run 7'), /double quote is not closed/);
    assert.throws(() => args.split("--name 'run 7"), /single quote is not closed/);
});

test('joining gives back what splitting takes apart', () => {
    for (const list of [['--name', 'run 7', '--x=1'], ['--note', 'say "hi"'], ['--empty', ''], ['a\\b']]) {
        assert.deepEqual(args.split(args.join(list)), list);
    }
});

test('a line with a secret in it is recognised', () => {
    assert.equal(args.holdsSecret(['--lr', '0.1']), false);
    assert.equal(args.holdsSecret(['--api-key', 'sk-123']), true);
    assert.equal(args.holdsSecret(['--hf_token=abc']), true);
    assert.equal(args.holdsSecret(['-password', 'x']), true);
    // A value that merely contains such a word is not an option naming a secret.
    assert.equal(args.holdsSecret(['--model', 'tokenizer-base']), false);
});

test('the change between two runs is signed and in percent of the first', () => {
    assert.equal(compare.change(0.5, 0.25), '-50.0%');
    assert.equal(compare.change(0.8, 0.9), '+12.5%');
    assert.equal(compare.change(1, 3), '+200%');
    assert.equal(compare.change(100, 100.5), '+0.50%');
    assert.equal(compare.change(-2, -1), '+50.0%');
    assert.equal(compare.change(0.2, 0.2), 'same');
});

test('no change is claimed where none can be worked out', () => {
    assert.equal(compare.change(0, 0.3), '');
    assert.equal(compare.change(undefined, 0.3), '');
    assert.equal(compare.change(0.3, undefined), '');
    assert.equal(compare.change(NaN, 1), '');
});

test('metrics of both runs are listed, without step and epoch', () => {
    const rows = compare.metricRows({ loss: 0.5, step: 100, accuracy: 0.8 }, { loss: 0.25, epoch: 3, perplexity: 12 });
    assert.deepEqual(rows, [
        { name: 'accuracy', a: '0.8', b: '', change: '' },
        { name: 'loss', a: '0.5', b: '0.25', change: '-50.0%' },
        { name: 'perplexity', a: '', b: '12', change: '' },
    ]);
});

test('settings that differ come first', () => {
    const rows = compare.settingRows({ lr: 0.01, epochs: 5, model: 'resnet' }, { lr: 0.001, epochs: 5, amp: true });
    assert.deepEqual(rows, [
        { name: 'amp', a: '', b: 'true', differs: true },
        { name: 'lr', a: '0.01', b: '0.001', differs: true },
        { name: 'model', a: 'resnet', b: '', differs: true },
        { name: 'epochs', a: '5', b: '5', differs: false },
    ]);
});
