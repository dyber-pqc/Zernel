// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const gpu = require('../src/gpu');

test('measured memory is given in use and in total, for each GPU', () => {
    const telemetry = gpu.parse({
        source: 'nvidia-smi',
        gpu_memory: {
            '0:1': { current_bytes: 536870912, peak_bytes: 25757220864, alloc_count: 3 },
            '0:0': { current_bytes: 4294967296, peak_bytes: 25757220864, alloc_count: 3 },
        },
    });
    assert.equal(telemetry.kind, 'measured');
    assert.deepEqual(telemetry.gpus, [
        { id: 0, usedBytes: 4294967296, totalBytes: 25757220864 },
        { id: 1, usedBytes: 536870912, totalBytes: 25757220864 },
    ]);
    assert.equal(gpu.percent(telemetry.gpus[0]), 17);
    assert.equal(gpu.percent(telemetry.gpus[1]), 2);
});

test('invented figures are marked as such and never given a size', () => {
    const telemetry = gpu.parse({
        source: 'simulator',
        gpu_memory: {
            '4242:0': { current_bytes: 1000, peak_bytes: 5000 },
            '4243:0': { current_bytes: 2000, peak_bytes: 6000 },
        },
    });
    assert.equal(telemetry.kind, 'simulated');
    assert.deepEqual(telemetry.gpus, [{ id: 0, usedBytes: 3000, totalBytes: null }]);
    assert.equal(gpu.percent(telemetry.gpus[0]), null);
});

test('no driver means no figures', () => {
    assert.deepEqual(gpu.parse({ source: 'none', gpu_memory: {} }), { kind: 'no-driver', gpus: [] });
    // Whatever else such an answer holds is not shown either.
    assert.deepEqual(gpu.parse({ source: 'none', gpu_memory: { '0:0': { current_bytes: 5 } } }).gpus, []);
});

test('figures that do not say where they come from are not shown', () => {
    const old = { gpu_memory: { '1:0': { current_bytes: 85000000000, peak_bytes: 85000000000 } } };
    assert.deepEqual(gpu.parse(old), { kind: 'unlabelled', gpus: [] });
    assert.deepEqual(gpu.parse({ source: 'something-new', gpu_memory: old.gpu_memory }), { kind: 'unlabelled', gpus: [] });
    assert.deepEqual(gpu.parse(null), { kind: 'unlabelled', gpus: [] });
    assert.deepEqual(gpu.parse('text'), { kind: 'unlabelled', gpus: [] });
});

test('entries that make no sense are skipped', () => {
    const telemetry = gpu.parse({
        source: 'nvidia-smi',
        gpu_memory: { 'x:y': { current_bytes: 1 }, '0:-1': { current_bytes: 1 }, '0:2': null, '0:3': { current_bytes: 7, peak_bytes: 70 } },
    });
    assert.deepEqual(telemetry.gpus, [{ id: 3, usedBytes: 7, totalBytes: 70 }]);
});

test('a share is never outside 0 to 100', () => {
    assert.equal(gpu.percent({ id: 0, usedBytes: 200, totalBytes: 100 }), 100);
    assert.equal(gpu.percent({ id: 0, usedBytes: 0, totalBytes: 100 }), 0);
    assert.equal(gpu.percent({ id: 0, usedBytes: 5, totalBytes: 0 }), null);
});

/**
 * @param {(request: http.IncomingMessage, response: http.ServerResponse) => void} handler
 * @returns {Promise<{port: number, close: () => Promise<void>}>}
 */
function serve(handler) {
    return new Promise((resolve) => {
        const server = http.createServer(handler);
        server.listen(0, '127.0.0.1', () => {
            const address = /** @type {import('node:net').AddressInfo} */ (server.address());
            resolve({
                port: address.port,
                close: () => new Promise((done) => server.close(() => done())),
            });
        });
    });
}

test('zerneld is asked on this machine and its answer is read', async () => {
    /** @type {string[]} */
    const asked = [];
    const server = await serve((request, response) => {
        asked.push(`${request.method} ${request.url}`);
        response.setHeader('content-type', 'application/json');
        response.end(JSON.stringify({ source: 'nvidia-smi', gpu_memory: { '0:0': { current_bytes: 10, peak_bytes: 40 } } }));
    });
    try {
        const telemetry = await gpu.read(server.port);
        assert.deepEqual(asked, ['GET /json']);
        assert.deepEqual(telemetry, { kind: 'measured', gpus: [{ id: 0, usedBytes: 10, totalBytes: 40 }] });
    } finally {
        await server.close();
    }
});

test('a zerneld that is not running reads as off, without an error', async () => {
    const server = await serve(() => {});
    const port = server.port;
    await server.close();
    assert.deepEqual(await gpu.read(port), gpu.OFF);
});

test('an answer that is not JSON, or not a success, shows nothing', async () => {
    const broken = await serve((_, response) => response.end('<html>not zerneld</html>'));
    const failing = await serve((_, response) => {
        response.statusCode = 500;
        response.end('{}');
    });
    try {
        assert.deepEqual(await gpu.read(broken.port), { kind: 'unlabelled', gpus: [] });
        assert.deepEqual(await gpu.read(failing.port), gpu.OFF);
    } finally {
        await broken.close();
        await failing.close();
    }
});

test('a zerneld that does not answer is given up on', async () => {
    const silent = await serve(() => {});
    try {
        const started = Date.now();
        assert.deepEqual(await gpu.read(silent.port, 300), gpu.OFF);
        assert.ok(Date.now() - started < 2000);
    } finally {
        await silent.close();
    }
});
