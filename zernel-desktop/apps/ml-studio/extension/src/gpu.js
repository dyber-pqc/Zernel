// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * GPU memory, as zerneld reports it on http://127.0.0.1:<port>/json.
 *
 * zerneld says where its figures come from, and that decides what may be
 * shown (docs/ebpf.md of the Zernel repository):
 *
 *   nvidia-smi  memory of this machine: in use and in total, for each GPU
 *   simulator   invented figures, only under `zerneld --simulate`
 *   none        no NVIDIA driver: nothing is reported
 *
 * A zerneld that does not say is treated as saying nothing: figures of
 * unknown origin are not shown as measurements.
 */

const http = require('node:http');

/**
 * @typedef {Object} Gpu
 * @property {number} id
 * @property {number} usedBytes
 * @property {number | null} totalBytes known only for measured figures
 */

/**
 * @typedef {Object} Telemetry
 * @property {'measured' | 'simulated' | 'no-driver' | 'unlabelled' | 'off'} kind
 * @property {Gpu[]} gpus
 */

/** @type {Telemetry} */
const OFF = Object.freeze({ kind: 'off', gpus: [] });

/**
 * @param {unknown} json what zerneld answered
 * @returns {Telemetry}
 */
function parse(json) {
    if (json === null || typeof json !== 'object') {
        return { kind: 'unlabelled', gpus: [] };
    }
    const body = /** @type {Record<string, unknown>} */ (json);
    const source = body.source;
    if (source === 'none') {
        return { kind: 'no-driver', gpus: [] };
    }
    if (source !== 'nvidia-smi' && source !== 'simulator') {
        return { kind: 'unlabelled', gpus: [] };
    }
    const measured = source === 'nvidia-smi';

    /** @type {Map<number, Gpu>} */
    const byId = new Map();
    const memory = body.gpu_memory;
    if (memory !== null && typeof memory === 'object') {
        for (const [key, raw] of Object.entries(memory)) {
            // Keys are "<pid>:<gpu>". The GPU is what a reader cares about.
            const id = Number(key.split(':').pop());
            if (!Number.isInteger(id) || id < 0 || raw === null || typeof raw !== 'object') {
                continue;
            }
            const entry = /** @type {Record<string, unknown>} */ (raw);
            const used = typeof entry.current_bytes === 'number' ? entry.current_bytes : 0;
            const peak = typeof entry.peak_bytes === 'number' ? entry.peak_bytes : 0;
            const gpu = byId.get(id) ?? { id, usedBytes: 0, totalBytes: null };
            gpu.usedBytes += used;
            // From nvidia-smi the second figure is the size of the GPU. From
            // the simulator it is a made-up high-water mark, not a size.
            if (measured && peak > 0) {
                gpu.totalBytes = Math.max(gpu.totalBytes ?? 0, peak);
            }
            byId.set(id, gpu);
        }
    }
    const gpus = [...byId.values()].sort((a, b) => a.id - b.id);
    return { kind: measured ? 'measured' : 'simulated', gpus };
}

/**
 * Share of a GPU's memory in use, 0 to 100, or null when its size is not
 * known.
 * @param {Gpu} gpu
 */
function percent(gpu) {
    if (!gpu.totalBytes || gpu.totalBytes <= 0) {
        return null;
    }
    return Math.max(0, Math.min(100, Math.round((gpu.usedBytes / gpu.totalBytes) * 100)));
}

/**
 * Asks zerneld on this machine. A zerneld that is not running is the usual
 * case on a machine without an NVIDIA GPU, and is not an error.
 * @param {number} port
 * @param {number} [timeoutMs]
 * @returns {Promise<Telemetry>}
 */
function read(port, timeoutMs = 1500) {
    return new Promise((resolve) => {
        const request = http.get(
            { host: '127.0.0.1', port, path: '/json', timeout: timeoutMs, headers: { accept: 'application/json' } },
            (response) => {
                if (response.statusCode !== 200) {
                    response.resume();
                    resolve(OFF);
                    return;
                }
                /** @type {Buffer[]} */
                const chunks = [];
                let size = 0;
                response.on('data', (chunk) => {
                    size += chunk.length;
                    if (size > 4 * 1024 * 1024) {
                        request.destroy();
                        return;
                    }
                    chunks.push(chunk);
                });
                response.on('end', () => {
                    try {
                        resolve(parse(JSON.parse(Buffer.concat(chunks).toString('utf8'))));
                    } catch {
                        resolve({ kind: 'unlabelled', gpus: [] });
                    }
                });
            },
        );
        request.on('timeout', () => request.destroy());
        request.on('error', () => resolve(OFF));
        request.on('close', () => resolve(OFF));
    });
}

module.exports = { OFF, parse, percent, read };
