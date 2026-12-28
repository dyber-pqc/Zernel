// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * How a machine is described in the Machines list. Nothing here touches
 * the editor, so all of it is tested with plain Node.
 */

const format = require('./format');

/**
 * @typedef {import('./cli').Machine} Machine
 */

/**
 * What the list says of a machine after its name: where it is, and what
 * the last check found. Worded here so that it can be tested without an
 * editor.
 * @param {Machine} machine
 * @returns {string}
 */
function describe(machine) {
    const where = machine.address ?? '';
    const checked = machine.checked;
    if (!checked) {
        return [where, 'not checked yet'].filter(Boolean).join(' · ');
    }
    if (checked.problemCode === 'unknown-host-key') {
        return [where, 'host key not trusted yet'].filter(Boolean).join(' · ');
    }
    if (checked.problemCode === 'changed-host-key') {
        return [where, 'host key changed'].filter(Boolean).join(' · ');
    }
    if (!checked.reachable || checked.problem) {
        return [where, 'not usable'].filter(Boolean).join(' · ');
    }
    const parts = [where];
    if (machine.postQuantum === true) {
        parts.push('post-quantum');
    } else if (machine.postQuantum === false) {
        parts.push('not post-quantum');
    }
    if (checked.gpus.length > 0) {
        parts.push(checked.gpus.length === 1 ? '1 GPU' : `${checked.gpus.length} GPUs`);
    }
    if (checked.pythonMissing) {
        parts.push('no Python');
    }
    return parts.filter(Boolean).join(' · ');
}

/**
 * The longer account of a machine, for its tooltip.
 * @param {Machine} machine
 * @returns {string}
 */
function account(machine) {
    const lines = [`${machine.name}${machine.address ? ` (${machine.address})` : ''}`];
    const checked = machine.checked;
    if (!checked) {
        lines.push('Not checked yet. Check it to see whether it can be used, and how the connection is protected.');
        return lines.join('\n\n');
    }
    if (checked.problem) {
        lines.push(checked.problem);
    }
    if (checked.reachable) {
        lines.push(`Key exchange: ${machine.kexLabel ?? 'not read'}`);
    }
    if (checked.hostKey) {
        lines.push(`Host key: ${checked.hostKey}`);
    }
    /** @type {string[]} */
    const about = [];
    if (checked.os) {
        about.push(checked.os);
    }
    if (checked.cpus !== null) {
        about.push(`${checked.cpus} processors`);
    }
    if (checked.memoryMib !== null) {
        about.push(`${format.memory(checked.memoryMib * 1024 * 1024)} of memory`);
    }
    if (about.length > 0) {
        lines.push(about.join(', '));
    }
    if (checked.reachable && !checked.problem) {
        lines.push(checked.gpus.length > 0 ? `GPUs: ${checked.gpus.join('; ')}` : 'No NVIDIA GPU seen (no nvidia-smi, or no GPU).');
        lines.push(
            checked.pythonMissing
                ? `${machine.python} was not found there. Set the Python runs start with.`
                : `Runs start with ${machine.python}${checked.pythonVersion ? ` (Python ${checked.pythonVersion})` : ''}.`,
        );
        lines.push(checked.rsync ? 'The folder is copied with rsync: only what changed.' : 'No rsync there: the whole folder is copied each time.');
    }
    if (checked.at) {
        lines.push(`Checked ${format.dateTime(checked.at)}.`);
    }
    return lines.join('\n\n');
}

module.exports = { describe, account };
