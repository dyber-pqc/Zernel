// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * Splits what someone typed into the arguments box into separate
 * arguments, the way a shell would: spaces separate, quotes keep spaces,
 * a backslash keeps the next character. Nothing is expanded: no variables,
 * no wildcards, no commands. The result is handed to the script as it is.
 */

/**
 * @param {string} line
 * @returns {string[]}
 * @throws {Error} when a quote is left open
 */
function split(line) {
    /** @type {string[]} */
    const args = [];
    let current = '';
    let started = false;
    /** @type {'"' | "'" | null} */
    let quote = null;

    for (let i = 0; i < line.length; i++) {
        const c = line[i];
        if (quote === "'") {
            if (c === "'") {
                quote = null;
            } else {
                current += c;
            }
        } else if (quote === '"') {
            if (c === '"') {
                quote = null;
            } else if (c === '\\' && i + 1 < line.length && '"\\'.includes(line[i + 1])) {
                current += line[++i];
            } else {
                current += c;
            }
        } else if (c === '"' || c === "'") {
            quote = c;
            started = true;
        } else if (c === '\\' && i + 1 < line.length) {
            current += line[++i];
            started = true;
        } else if (/\s/.test(c)) {
            if (started || current !== '') {
                args.push(current);
                current = '';
                started = false;
            }
        } else {
            current += c;
        }
    }
    if (quote !== null) {
        throw new Error(`A ${quote === '"' ? 'double' : 'single'} quote is not closed.`);
    }
    if (started || current !== '') {
        args.push(current);
    }
    return args;
}

/**
 * The opposite of split, for showing arguments back in the box.
 * @param {string[]} args
 */
function join(args) {
    return args
        .map((arg) => (arg === '' || /[\s"'\\]/.test(arg) ? `"${arg.replace(/(["\\])/g, '\\$1')}"` : arg))
        .join(' ');
}

/**
 * True when an argument looks like it names a secret (--api-key, --token).
 * zernel does not keep the values of such arguments in the record of a
 * run, and ML Studio does not remember a line that holds one either.
 * @param {string[]} args
 */
function holdsSecret(args) {
    return args.some((arg) => /^--?[^=]*(key|token|secret|password|passwd|credential|auth|bearer)/i.test(arg));
}

module.exports = { holdsSecret, join, split };
