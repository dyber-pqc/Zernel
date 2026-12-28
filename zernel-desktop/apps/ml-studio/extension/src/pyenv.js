// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * The Zernel ML environment, as the editor sees it.
 *
 * `zernel install` keeps the Python tools of a user in one environment,
 * `~/.zernel/ml-env`, and `zernel run` starts scripts with it. The editor
 * should run Python files and notebooks with the same one, or a notebook
 * would not find the PyTorch that was just installed.
 *
 * The environment does not exist until the first install. Pointing the
 * editor at it with a setting shows a warning for as long as it is missing,
 * so it is chosen here instead: once, for each folder, as soon as it exists.
 * After that the choice is the user's, and is not touched again.
 *
 * This file knows nothing of the editor, so that it can be tested.
 */

const os = require('node:os');
const path = require('node:path');

/** The extension whose interpreter is set. */
const PYTHON_EXTENSION = 'ms-python.python';

/** Where "this folder was pointed at the environment" is remembered. */
const REMEMBERED = 'zernel.mlEnvironmentChosen';

/**
 * The interpreter of the Zernel ML environment, whether or not it exists.
 * `ZERNEL_ML_ENV` moves the environment, as it does for `zernel`.
 * @param {NodeJS.ProcessEnv} [env]
 * @param {string} [home]
 */
function interpreterPath(env = process.env, home = os.homedir()) {
    const moved = (env.ZERNEL_ML_ENV ?? '').trim();
    const dir = moved !== '' ? moved : path.join(home, '.zernel', 'ml-env');
    return path.join(dir, 'bin', 'python');
}

/**
 * True when two paths name the same file as written. Links are not followed:
 * the interpreter of an environment is a link to the Python of the system,
 * and following it would make every environment look like that one.
 * @param {string | undefined | null} a
 * @param {string | undefined | null} b
 */
function samePath(a, b) {
    if (!a || !b) {
        return false;
    }
    return path.normalize(a) === path.normalize(b);
}

/**
 * What to do about the interpreter of a folder.
 * @param {{ exists: boolean, chosenBefore: boolean, active: string | undefined, target: string }} facts
 * @returns {'wait' | 'leave' | 'remember' | 'choose'}
 *   wait: the environment is not there yet, look again later.
 *   leave: it was chosen for this folder before; the rest is the user's.
 *   remember: it is the interpreter already; only note that.
 *   choose: make it the interpreter, and note that.
 */
function decide(facts) {
    if (!facts.exists) {
        return 'wait';
    }
    if (facts.chosenBefore) {
        return 'leave';
    }
    return samePath(facts.active, facts.target) ? 'remember' : 'choose';
}

module.exports = { PYTHON_EXTENSION, REMEMBERED, interpreterPath, samePath, decide };
