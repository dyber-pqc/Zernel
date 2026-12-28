// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * A conversation in which the model may look things up: the model asks for
 * a tool, the tool server of zernel answers, the answer goes back to the
 * model, until the model answers in words.
 *
 * The tools only read what zernel recorded. What they give is shown in the
 * conversation, so that what the model was told can be checked against
 * what it says. Nothing here touches the editor or the network: the model
 * and the tools are passed in, and tests pass stand-ins.
 */

/** Rounds of tool calls before the model is asked to answer without more. */
const MAX_ROUNDS = 6;
/** Tool calls taken from one reply. More are answered as not made. */
const MAX_CALLS = 8;

/**
 * Sent before the conversation when the model may use the tools. Short:
 * small models follow short instructions better.
 */
const GUIDE =
    'You can look at what Zernel recorded on this machine with the tools you are given: training runs (their settings, how each metric went, their logs), saved models and data files. ' +
    'Before you say anything about a run, a model or a data file, look it up with a tool. When you do not know the id of a run, call list_runs first; never make an id up. ' +
    'Use only numbers the tools gave you, and say which run or file they are from. ' +
    'The tools only read: they cannot change, run or delete anything.';

/**
 * @typedef {{name: string, description: string, inputSchema: Record<string, unknown>}} ListedTool
 * @typedef {{type: 'function', function: {name: string, description: string, parameters: Record<string, unknown>}}} ModelTool
 * @typedef {{id: string, name: string, arguments: string}} ToolCall
 *
 * @typedef {Object} Step
 * @property {string} name the tool
 * @property {string} label what it did, in words
 * @property {string} result what it gave, as the model was given it
 * @property {boolean} failed true when the tool could not do what was asked
 * @property {boolean} pending true while it is being called
 */

/**
 * The tools as the chat completions API takes them.
 * @param {ListedTool[]} listed
 * @returns {ModelTool[]}
 */
function toolsForModel(listed) {
    return listed.map((tool) => ({
        type: 'function',
        function: { name: tool.name, description: tool.description, parameters: tool.inputSchema },
    }));
}

/**
 * The arguments a model wrote for a tool. Models write them as JSON text,
 * some with text around it, and some servers hand over an object.
 * @param {unknown} written
 * @returns {Record<string, unknown>}
 */
function parseArguments(written) {
    if (written && typeof written === 'object' && !Array.isArray(written)) {
        return /** @type {Record<string, unknown>} */ (written);
    }
    const text = typeof written === 'string' ? written.trim() : '';
    if (text === '') {
        return {};
    }
    /** @param {string} candidate */
    const object = (candidate) => {
        const value = JSON.parse(candidate);
        if (value && typeof value === 'object' && !Array.isArray(value)) {
            return value;
        }
        throw new Error('not an object');
    };
    try {
        return object(text);
    } catch {
        const start = text.indexOf('{');
        const end = text.lastIndexOf('}');
        if (start !== -1 && end > start) {
            try {
                return object(text.slice(start, end + 1));
            } catch {
                // Falls through.
            }
        }
    }
    throw new Error(`The arguments are not a JSON object: ${text.slice(0, 200)}`);
}

/** The last part of a run id, which is how runs are told apart in a line. @param {unknown} id */
function shortRun(id) {
    const text = String(id ?? '').trim();
    return /^exp-\d{8}-\d{6}-[0-9a-f]+$/i.test(text) ? text.slice(text.lastIndexOf('-') + 1) : text;
}

/**
 * What a call of a tool did, in words, for the conversation.
 * @param {string} name
 * @param {Record<string, unknown>} args
 */
function label(name, args) {
    const text = (/** @type {unknown} */ value) => String(value ?? '').trim();
    switch (name) {
        case 'list_runs': {
            let line = 'Listed the runs';
            if (text(args.tag)) {
                line += ` with the tag ${text(args.tag)}`;
            }
            if (text(args.state)) {
                line += ` that are ${text(args.state)}`;
            }
            if (text(args.order_by)) {
                line += ` by ${text(args.order_by)}, ${args.highest_first === true || args.highest_first === 'true' ? 'highest' : 'lowest'} first`;
            }
            return line;
        }
        case 'get_run':
            return `Looked at run ${shortRun(args.run_id)}`;
        case 'get_metric_history':
            return `Read the history of ${text(args.metric) || 'a metric'} in run ${shortRun(args.run_id)}`;
        case 'compare_runs': {
            const ids = Array.isArray(args.run_ids) ? args.run_ids : text(args.run_ids).split(/[\s,]+/);
            return `Compared runs ${ids.filter((id) => text(id)).map(shortRun).join(', ')}`;
        }
        case 'list_models':
            return 'Listed the saved models';
        case 'check_model':
            return `Checked the model ${text(args.model)}`;
        case 'list_datasets':
            return 'Listed the data files';
        case 'summarise_dataset':
            return `Summarised ${text(args.path)}`;
        case 'get_dataset_rows':
            return `Read rows of ${text(args.path)}`;
        default:
            return `Used the tool ${name}`;
    }
}

/**
 * A conversation turn in which the model may call tools.
 *
 * `send` sends the messages, with the tools when given, and gives the
 * reply with any tool calls in it. `call` calls a tool. `onStep` is told
 * of each call as it starts and ends, and `steps` collects them.
 *
 * @template {{text: string, toolCalls?: ToolCall[], finish: string | null}} R
 * @param {Object} options
 * @param {(messages: any[], tools: ModelTool[] | undefined) => Promise<R>} options.send
 * @param {(name: string, args: Record<string, unknown>) => Promise<{text: string, isError: boolean}>} options.call
 * @param {any[]} options.messages the conversation so far; not changed
 * @param {ModelTool[]} options.tools
 * @param {Step[]} options.steps
 * @param {(step: Step) => void} [options.onStep]
 * @param {() => boolean} [options.stopped]
 * @param {number} [options.maxRounds]
 * @returns {Promise<{reply: R, rounds: number}>}
 */
async function converse(options) {
    const messages = [...options.messages];
    const known = new Set(options.tools.map((tool) => tool.function.name));
    const maxRounds = options.maxRounds ?? MAX_ROUNDS;
    for (let round = 0; ; round++) {
        // After the last round the model is asked without tools, so that it
        // answers with what it has.
        const offered = round < maxRounds && options.tools.length > 0 ? options.tools : undefined;
        const reply = await options.send(messages, offered);
        const calls = offered ? (reply.toolCalls ?? []) : [];
        if (calls.length === 0 || reply.finish === 'stopped' || options.stopped?.()) {
            return { reply, rounds: round };
        }
        const ids = calls.map((call, i) => call.id || `call_${round}_${i}`);
        messages.push({
            role: 'assistant',
            content: reply.text ?? '',
            tool_calls: calls.map((call, i) => ({
                id: ids[i],
                type: 'function',
                function: { name: call.name, arguments: call.arguments || '{}' },
            })),
        });
        for (const [i, call] of calls.entries()) {
            /** @type {Step} */
            const step = { name: call.name, label: `Used the tool ${call.name}`, result: '', failed: false, pending: true };
            let answer;
            if (i >= MAX_CALLS) {
                answer = { text: `Not called: at most ${MAX_CALLS} tools are called from one reply.`, isError: true };
            } else if (!known.has(call.name)) {
                answer = { text: `There is no tool ${call.name}. The tools are: ${[...known].join(', ')}.`, isError: true };
            } else {
                let args;
                try {
                    args = parseArguments(call.arguments);
                    step.label = label(call.name, args);
                } catch (error) {
                    answer = { text: error instanceof Error ? error.message : String(error), isError: true };
                }
                if (!answer) {
                    options.steps.push(step);
                    options.onStep?.(step);
                    try {
                        answer = await options.call(call.name, /** @type {Record<string, unknown>} */ (args));
                    } catch (error) {
                        answer = { text: error instanceof Error ? error.message : String(error), isError: true };
                    }
                }
            }
            if (!options.steps.includes(step)) {
                options.steps.push(step);
            }
            step.result = answer.text;
            step.failed = answer.isError;
            step.pending = false;
            options.onStep?.(step);
            messages.push({ role: 'tool', tool_call_id: ids[i], content: answer.text });
            if (options.stopped?.()) {
                return { reply: { ...reply, text: '', finish: 'stopped' }, rounds: round + 1 };
            }
        }
    }
}

module.exports = { GUIDE, MAX_CALLS, MAX_ROUNDS, converse, label, parseArguments, shortRun, toolsForModel };
