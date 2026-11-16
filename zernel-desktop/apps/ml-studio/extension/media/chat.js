// Copyright (C) 2026 Dyber, Inc.
// @ts-check

/**
 * A conversation with a model, inside the web view of the editor.
 *
 * The page cannot reach the network. It sends what is typed to the
 * extension, which talks to the model server, and shows what comes back.
 * A reply arrives as blocks of plain data (src/markdown.js) and every
 * piece of it is put on the page as text: whatever a model writes, it is
 * shown, never run.
 */
(function () {
    'use strict';

    // @ts-ignore: provided by the editor inside a web view
    const vscode = acquireVsCodeApi();
    const root = /** @type {HTMLElement} */ (document.getElementById('chat'));

    /**
     * @typedef {{type: string, text: string}} Span
     * @typedef {{type: string, spans?: Span[], level?: number, lang?: string, text?: string, open?: boolean, ordered?: boolean, start?: number, items?: Span[][]}} Block
     * @typedef {{label: string, result: string, failed: boolean, pending: boolean}} Step
     * @typedef {{role: string, blocks: Block[], raw: string, note: string, problem: string, pending: boolean, steps?: Step[]}} Turn
     */

    /**
     * @param {string} tag
     * @param {{class?: string, text?: string}} [options]
     * @param {(Node | null)[]} [children]
     */
    function el(tag, options = {}, children = []) {
        const node = document.createElement(tag);
        if (options.class) {
            node.className = options.class;
        }
        if (options.text !== undefined) {
            node.textContent = options.text;
        }
        for (const child of children) {
            if (child) {
                node.appendChild(child);
            }
        }
        return node;
    }

    /**
     * @param {string} label
     * @param {() => void} action
     * @param {string} [className]
     */
    function button(label, action, className) {
        const node = /** @type {HTMLButtonElement} */ (el('button', { text: label, class: className }));
        node.type = 'button';
        node.addEventListener('click', action);
        return node;
    }

    /** @param {Span[]} spans */
    function inline(spans) {
        const fragment = document.createDocumentFragment();
        for (const span of spans) {
            if (span.type === 'code') {
                fragment.appendChild(el('code', { text: span.text }));
            } else if (span.type === 'strong') {
                fragment.appendChild(el('strong', { text: span.text }));
            } else if (span.type === 'em') {
                fragment.appendChild(el('em', { text: span.text }));
            } else {
                fragment.appendChild(document.createTextNode(span.text));
            }
        }
        return fragment;
    }

    /** @param {Block} block */
    function blockNode(block) {
        switch (block.type) {
            case 'code': {
                const text = block.text ?? '';
                const bar = el('div', { class: 'code-bar' }, [
                    el('span', { text: block.lang || 'code' }),
                    button('Copy', () => vscode.postMessage({ type: 'copy', text })),
                ]);
                return el('div', { class: 'code' }, [bar, el('pre', {}, [el('code', { text })])]);
            }
            case 'heading': {
                const node = el(`h${Math.min(6, Math.max(3, (block.level ?? 3) + 2))}`);
                node.appendChild(inline(block.spans ?? []));
                return node;
            }
            case 'list': {
                const node = el(block.ordered ? 'ol' : 'ul');
                if (block.ordered && block.start) {
                    node.setAttribute('start', String(block.start));
                }
                for (const item of block.items ?? []) {
                    const li = el('li');
                    li.appendChild(inline(item));
                    node.appendChild(li);
                }
                return node;
            }
            case 'quote': {
                const node = el('blockquote');
                node.appendChild(inline(block.spans ?? []));
                return node;
            }
            case 'rule':
                return el('hr');
            default: {
                const node = el('p');
                node.appendChild(inline(block.spans ?? []));
                return node;
            }
        }
    }

    /**
     * @param {Turn} turn
     * @param {string} model
     */
    function turnNode(turn, model) {
        const mine = turn.role === 'user';
        const steps = turn.steps ?? [];
        const body = el('div', { class: 'said' }, turn.blocks.map(blockNode));
        if (turn.pending && turn.blocks.length === 0) {
            const looking = steps.some((step) => step.pending);
            body.appendChild(el('p', { class: 'quiet', text: looking ? 'Looking it up.' : 'Waiting for the first word.' }));
        }
        // What the model looked up for this reply, each with what it was
        // given, so that the reply can be checked against it.
        let list = null;
        if (steps.length > 0) {
            list = el('ul', { class: 'steps' });
            list.setAttribute('aria-label', 'What the model looked up');
            for (const step of steps) {
                const summary = el('summary', { text: step.pending ? `${step.label} …` : step.failed ? `${step.label}: not done` : step.label });
                const details = el('details', { class: step.failed ? 'step failed' : 'step' }, [summary]);
                if (step.result) {
                    details.appendChild(el('pre', { text: step.result }));
                }
                list.appendChild(el('li', {}, [details]));
            }
        }
        const node = el('article', { class: mine ? 'turn mine' : 'turn' }, [
            el('div', { class: 'who', text: mine ? 'You' : model }),
            list,
            body,
        ]);
        if (turn.problem) {
            const problem = el('p', { class: 'problem', text: turn.problem });
            problem.setAttribute('role', 'alert');
            node.appendChild(problem);
        }
        if (turn.note) {
            node.appendChild(el('div', { class: 'note-line', text: turn.note }));
        }
        return node;
    }

    /** @type {any} */
    let conversation = null;
    /** @type {HTMLElement | null} */
    let transcript = null;
    /** @type {HTMLTextAreaElement | null} */
    let input = null;
    /** @type {HTMLElement | null} */
    let controls = null;

    /** True when the reader is at the end of the conversation, and so wants to follow it. */
    function atEnd() {
        return window.innerHeight + window.scrollY >= document.body.scrollHeight - 80;
    }

    function toEnd() {
        window.scrollTo(0, document.body.scrollHeight);
    }

    function send() {
        if (!input || conversation?.writing) {
            return;
        }
        const text = input.value.trim();
        if (text === '') {
            return;
        }
        vscode.postMessage({ type: 'send', text });
        input.value = '';
        input.style.height = '';
    }

    /** @param {string} value */
    function numberOrNull(value) {
        const text = value.trim();
        if (text === '') {
            return null;
        }
        const number = Number(text);
        return Number.isFinite(number) ? number : null;
    }

    /** Builds the parts of the page that stay while the conversation changes. */
    function build() {
        const where = el('p', { class: conversation.local ? 'where' : 'where leaves', text: conversation.destination });

        const system = /** @type {HTMLTextAreaElement} */ (el('textarea'));
        system.rows = 3;
        system.placeholder = 'For example: You are a support agent for a phone company. Answer in two sentences.';
        system.value = conversation.system;
        const temperature = /** @type {HTMLInputElement} */ (el('input'));
        temperature.type = 'number';
        temperature.min = '0';
        temperature.max = '2';
        temperature.step = '0.1';
        temperature.placeholder = 'as the server sets it';
        temperature.value = conversation.temperature === null ? '' : String(conversation.temperature);
        const maxTokens = /** @type {HTMLInputElement} */ (el('input'));
        maxTokens.type = 'number';
        maxTokens.min = '1';
        maxTokens.step = '1';
        maxTokens.placeholder = 'as the server sets it';
        maxTokens.value = conversation.maxTokens === null ? '' : String(conversation.maxTokens);
        const options = () =>
            vscode.postMessage({
                type: 'options',
                system: system.value,
                temperature: numberOrNull(temperature.value),
                maxTokens: numberOrNull(maxTokens.value),
            });
        for (const field of [system, temperature, maxTokens]) {
            field.addEventListener('input', options);
        }
        const label = (/** @type {string} */ text, /** @type {HTMLElement} */ field, /** @type {string} */ hint) =>
            el('label', {}, [el('span', { text }), field, el('small', { text: hint })]);
        const summary = el('summary', { text: 'Instructions and settings' });
        const settings = el('details', { class: 'settings' }, [
            summary,
            label('Instructions for the model', system, 'Sent before the conversation as the system message. Empty sends none.'),
            el('div', { class: 'pair' }, [
                label('Temperature', temperature, '0 to 2. Lower is more predictable.'),
                label('Longest reply, in tokens', maxTokens, 'The model stops there, even in the middle of a sentence.'),
            ]),
        ]);

        // Whether the model may look at runs, models and data files. Shown,
        // not tucked away: for a server somewhere else it decides what
        // leaves the machine.
        const toolsBox = /** @type {HTMLInputElement} */ (el('input'));
        toolsBox.type = 'checkbox';
        toolsBox.checked = conversation.tools;
        toolsBox.addEventListener('change', () => vscode.postMessage({ type: 'tools', on: toolsBox.checked }));
        const toolsHint = el('small', { text: conversation.toolsHint });
        const toolsRow = el('label', { class: 'tools' }, [
            toolsBox,
            el('span', {}, [el('span', { text: 'Let the model look at your runs, saved models and data files' }), toolsHint]),
        ]);

        const title = el('h1');
        const header = el('header', {}, [
            el('div', { class: 'title' }, [title, button('Change model', () => vscode.postMessage({ type: 'changeModel' }))]),
            where,
            toolsRow,
            settings,
        ]);

        transcript = el('section', { class: 'transcript' });
        transcript.setAttribute('aria-label', 'Conversation');

        input = /** @type {HTMLTextAreaElement} */ (el('textarea', { class: 'ask' }));
        input.rows = 2;
        input.placeholder = 'Write to the model. Enter sends, Shift+Enter starts a new line.';
        input.setAttribute('aria-label', 'Message');
        input.addEventListener('keydown', (event) => {
            if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
                event.preventDefault();
                send();
            }
        });
        input.addEventListener('input', () => {
            if (input) {
                input.style.height = 'auto';
                input.style.height = `${Math.min(input.scrollHeight, 240)}px`;
            }
        });
        controls = el('div', { class: 'controls' });
        const composer = el('footer', {}, [input, controls]);

        root.replaceChildren(header, transcript, composer);
        return { title, where, toolsBox, toolsHint };
    }

    /** @type {{title: HTMLElement, where: HTMLElement, toolsBox: HTMLInputElement, toolsHint: HTMLElement} | null} */
    let fixed = null;

    function render() {
        if (!conversation) {
            return;
        }
        const follow = atEnd();
        if (!fixed || !transcript || !controls) {
            fixed = build();
        }
        document.title = conversation.model;
        fixed.title.textContent = conversation.model;
        fixed.where.textContent = conversation.destination;
        fixed.where.className = conversation.local ? 'where' : 'where leaves';
        fixed.toolsBox.checked = conversation.tools;
        fixed.toolsHint.textContent = conversation.toolsHint;
        if (conversation.draft && input && input.value === '') {
            input.value = conversation.draft;
            input.setSelectionRange(input.value.length, input.value.length);
        }

        if (transcript) {
            if (conversation.turns.length === 0) {
                transcript.replaceChildren(
                    el('p', {
                        class: 'quiet empty',
                        text: 'Nothing said yet. The conversation is kept in this tab only, and is gone when the tab is closed.',
                    }),
                );
            } else {
                transcript.replaceChildren(
                    ...conversation.turns.map((/** @type {Turn} */ turn) => turnNode(turn, conversation.model)),
                );
            }
        }
        if (controls) {
            const buttons = [
                conversation.writing
                    ? button('Stop', () => vscode.postMessage({ type: 'stop' }))
                    : button('Send', send, 'primary'),
            ];
            if (conversation.turns.length > 0 && !conversation.writing) {
                buttons.push(button('Start over', () => vscode.postMessage({ type: 'clear' })));
            }
            controls.replaceChildren(...buttons);
        }
        if (follow) {
            toEnd();
        }
    }

    window.addEventListener('message', (event) => {
        const message = event.data;
        if (message.type === 'conversation') {
            const first = conversation === null;
            conversation = message;
            render();
            if (first && input) {
                input.focus();
            }
        } else if (message.type === 'turn' && conversation && transcript) {
            // One reply being written: only its part of the page changes.
            conversation.turns[message.index] = message.turn;
            const follow = atEnd();
            const old = transcript.children[message.index];
            const fresh = turnNode(message.turn, conversation.model);
            if (old) {
                transcript.replaceChild(fresh, old);
            } else {
                transcript.appendChild(fresh);
            }
            if (follow) {
                toEnd();
            }
        }
    });

    vscode.postMessage({ type: 'ready' });
})();
