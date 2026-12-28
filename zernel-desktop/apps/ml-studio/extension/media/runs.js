// Copyright (C) 2026 Dyber, Inc.
// @ts-check

/**
 * The table of all runs, inside the web view of the editor.
 *
 * It lays out what the extension sends (src/runsTable.js decides what that
 * is) and tells the extension what the user chose: a filter, a tag, the
 * column to order by, the columns to show. It keeps only which rows are
 * ticked. Every value is put on the page as text.
 */
(function () {
    'use strict';

    /**
     * @typedef {import('../src/runsTable').RunsTable} RunsTable
     * @typedef {import('../src/runsTable').View} View
     */

    // @ts-ignore: provided by the editor inside a web view
    const vscode = acquireVsCodeApi();
    const root = /** @type {HTMLElement} */ (document.getElementById('runs'));

    /** @type {View | null} */
    let view = null;
    /** @type {RunsTable | null} */
    let table = null;
    /** The runs that are ticked, in the order they were ticked. @type {string[]} */
    let ticked = [];
    let choosing = false;
    let typing = 0;

    /**
     * @param {string} tag
     * @param {{class?: string, text?: string, title?: string}} [options]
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
        if (options.title) {
            node.title = options.title;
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
     * @param {() => void} press
     */
    function button(label, press) {
        const node = /** @type {HTMLButtonElement} */ (el('button', { text: label }));
        node.type = 'button';
        node.addEventListener('click', press);
        return node;
    }

    /** @param {Partial<View>} change */
    function choose(change) {
        if (!view) {
            return;
        }
        view = { ...view, ...change };
        vscode.setState({ view });
        vscode.postMessage({ type: 'view', view });
    }

    // The frame of the page is made once, so that the filter keeps its
    // text and its cursor while the table under it changes.
    const summary = el('p', { class: 'quiet summary' });
    summary.setAttribute('role', 'status');
    const filter = /** @type {HTMLInputElement} */ (el('input'));
    filter.type = 'search';
    filter.placeholder = 'Filter by name, tag, note, state or setting';
    filter.setAttribute('aria-label', 'Filter the runs');
    filter.addEventListener('input', () => {
        window.clearTimeout(typing);
        typing = window.setTimeout(() => choose({ filter: filter.value }), 120);
    });
    const tagChoice = /** @type {HTMLSelectElement} */ (el('select'));
    tagChoice.setAttribute('aria-label', 'Only runs with this tag');
    tagChoice.addEventListener('change', () => choose({ tag: tagChoice.value === '' ? null : tagChoice.value }));
    const columnsButton = button('Columns', () => {
        choosing = !choosing;
        render();
    });
    const compareButton = button('Compare the Two Chosen', () => {
        if (ticked.length === 2) {
            vscode.postMessage({ type: 'compare', a: ticked[0], b: ticked[1] });
        }
    });
    const refreshButton = button('Refresh', () => vscode.postMessage({ type: 'refresh' }));
    const bar = el('div', { class: 'bar' }, [filter, tagChoice, columnsButton, compareButton, refreshButton]);
    const chooser = el('div', { class: 'chooser' });
    const wrap = el('div', { class: 'table-wrap' });
    const hint = el('p', { class: 'quiet foot' });
    const frame = [el('header', { class: 'runs-head' }, [el('h1', { text: 'Runs' }), summary]), bar, chooser, wrap, hint];

    /** The columns that are shown now, as the keys to send. */
    function shownKeys() {
        return table ? table.choices.filter((choice) => choice.shown).map((choice) => choice.key) : [];
    }

    function renderChooser() {
        columnsButton.setAttribute('aria-expanded', choosing ? 'true' : 'false');
        chooser.hidden = !choosing;
        if (!choosing || !table) {
            chooser.replaceChildren();
            return;
        }
        /** @type {Map<string, HTMLElement>} */
        const groups = new Map();
        for (const choice of table.choices) {
            let group = groups.get(choice.group);
            if (!group) {
                group = el('fieldset', {}, [el('legend', { text: choice.group })]);
                groups.set(choice.group, group);
            }
            const box = /** @type {HTMLInputElement} */ (el('input'));
            box.type = 'checkbox';
            box.checked = choice.shown;
            // The name of a run is what makes a row a run: it stays.
            box.disabled = choice.key === 'name';
            box.addEventListener('change', () => {
                const keys = shownKeys().filter((key) => key !== choice.key);
                choose({ columns: box.checked ? [...keys, choice.key] : keys });
            });
            group.appendChild(el('label', {}, [box, document.createTextNode(` ${choice.label}`)]));
        }
        chooser.replaceChildren(
            ...groups.values(),
            el('div', { class: 'actions' }, [
                button('The Usual Columns', () => choose({ columns: null })),
                button('Done', () => {
                    choosing = false;
                    render();
                    columnsButton.focus();
                }),
            ]),
        );
    }

    function renderTags() {
        if (!table || !view) {
            return;
        }
        const options = [new Option('Any tag', '')];
        for (const tag of table.tags) {
            options.push(new Option(tag, tag));
        }
        tagChoice.replaceChildren(...options);
        tagChoice.value = view.tag !== null && table.tags.includes(view.tag) ? view.tag : '';
        tagChoice.hidden = table.tags.length === 0;
    }

    function renderTable() {
        if (!table || !view) {
            return;
        }
        if (table.rows.length === 0) {
            wrap.replaceChildren(el('p', { class: 'quiet', text: table.empty }));
            return;
        }
        const current = view;
        const head = el('tr', {}, [el('th', { class: 'tick' }, [el('span', { class: 'sr', text: 'Choose' })])]);
        for (const column of table.columns) {
            const th = el('th', { class: column.numeric ? 'value' : '' });
            th.setAttribute('scope', 'col');
            th.setAttribute('aria-sort', column.sorted);
            const press = button(column.label, () => {
                // A column that is ordered already turns round. A new one
                // starts with the largest or the newest where it counts.
                const descending = column.sorted === 'none' ? column.numeric || column.key === 'started' : !current.sort.descending;
                choose({ sort: { key: column.key, descending } });
            });
            press.className = 'sort';
            if (column.sorted !== 'none') {
                press.appendChild(el('span', { class: `way way-${column.sorted}` }));
            }
            th.appendChild(press);
            head.appendChild(th);
        }
        const body = el('tbody');
        for (const row of table.rows) {
            const box = /** @type {HTMLInputElement} */ (el('input'));
            box.type = 'checkbox';
            box.checked = ticked.includes(row.id);
            box.setAttribute('aria-label', `Choose ${row.name}, ${row.id}`);
            box.addEventListener('change', () => {
                ticked = box.checked ? [...ticked, row.id] : ticked.filter((id) => id !== row.id);
                renderChosen();
            });
            const tr = el('tr', {}, [el('td', { class: 'tick' }, [box])]);
            table.columns.forEach((column, i) => {
                const cell = row.cells[i];
                const td = el('td', { class: column.numeric ? 'value' : '' });
                if (cell.title) {
                    td.title = cell.title;
                }
                if (column.key === 'name') {
                    const open = button(cell.text, () => vscode.postMessage({ type: 'openRun', id: row.id }));
                    open.className = 'link';
                    open.setAttribute('aria-label', `Open the run ${cell.text}, ${row.id}`);
                    td.appendChild(open);
                } else if (column.key === 'state') {
                    td.appendChild(el('span', { class: `state state-${row.state}` }, [el('span', { class: 'dot' }), document.createTextNode(cell.text)]));
                } else if (column.key === 'tags') {
                    for (const tag of row.tags) {
                        td.appendChild(el('span', { class: 'tag', text: tag }));
                    }
                } else {
                    td.textContent = cell.text;
                    if (cell.text === '') {
                        td.classList.add('none');
                    }
                }
                tr.appendChild(td);
            });
            body.appendChild(tr);
        }
        const grid = el('table', { class: 'runs' }, [el('thead', {}, [head]), body]);
        grid.setAttribute('aria-label', 'Runs');
        wrap.replaceChildren(grid);
    }

    function renderChosen() {
        compareButton.disabled = ticked.length !== 2;
        hint.textContent =
            ticked.length === 2
                ? ''
                : ticked.length === 0
                  ? 'Tick two runs to compare them. A click on a heading orders the table by that column.'
                  : `${ticked.length} chosen. Compare takes two.`;
    }

    function render() {
        if (!table || !view) {
            return;
        }
        if (root.firstChild !== frame[0]) {
            root.replaceChildren(...frame);
        }
        // A run that is gone from the table cannot stay chosen.
        const there = new Set(table.rows.map((row) => row.id));
        ticked = ticked.filter((id) => there.has(id));
        summary.textContent = table.summary;
        if (document.activeElement !== filter) {
            filter.value = view.filter;
        }
        renderTags();
        renderChooser();
        renderTable();
        renderChosen();
    }

    window.addEventListener('message', (event) => {
        const message = event.data;
        if (message?.type === 'table') {
            table = message.table;
            view = message.view;
            // Kept by the editor, so the choices come back after a restart.
            vscode.setState({ view });
            render();
        } else if (message?.type === 'problem') {
            root.replaceChildren(
                el('h1', { text: 'Runs' }),
                el('p', { class: 'problem', text: String(message.text) }),
                el('div', { class: 'actions' }, [button('Try Again', () => vscode.postMessage({ type: 'refresh' }))]),
            );
        }
    });

    vscode.postMessage({ type: 'ready' });
})();
