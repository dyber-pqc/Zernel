// Copyright (C) 2026 Dyber, Inc.
// @ts-check

/**
 * The page of a run, inside the web view of the editor.
 *
 * It lays out what the extension sends (src/page.js decides what that is)
 * and draws the charts. It keeps no data of its own and reads nothing from
 * the machine: buttons send a message back to the extension, which does
 * the work. Everything is put on the page as text, never as HTML.
 */
(function () {
    'use strict';

    /** @typedef {import('../src/page').Page} Page */
    /** @typedef {import('../src/page').Chart} Chart */
    /** @typedef {import('../src/page').Head} Head */
    /** @typedef {import('../src/page').Table} Table */

    // @ts-ignore: provided by the editor inside a web view
    const vscode = acquireVsCodeApi();
    /** @type {typeof import('./chart.js')} */
    // @ts-ignore: media/chart.js is loaded before this file
    const charting = window.ZernelChart;
    const SVG = 'http://www.w3.org/2000/svg';
    const CHART_HEIGHT = 204;

    const root = /** @type {HTMLElement} */ (document.getElementById('page'));
    /** @type {Page | null} */
    let page = null;
    /** Chart cards by metric name, kept across updates so a live chart does not flicker. */
    /** @type {Map<string, {card: HTMLElement, svg: SVGSVGElement, value: HTMLElement, readout: HTMLElement, chart: Chart}>} */
    const cards = new Map();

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
     * @param {string} tag
     * @param {Record<string, string | number>} attributes
     */
    function svgEl(tag, attributes) {
        const node = document.createElementNS(SVG, tag);
        for (const [name, value] of Object.entries(attributes)) {
            node.setAttribute(name, String(value));
        }
        return node;
    }

    /**
     * @param {string} label
     * @param {Record<string, string>} message
     */
    function button(label, message) {
        const node = /** @type {HTMLButtonElement} */ (el('button', { text: label }));
        node.type = 'button';
        node.addEventListener('click', () => vscode.postMessage(message));
        return node;
    }

    /** @param {Head} head */
    function headBlock(head) {
        const actions = el('div', { class: 'actions' });
        if (page && page.mode === 'compare') {
            actions.appendChild(button('Open this run', { type: 'openRun', id: head.id }));
        }
        if (head.hasLog) {
            actions.appendChild(button('Open log', { type: 'openLog', id: head.id }));
        }
        if (page && page.mode === 'run') {
            actions.appendChild(button('Compare with another run', { type: 'compare', id: head.id }));
            actions.appendChild(button('Ask a model about it', { type: 'askModel', id: head.id }));
        }
        if (head.canFollow && page && page.mode === 'run') {
            actions.insertBefore(button('Follow It Again', { type: 'follow', id: head.id }), actions.firstChild);
        }
        actions.appendChild(button('Copy ID', { type: 'copyId', id: head.id }));

        const facts = el('dl', { class: 'facts' });
        for (const [label, value] of head.facts) {
            facts.appendChild(el('div', {}, [el('dt', { text: label }), el('dd', { text: value, title: value })]));
        }

        return el('section', { class: 'head' }, [
            el('div', { class: 'title' }, [
                head.letter ? el('span', { class: `letter letter-${head.letter.toLowerCase()}`, text: head.letter }) : null,
                el(page && page.mode === 'run' ? 'h1' : 'h2', { text: head.name }),
                el('span', { class: `state state-${head.state}` }, [
                    el('span', { class: 'dot' }),
                    document.createTextNode(head.stateLabel),
                ]),
            ]),
            el('div', { class: 'id', text: head.id }),
            facts,
            head.followNote ? el('p', { class: 'quiet follow-note', text: head.followNote }) : null,
            actions,
        ]);
    }

    /**
     * @param {string} title
     * @param {Table} table
     */
    function tableBlock(title, table) {
        const section = el('section', {}, [el('h3', { text: title })]);
        if (table.rows.length === 0) {
            section.appendChild(el('p', { class: 'quiet', text: table.empty }));
            return section;
        }
        const head = el('tr');
        table.columns.forEach((column, i) => {
            const th = el('th', { text: column });
            th.setAttribute('scope', 'col');
            if (i > 0) {
                th.className = 'value';
            }
            head.appendChild(th);
        });
        const body = el('tbody');
        for (const row of table.rows) {
            const tr = el('tr', { class: row.quiet ? 'same' : '' });
            row.cells.forEach((cell, i) => {
                const td = el(i === 0 ? 'th' : 'td', { text: cell });
                if (i === 0) {
                    td.setAttribute('scope', 'row');
                } else {
                    td.className = cell === '' ? 'value none' : 'value';
                }
                tr.appendChild(td);
            });
            body.appendChild(tr);
        }
        section.appendChild(el('table', {}, [el('thead', {}, [head]), body]));
        return section;
    }

    /**
     * The tags and the note of a run, with the buttons that change them.
     * @param {NonNullable<Page['said']>} said
     * @param {string} id
     */
    function saidBlock(said, id) {
        const tags = el('div', { class: 'tags' });
        for (const tag of said.tags) {
            const off = button('\u00d7', { type: 'removeTag', id, tag });
            off.className = 'tag-off';
            off.setAttribute('aria-label', `Take off the tag ${tag}`);
            tags.appendChild(el('span', { class: 'tag' }, [document.createTextNode(tag), off]));
        }
        tags.appendChild(button('Add a Tag', { type: 'addTag', id }));
        return el('section', { class: 'said' }, [
            el('h3', { text: 'Tags and note' }),
            tags,
            said.note ? el('p', { class: 'note-text', text: said.note }) : el('p', { class: 'quiet', text: 'No note. A note is yours: what you tried, and what you made of it.' }),
            el('div', { class: 'actions' }, [button(said.note ? 'Edit the Note' : 'Write a Note', { type: 'editNote', id })]),
        ]);
    }

    /**
     * The files a run wrote.
     * @param {NonNullable<Page['files']>} files
     * @param {string} id
     */
    function filesBlock(files, id) {
        const section = el('section', {}, [el('h3', { text: files.title }), el('p', { class: 'quiet', text: files.note })]);
        if (files.rows.length === 0) {
            return section;
        }
        const head = el('tr');
        for (const [column, numeric] of /** @type {[string, boolean][]} */ ([
            ['File', false],
            ['Size', true],
            ['Written', false],
            ['', false],
        ])) {
            const th = el('th', { text: column, class: numeric ? 'value' : '' });
            th.setAttribute('scope', 'col');
            head.appendChild(th);
        }
        const body = el('tbody');
        for (const row of files.rows) {
            const name = el('th', { text: row.path, class: 'path' });
            name.setAttribute('scope', 'row');
            const save = row.canSave ? button('Save as a Model', { type: 'saveModel', id, path: row.path }) : null;
            if (save) {
                save.setAttribute('aria-label', `Save ${row.path} as a model`);
            }
            const fetch = row.canFetch ? button('Fetch', { type: 'fetch', id, path: row.path }) : null;
            if (fetch) {
                fetch.setAttribute('aria-label', `Fetch ${row.path} to the folder here`);
            }
            const fetched = row.fetched && !save ? el('span', { class: 'quiet', text: 'here too' }) : null;
            body.appendChild(
                el('tr', {}, [name, el('td', { text: row.size, class: 'value' }), el('td', { text: row.written }), el('td', { class: 'act' }, [fetch, save, fetched])]),
            );
        }
        section.appendChild(el('table', { class: 'files' }, [el('thead', {}, [head]), body]));
        return section;
    }

    /** @param {Chart} chart */
    function latestText(chart) {
        if (chart.lines.length === 1) {
            return chart.latest[0];
        }
        return chart.latest.map((value, i) => `${i === 0 ? 'A' : 'B'} ${value || 'none'}`).join('   ');
    }

    /** @param {Chart} chart */
    function chartCard(chart) {
        const value = el('span', { class: 'latest' });
        const readout = el('div', { class: 'readout', text: ' ' });
        const svg = /** @type {SVGSVGElement} */ (svgEl('svg', { height: CHART_HEIGHT, role: 'img' }));
        const card = el('div', { class: 'chart' }, [
            el('div', { class: 'chart-head' }, [el('span', { class: 'name', text: chart.title ?? chart.name }), value]),
            /** @type {any} */ (svg),
            readout,
        ]);
        return { card, svg, value, readout, chart };
    }

    /** @param {{card: HTMLElement, svg: SVGSVGElement, value: HTMLElement, readout: HTMLElement, chart: Chart}} entry */
    function draw(entry) {
        const { svg, chart, readout } = entry;
        entry.value.textContent = latestText(chart);
        const width = Math.floor(entry.card.clientWidth) - 2;
        if (width <= 0) {
            return;
        }
        const at = charting.layout({ lines: chart.lines, axis: chart.axis, width, height: CHART_HEIGHT, fromZero: chart.fromZero === true });
        svg.replaceChildren();
        svg.setAttribute('width', String(at.width));
        svg.setAttribute('viewBox', `0 0 ${at.width} ${at.height}`);
        svg.setAttribute(
            'aria-label',
            `${chart.title ?? chart.name} against ${at.xTitle}. Last value: ${latestText(chart).replace(/\s+/g, ' ')}.`,
        );

        for (const tick of at.yTicks) {
            svg.appendChild(svgEl('line', { class: 'grid', x1: at.plot.x0, x2: at.plot.x1, y1: tick.pos, y2: tick.pos }));
            const label = svgEl('text', { class: 'tick', x: at.plot.x0 - 8, y: tick.pos + 4, 'text-anchor': 'end' });
            label.textContent = tick.label;
            svg.appendChild(label);
        }
        for (const tick of at.xTicks) {
            const label = svgEl('text', { class: 'tick', x: tick.pos, y: at.plot.y1 + 16, 'text-anchor': 'middle' });
            label.textContent = tick.label;
            svg.appendChild(label);
        }
        const title = svgEl('text', {
            class: 'tick axis-title',
            x: (at.plot.x0 + at.plot.x1) / 2,
            y: at.plot.y1 + 33,
            'text-anchor': 'middle',
        });
        title.textContent = at.xTitle;
        svg.appendChild(title);

        at.paths.forEach((d, i) => {
            if (d) {
                svg.appendChild(svgEl('path', { class: `line line-${i === 0 ? 'a' : 'b'}`, d }));
            }
            const dot = at.dots[i];
            if (dot) {
                svg.appendChild(svgEl('circle', { class: `point point-${i === 0 ? 'a' : 'b'}`, cx: dot.x, cy: dot.y, r: 3 }));
            }
        });

        // Reading a value by pointing: a rule at the nearest reading.
        const rule = svgEl('line', { class: 'rule', y1: at.plot.y0, y2: at.plot.y1, visibility: 'hidden' });
        svg.appendChild(rule);
        const marks = chart.lines.map((_, i) => {
            const mark = svgEl('circle', { class: `point point-${i === 0 ? 'a' : 'b'}`, r: 3.5, visibility: 'hidden' });
            svg.appendChild(mark);
            return mark;
        });
        const area = svgEl('rect', {
            class: 'hover',
            x: at.plot.x0,
            y: at.plot.y0,
            width: Math.max(0, at.plot.x1 - at.plot.x0),
            height: Math.max(0, at.plot.y1 - at.plot.y0),
        });
        svg.appendChild(area);

        const unit = chart.axis === 'time' ? 'at' : chart.axis;
        area.addEventListener('pointermove', (event) => {
            const box = svg.getBoundingClientRect();
            const x = at.invertX(/** @type {PointerEvent} */ (event).clientX - box.left);
            /** @type {string[]} */
            const said = [];
            /** @type {number | null} */
            let ruleAt = null;
            chart.lines.forEach((line, i) => {
                const index = charting.nearest(line, x);
                if (index < 0) {
                    marks[i].setAttribute('visibility', 'hidden');
                    return;
                }
                const [px, py] = line[index];
                marks[i].setAttribute('cx', String(at.scaleX(px)));
                marks[i].setAttribute('cy', String(at.scaleY(py)));
                marks[i].setAttribute('visibility', 'visible');
                ruleAt = ruleAt === null ? at.scaleX(px) : ruleAt;
                const where = chart.axis === 'time' ? `${unit} ${seconds(px)}` : `${unit} ${px}`;
                const who = chart.lines.length > 1 ? `${i === 0 ? 'A' : 'B'} ` : '';
                said.push(`${who}${where}: ${short(py)}`);
            });
            if (ruleAt !== null) {
                rule.setAttribute('x1', String(ruleAt));
                rule.setAttribute('x2', String(ruleAt));
                rule.setAttribute('visibility', 'visible');
            }
            readout.textContent = said.join('     ') || ' ';
        });
        area.addEventListener('pointerleave', () => {
            rule.setAttribute('visibility', 'hidden');
            marks.forEach((mark) => mark.setAttribute('visibility', 'hidden'));
            readout.textContent = ' ';
        });
    }

    /** @param {number} value */
    function short(value) {
        return String(Number(value.toPrecision(5)));
    }

    /** @param {number} secs */
    function seconds(secs) {
        if (secs < 120) {
            return `${Number(secs.toFixed(1))} s`;
        }
        if (secs < 7200) {
            return `${Number((secs / 60).toFixed(1))} min`;
        }
        return `${Number((secs / 3600).toFixed(2))} h`;
    }

    function render() {
        if (!page) {
            return;
        }
        document.title = page.title;

        const heads = el('div', { class: page.mode === 'compare' ? 'heads two' : 'heads' }, page.heads.map(headBlock));

        // Charts are kept by name: one that is already on the page is
        // redrawn in place, so a run in progress updates without a jump.
        // Asked for by a name of its own: the grid of what the run used of
        // the machine is a grid of charts too, and can be on the page
        // before this one is, when a run is looked at before it prints.
        let grid = /** @type {HTMLElement | null} */ (root.querySelector('.metric-charts'));
        if (!grid) {
            grid = el('div', { class: 'charts metric-charts' });
        }
        // What the run used of the machine has charts of its own, in a
        // grid of their own, kept and redrawn the same way.
        let useGrid = /** @type {HTMLElement | null} */ (root.querySelector('.use-charts'));
        if (!useGrid) {
            useGrid = el('div', { class: 'charts use-charts' });
        }
        const useCharts = page.use ? page.use.charts : [];
        const wanted = new Set([...page.charts, ...useCharts].map((c) => c.name));
        for (const [name, entry] of cards) {
            if (!wanted.has(name)) {
                entry.card.remove();
                cards.delete(name);
            }
        }
        for (const [charts, into] of /** @type {[Chart[], HTMLElement][]} */ ([
            [page.charts, grid],
            [useCharts, useGrid],
        ])) {
            for (const chart of charts) {
                let entry = cards.get(chart.name);
                if (!entry) {
                    entry = chartCard(chart);
                    cards.set(chart.name, entry);
                }
                entry.chart = chart;
                into.appendChild(entry.card);
            }
        }

        const chartSection = el('section', {}, [el('h3', { text: page.mode === 'compare' ? 'Metrics over the runs' : 'Metrics over the run' })]);
        if (page.mode === 'compare' && page.charts.length > 0) {
            chartSection.appendChild(
                el('p', { class: 'legend' }, [
                    el('span', { class: 'key key-a' }),
                    document.createTextNode(`A  ${page.heads[0].name}`),
                    el('span', { class: 'key key-b' }),
                    document.createTextNode(`B  ${page.heads[1].name}`),
                ]),
            );
        }
        if (page.charts.length === 0) {
            chartSection.appendChild(el('p', { class: 'quiet', text: page.chartsEmpty }));
        } else {
            chartSection.appendChild(grid);
        }
        for (const note of page.notes) {
            chartSection.appendChild(el('p', { class: 'quiet note', text: note }));
        }

        /** @type {HTMLElement[]} */
        const sections = [heads];
        if (page.logEnd.length > 0) {
            // For a run that failed, the reason comes before the charts.
            sections.push(
                el('section', {}, [
                    el('h3', { text: 'The end of the log' }),
                    el('pre', { class: 'log-end', text: page.logEnd.join('\n') }),
                ]),
            );
        }
        if (page.said) {
            sections.push(saidBlock(page.said, page.heads[0].id));
        }
        sections.push(chartSection);
        // A run without any metric has been told so once, above the charts.
        if (page.metrics.rows.length > 0) {
            sections.push(tableBlock('Last values', page.metrics));
        }
        sections.push(tableBlock('Settings', page.settings));
        if (page.use) {
            const use = el('section', {}, [el('h3', { text: 'What it used of the machine' })]);
            if (page.use.facts.length > 0) {
                const facts = el('dl', { class: 'facts' });
                for (const [label, value] of page.use.facts) {
                    facts.appendChild(el('div', {}, [el('dt', { text: label }), el('dd', { text: value, title: value })]));
                }
                use.appendChild(facts);
            }
            if (page.use.charts.length > 0) {
                use.appendChild(useGrid);
            }
            use.appendChild(el('p', { class: 'quiet note', text: page.use.note }));
            sections.push(use);
        }
        if (page.files) {
            sections.push(filesBlock(page.files, page.heads[0].id));
        }
        root.replaceChildren(...sections);
        drawAll();
    }

    function drawAll() {
        for (const entry of cards.values()) {
            draw(entry);
        }
    }

    /** @param {string} text */
    function showProblem(text) {
        let banner = root.querySelector('.problem');
        if (!text) {
            if (banner) {
                banner.remove();
            }
            return;
        }
        if (!banner) {
            banner = el('p', { class: 'problem' });
            banner.setAttribute('role', 'alert');
            root.prepend(banner);
        }
        banner.textContent = text;
    }

    window.addEventListener('message', (event) => {
        const message = event.data;
        if (message.type === 'page') {
            page = message.page;
            vscode.setState(message.state);
            render();
        } else if (message.type === 'problem') {
            if (page) {
                showProblem(message.text);
            } else {
                root.replaceChildren(el('p', { class: 'problem', text: message.text }));
            }
        }
    });

    let pending = 0;
    window.addEventListener('resize', () => {
        window.clearTimeout(pending);
        pending = window.setTimeout(drawAll, 60);
    });

    vscode.postMessage({ type: 'ready' });
})();
