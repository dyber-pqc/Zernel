// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * Reads the Markdown a model writes into plain blocks: paragraphs, code,
 * headings, lists, quotes.
 *
 * What a model writes is not to be trusted with a page. So nothing here
 * produces HTML. The page gets these blocks as data and builds its own
 * elements from them, putting every piece in as text. A reply that
 * contains tags or scripts shows them as the characters they are.
 *
 * It reads the common subset and no more. Anything it does not know stays
 * as the text it was.
 */

/**
 * @typedef {{type: 'text' | 'code' | 'strong' | 'em', text: string}} Span
 *
 * @typedef {{type: 'paragraph', spans: Span[]}
 *   | {type: 'heading', level: number, spans: Span[]}
 *   | {type: 'code', lang: string, text: string, open: boolean}
 *   | {type: 'list', ordered: boolean, start?: number, items: Span[][]}
 *   | {type: 'quote', spans: Span[]}
 *   | {type: 'rule'}} Block
 */

const FENCE = /^\s{0,3}(`{3,}|~{3,})\s*([\w+#.-]*)\s*$/;
const HEADING = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const BULLET = /^(\s*)([-*+])\s+(.*)$/;
const NUMBERED = /^(\s*)(\d{1,9})[.)]\s+(.*)$/;
const QUOTE = /^\s{0,3}>\s?(.*)$/;
const RULE = /^\s{0,3}(?:-{3,}|\*{3,}|_{3,})\s*$/;

/**
 * The pieces of a line: plain text, `code`, **strong** and *emphasis*.
 * A link is written out as its text followed by its address, so that where
 * it leads is always in view and nothing on the page can be clicked.
 * @param {string} text
 * @returns {Span[]}
 */
function inline(text) {
    /** @type {Span[]} */
    const spans = [];
    let plain = '';
    const flush = () => {
        if (plain !== '') {
            spans.push({ type: 'text', text: plain });
            plain = '';
        }
    };
    let i = 0;
    while (i < text.length) {
        const rest = text.slice(i);

        // `code`, with as many backticks to close as opened it.
        const ticks = /^`+/.exec(rest);
        if (ticks) {
            const close = rest.indexOf(ticks[0], ticks[0].length);
            if (close !== -1 && rest[close + ticks[0].length] !== '`') {
                flush();
                spans.push({ type: 'code', text: rest.slice(ticks[0].length, close).trim() });
                i += close + ticks[0].length;
                continue;
            }
            plain += ticks[0];
            i += ticks[0].length;
            continue;
        }

        const strong = /^(\*\*|__)(?=\S)([\s\S]*?\S)\1/.exec(rest);
        if (strong) {
            flush();
            spans.push({ type: 'strong', text: strong[2] });
            i += strong[0].length;
            continue;
        }

        // A lone * or _ between spaces is arithmetic or a name, not emphasis.
        const before = i === 0 ? ' ' : text[i - 1];
        const em = /^([*_])(?=\S)([^*_\n]*?\S)\1(?![\w*])/.exec(rest);
        if (em && !/\w/.test(before)) {
            flush();
            spans.push({ type: 'em', text: em[2] });
            i += em[0].length;
            continue;
        }

        const link = /^\[([^\]\n]+)\]\(([^)\s]+)\)/.exec(rest);
        if (link) {
            plain += link[1] === link[2] ? link[1] : `${link[1]} (${link[2]})`;
            i += link[0].length;
            continue;
        }

        plain += text[i];
        i += 1;
    }
    flush();
    return spans;
}

/**
 * @param {string} text what the model wrote, complete or still arriving
 * @returns {Block[]}
 */
function parse(text) {
    /** @type {Block[]} */
    const blocks = [];
    const lines = String(text).replace(/\r\n?/g, '\n').split('\n');
    /** @type {string[]} */
    let paragraph = [];
    const endParagraph = () => {
        if (paragraph.length > 0) {
            blocks.push({ type: 'paragraph', spans: inline(paragraph.join('\n')) });
            paragraph = [];
        }
    };

    let i = 0;
    while (i < lines.length) {
        const line = lines[i];

        const fence = FENCE.exec(line);
        if (fence) {
            endParagraph();
            const mark = fence[1];
            /** @type {string[]} */
            const code = [];
            let open = true;
            i += 1;
            while (i < lines.length) {
                const closing = /^\s{0,3}(`{3,}|~{3,})\s*$/.exec(lines[i]);
                if (closing && closing[1][0] === mark[0] && closing[1].length >= mark.length) {
                    open = false;
                    i += 1;
                    break;
                }
                code.push(lines[i]);
                i += 1;
            }
            blocks.push({ type: 'code', lang: fence[2], text: code.join('\n'), open });
            continue;
        }

        if (line.trim() === '') {
            endParagraph();
            i += 1;
            continue;
        }

        const heading = HEADING.exec(line);
        if (heading) {
            endParagraph();
            blocks.push({ type: 'heading', level: heading[1].length, spans: inline(heading[2]) });
            i += 1;
            continue;
        }

        if (RULE.test(line)) {
            endParagraph();
            blocks.push({ type: 'rule' });
            i += 1;
            continue;
        }

        const first = BULLET.exec(line) ?? NUMBERED.exec(line);
        if (first) {
            endParagraph();
            const ordered = NUMBERED.test(line) && !BULLET.test(line);
            /** @type {string[]} */
            const items = [];
            while (i < lines.length) {
                const item = ordered ? NUMBERED.exec(lines[i]) : BULLET.exec(lines[i]);
                if (item) {
                    items.push(item[3]);
                } else if (items.length > 0 && /^\s+\S/.test(lines[i]) && !FENCE.test(lines[i])) {
                    // An indented line carries the item above it on.
                    items[items.length - 1] += `\n${lines[i].trim()}`;
                } else {
                    break;
                }
                i += 1;
            }
            /** @type {Block} */
            const list = { type: 'list', ordered, items: items.map(inline) };
            // A numbered list that goes on after a paragraph keeps its
            // numbers: models put a blank line between "1." and "2.".
            const start = ordered ? Number(/** @type {RegExpExecArray} */ (NUMBERED.exec(line))[2]) : 1;
            if (start !== 1) {
                list.start = start;
            }
            blocks.push(list);
            continue;
        }

        if (QUOTE.test(line)) {
            endParagraph();
            /** @type {string[]} */
            const quoted = [];
            while (i < lines.length) {
                const part = QUOTE.exec(lines[i]);
                if (!part) {
                    break;
                }
                quoted.push(part[1]);
                i += 1;
            }
            blocks.push({ type: 'quote', spans: inline(quoted.join('\n')) });
            continue;
        }

        paragraph.push(line);
        i += 1;
    }
    endParagraph();
    return blocks;
}

module.exports = { inline, parse };
