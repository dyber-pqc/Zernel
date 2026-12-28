// Copyright (C) 2026 Dyber, Inc.
// @ts-check

/**
 * The arithmetic of a line chart: which metrics to draw, against what, on
 * what scale and with which ticks. It draws nothing itself.
 *
 * The run page loads this file in its web view, and the tests load it in
 * Node, so it is written to work in both.
 */
(function (root, factory) {
    if (typeof module === 'object' && module.exports) {
        module.exports = factory();
    } else {
        /** @type {any} */ (root).ZernelChart = factory();
    }
})(typeof self !== 'undefined' ? self : this, function () {
    'use strict';

    /**
     * @typedef {{t: number, values: Record<string, number>}} Point
     * @typedef {[number, number]} XY
     * @typedef {{pos: number, label: string}} Tick
     */

    /** Readings that say where a run is, not how it is doing. */
    const AXES = ['step', 'epoch'];
    /** Metrics drawn first, in this order. The rest follow by name. */
    const FIRST = ['loss', 'eval_loss', 'accuracy', 'perplexity', 'learning_rate', 'grad_norm', 'throughput'];

    /**
     * The metrics a history holds, in the order they are drawn.
     * @param {Point[][]} histories one per run
     * @returns {string[]}
     */
    function metricNames(histories) {
        /** @type {Set<string>} */
        const seen = new Set();
        for (const points of histories) {
            for (const point of points) {
                for (const name of Object.keys(point.values)) {
                    if (!AXES.includes(name) && Number.isFinite(point.values[name])) {
                        seen.add(name);
                    }
                }
            }
        }
        const rank = (/** @type {string} */ name) => {
            const i = FIRST.indexOf(name);
            return i === -1 ? FIRST.length : i;
        };
        return [...seen].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
    }

    /**
     * True when every reading of a metric, in every run, comes with a count
     * of the kind named, and the count never goes backwards.
     * @param {Point[][]} histories
     * @param {string} name
     * @param {'step' | 'epoch'} count
     */
    function countedBy(histories, name, count) {
        let any = false;
        for (const points of histories) {
            let last = -Infinity;
            for (const point of points) {
                if (!Number.isFinite(point.values[name])) {
                    continue;
                }
                const at = point.values[count];
                if (!Number.isFinite(at) || at < last) {
                    return false;
                }
                last = at;
                any = true;
            }
        }
        return any;
    }

    /**
     * What to draw a metric against. Steps, when every reading of every run
     * has one and they never go backwards. Epochs in the same way, for a
     * script that counts those. Otherwise time, which every reading has.
     * @param {Point[][]} histories
     * @param {string} name
     * @returns {'step' | 'epoch' | 'time'}
     */
    function axisFor(histories, name) {
        if (countedBy(histories, name, 'step')) {
            return 'step';
        }
        return countedBy(histories, name, 'epoch') ? 'epoch' : 'time';
    }

    /**
     * The readings of one metric as (x, y) pairs.
     * @param {Point[]} points
     * @param {string} name
     * @param {'step' | 'epoch' | 'time'} axis
     * @returns {XY[]}
     */
    function extract(points, name, axis) {
        /** @type {XY[]} */
        const out = [];
        for (const point of points) {
            const y = point.values[name];
            const x = axis === 'time' ? point.t : point.values[axis];
            if (Number.isFinite(y) && Number.isFinite(x)) {
                out.push([x, y]);
            }
        }
        return out;
    }

    /**
     * Round numbers that cover a range: steps of 1, 2 or 5 times a power of
     * ten. The first and last tick enclose the range.
     * @param {number} min
     * @param {number} max
     * @param {number} [target] roughly how many ticks
     * @returns {{ticks: number[], step: number}}
     */
    function niceTicks(min, max, target = 5) {
        if (!Number.isFinite(min) || !Number.isFinite(max)) {
            return { ticks: [0, 1], step: 1 };
        }
        if (min > max) {
            [min, max] = [max, min];
        }
        if (min === max) {
            // A flat line still needs a scale around it.
            const pad = min === 0 ? 1 : Math.abs(min) * 0.1;
            min -= pad;
            max += pad;
        }
        const rough = (max - min) / Math.max(1, target);
        const power = Math.pow(10, Math.floor(Math.log10(rough)));
        const fraction = rough / power;
        const nice = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10;
        const step = nice * power;
        const first = Math.floor(min / step) * step;
        const last = Math.ceil(max / step) * step;
        const count = Math.round((last - first) / step);
        const ticks = [];
        for (let i = 0; i <= count; i++) {
            // Multiplying from the first tick keeps 0.1 + 0.2 out of the labels.
            ticks.push(roundTo(first + i * step, step));
        }
        return { ticks, step };
    }

    /**
     * @param {number} value
     * @param {number} step
     */
    function roundTo(value, step) {
        const decimals = Math.max(0, Math.min(12, -Math.floor(Math.log10(step)) + 1));
        return Number(value.toFixed(decimals));
    }

    /**
     * A tick as text, with only the decimals its step needs.
     * @param {number} value
     * @param {number} step
     */
    function tickLabel(value, step) {
        if (value === 0) {
            return '0';
        }
        const size = Math.abs(value);
        if (size >= 1e6 || size < 1e-4) {
            return value.toExponential(1).replace('e+', 'e');
        }
        const decimals = Math.max(0, Math.min(8, -Math.floor(Math.log10(step))));
        return value.toFixed(decimals);
    }

    /**
     * The unit that keeps the numbers on a time axis small.
     * @param {number} seconds the longest time on the axis
     * @returns {{unit: 's' | 'min' | 'h', per: number}}
     */
    function timeUnit(seconds) {
        if (seconds >= 2 * 3600) {
            return { unit: 'h', per: 3600 };
        }
        if (seconds >= 180) {
            return { unit: 'min', per: 60 };
        }
        return { unit: 's', per: 1 };
    }

    /**
     * Where everything of one chart goes.
     * @param {{lines: XY[][], axis: 'step' | 'epoch' | 'time', width: number, height: number, fromZero?: boolean}} input
     *   `fromZero` draws the values from zero up: for an amount, such as
     *   memory in use, where a chart that starts just under the lowest
     *   reading would make a small change look like a large one.
     */
    function layout(input) {
        const pad = { left: 52, right: 14, top: 8, bottom: 40 };
        const width = Math.max(160, input.width);
        const height = Math.max(100, input.height);
        const plot = { x0: pad.left, y0: pad.top, x1: width - pad.right, y1: height - pad.bottom };

        let xMin = Infinity;
        let xMax = -Infinity;
        let yMin = Infinity;
        let yMax = -Infinity;
        for (const line of input.lines) {
            for (const [x, y] of line) {
                xMin = Math.min(xMin, x);
                xMax = Math.max(xMax, x);
                yMin = Math.min(yMin, y);
                yMax = Math.max(yMax, y);
            }
        }
        const empty = !Number.isFinite(xMin);
        if (empty) {
            xMin = 0;
            xMax = 1;
            yMin = 0;
            yMax = 1;
        }
        if (input.fromZero && yMin > 0) {
            yMin = 0;
        }

        const time = input.axis === 'time' ? timeUnit(xMax) : { unit: '', per: 1 };
        const y = niceTicks(yMin, yMax, Math.max(2, Math.floor((plot.y1 - plot.y0) / 34)));
        const yLow = y.ticks[0];
        const yHigh = y.ticks[y.ticks.length - 1];

        // The x axis runs from the first reading to the last, with round
        // ticks inside: a chart that ends at step 4,180 should end there.
        const xSpan = xMax - xMin;
        const xLow = xSpan === 0 ? xMin - 0.5 : xMin;
        const xHigh = xSpan === 0 ? xMax + 0.5 : xMax;
        const x = niceTicks(xLow / time.per, xHigh / time.per, Math.max(2, Math.floor((plot.x1 - plot.x0) / 80)));
        const wholeSteps = input.axis !== 'time' && x.step < 1;

        const scaleX = (/** @type {number} */ v) => plot.x0 + ((v - xLow) / (xHigh - xLow)) * (plot.x1 - plot.x0);
        const scaleY = (/** @type {number} */ v) => plot.y1 - ((v - yLow) / (yHigh - yLow)) * (plot.y1 - plot.y0);
        const round = (/** @type {number} */ v) => Math.round(v * 10) / 10;

        /** @type {Tick[]} */
        const xTicks = [];
        for (const tick of x.ticks) {
            const value = tick * time.per;
            if (value < xLow - 1e-9 || value > xHigh + 1e-9) {
                continue;
            }
            if (wholeSteps && !Number.isInteger(tick)) {
                continue;
            }
            xTicks.push({ pos: round(scaleX(value)), label: wholeSteps ? String(tick) : tickLabel(tick, x.step) });
        }
        /** @type {Tick[]} */
        const yTicks = y.ticks.map((tick) => ({ pos: round(scaleY(tick)), label: tickLabel(tick, y.step) }));

        const paths = input.lines.map((line) =>
            line.map(([px, py], i) => `${i === 0 ? 'M' : 'L'}${round(scaleX(px))} ${round(scaleY(py))}`).join(''),
        );
        // One reading has no line to draw. It is shown as a dot.
        const dots = input.lines.map((line) =>
            line.length === 1 ? { x: round(scaleX(line[0][0])), y: round(scaleY(line[0][1])) } : null,
        );

        return {
            width,
            height,
            plot,
            empty,
            paths,
            dots,
            xTicks,
            yTicks,
            xTitle: input.axis === 'time' ? `time (${time.unit})` : input.axis,
            scaleX,
            scaleY,
            /** The x value under a horizontal position, for reading a chart by pointing at it. */
            invertX: (/** @type {number} */ px) => xLow + ((px - plot.x0) / (plot.x1 - plot.x0)) * (xHigh - xLow),
        };
    }

    /**
     * The reading closest to a position along x.
     * @param {XY[]} line sorted by x
     * @param {number} x
     * @returns {number} its index, or -1 for an empty line
     */
    function nearest(line, x) {
        if (line.length === 0) {
            return -1;
        }
        let low = 0;
        let high = line.length - 1;
        while (high - low > 1) {
            const mid = (low + high) >> 1;
            if (line[mid][0] <= x) {
                low = mid;
            } else {
                high = mid;
            }
        }
        return Math.abs(line[low][0] - x) <= Math.abs(line[high][0] - x) ? low : high;
    }

    return { AXES, axisFor, extract, layout, metricNames, nearest, niceTicks, tickLabel, timeUnit };
});
