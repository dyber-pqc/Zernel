// Copyright (C) 2026 Dyber, Inc.
//
// nvidia-smi helpers for the Zernel GPU Monitor. Pure functions with no
// QML dependencies, so they can be tested outside Plasma.

.pragma library

// The fields requested from nvidia-smi, in order.
var QUERY = "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu"
          + " --format=csv,noheader,nounits";

// nvidia-smi prints "[N/A]" or "[Not Supported]" for values a card cannot
// report. Those become null, never a made-up zero.
function number(field) {
    var value = parseInt(field, 10);
    return isNaN(value) ? null : value;
}

// Parse the CSV output of QUERY into a list of GPUs.
function parse(output) {
    var gpus = [];
    var lines = String(output || "").trim().split("\n");
    for (var i = 0; i < lines.length; i++) {
        var fields = lines[i].split(",").map(function (field) { return field.trim(); });
        if (fields.length < 6) {
            continue;
        }
        var index = number(fields[0]);
        if (index === null) {
            continue;
        }
        gpus.push({
            index: index,
            name: fields[1] || "GPU",
            utilization: number(fields[2]),
            memUsed: number(fields[3]),
            memTotal: number(fields[4]),
            temperature: number(fields[5])
        });
    }
    return gpus;
}

// 0 = normal, 1 = high, 2 = critical. Unknown values never raise the level.
function level(gpu) {
    var utilization = gpu.utilization === null ? 0 : gpu.utilization;
    var temperature = gpu.temperature === null ? 0 : gpu.temperature;
    if (utilization > 90 || temperature > 80) {
        return 2;
    }
    if (utilization > 70 || temperature > 70) {
        return 1;
    }
    return 0;
}

// Mebibytes to a "12.3" gibibyte string, or null when not reported.
function gibibytes(mebibytes) {
    return mebibytes === null ? null : (mebibytes / 1024).toFixed(1);
}
