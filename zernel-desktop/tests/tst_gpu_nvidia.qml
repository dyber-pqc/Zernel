// Copyright (C) 2026 Dyber, Inc.
//
// Unit tests for the nvidia-smi helpers. Run with:
//   QT_QPA_PLATFORM=offscreen qmltestrunner -input zernel-desktop/tests/
// (Debian: qt6-declarative-dev-tools, qml6-module-qttest)

import QtQuick
import QtTest

import "../plasmoids/org.dyber.zernel.gpu/contents/ui/nvidia.js" as Nvidia

TestCase {
    name: "NvidiaSmi"

    function test_parsesEveryGpu() {
        const gpus = Nvidia.parse("0, NVIDIA GeForce RTX 4060, 42, 2048, 8188, 61\n"
                                + "1, NVIDIA A100-SXM4-80GB, 97, 70000, 81920, 83\n");
        compare(gpus.length, 2);
        compare(gpus[0].index, 0);
        compare(gpus[0].name, "NVIDIA GeForce RTX 4060");
        compare(gpus[0].utilization, 42);
        compare(gpus[0].memUsed, 2048);
        compare(gpus[0].memTotal, 8188);
        compare(gpus[0].temperature, 61);
        compare(gpus[1].index, 1);
        compare(gpus[1].name, "NVIDIA A100-SXM4-80GB");
    }

    function test_unreportedValuesStayUnknown() {
        const gpus = Nvidia.parse("0, Tesla K80, [N/A], [N/A], [N/A], [N/A]");
        compare(gpus.length, 1);
        // Never a made-up zero.
        compare(gpus[0].utilization, null);
        compare(gpus[0].temperature, null);
        compare(gpus[0].memUsed, null);
        compare(Nvidia.gibibytes(gpus[0].memUsed), null);
        compare(Nvidia.level(gpus[0]), 0);
    }

    function test_ignoresAnythingThatIsNotAGpuRow_data() {
        return [
            { tag: "empty", output: "" },
            { tag: "undefined", output: undefined },
            { tag: "driver error", output: "NVIDIA-SMI has failed because it could not communicate with the NVIDIA driver." },
            { tag: "short row", output: "0, GPU, 5, 1, 2" },
            { tag: "no index", output: "x, GPU, 5, 1, 2, 3" }
        ];
    }

    function test_ignoresAnythingThatIsNotAGpuRow(data) {
        compare(Nvidia.parse(data.output).length, 0);
    }

    function test_level_data() {
        return [
            { tag: "idle", utilization: 3, temperature: 35, level: 0 },
            { tag: "at the high threshold", utilization: 70, temperature: 70, level: 0 },
            { tag: "high load", utilization: 71, temperature: 40, level: 1 },
            { tag: "high temperature", utilization: 10, temperature: 71, level: 1 },
            { tag: "at the critical threshold", utilization: 90, temperature: 80, level: 1 },
            { tag: "critical load", utilization: 91, temperature: 40, level: 2 },
            { tag: "critical temperature", utilization: 10, temperature: 81, level: 2 }
        ];
    }

    function test_level(data) {
        compare(Nvidia.level({ utilization: data.utilization, temperature: data.temperature }), data.level);
    }

    function test_gibibytes() {
        compare(Nvidia.gibibytes(2048), "2.0");
        compare(Nvidia.gibibytes(8188), "8.0");
        compare(Nvidia.gibibytes(0), "0.0");
    }
}
