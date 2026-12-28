/*
 * Zernel GPU Monitor: Plasma 6 widget
 * Copyright (C) 2026 Dyber, Inc.
 *
 * Shows NVIDIA GPU utilization and temperature in the panel, with a
 * per-GPU list in the popup. Port of the GNOME Shell extension
 * zernel-gpu-indicator. Polls nvidia-smi every 2 seconds while a GPU is
 * present, and once a minute while none is.
 */

import QtQuick
import QtQuick.Layouts

import org.kde.kirigami as Kirigami
import org.kde.plasma.components as PlasmaComponents
import org.kde.plasma.core as PlasmaCore
import org.kde.plasma.extras as PlasmaExtras
import org.kde.plasma.plasma5support as P5Support
import org.kde.plasma.plasmoid

import "nvidia.js" as Nvidia

PlasmoidItem {
    id: root

    readonly property int pollInterval: 2000
    readonly property int idleInterval: 60000

    // "checking" until the first answer, then "ok", "absent" (no nvidia-smi
    // or no GPU) or "error" (nvidia-smi failed).
    property string probe: "checking"
    property var gpus: []

    readonly property var first: gpus.length > 0 ? gpus[0] : null
    readonly property int firstLevel: first ? Nvidia.level(first) : 0

    function percent(value) {
        return value === null ? i18n("n/a") : i18n("%1%", value);
    }

    function degrees(value) {
        return value === null ? i18n("n/a") : i18n("%1 °C", value);
    }

    function memory(gpu) {
        const used = Nvidia.gibibytes(gpu.memUsed);
        const total = Nvidia.gibibytes(gpu.memTotal);
        return used === null || total === null ? i18n("n/a") : i18n("%1 / %2 GiB", used, total);
    }

    function levelLabel(level) {
        return level === 2 ? i18n("Critical") : level === 1 ? i18n("High") : i18n("Normal");
    }

    function levelColor(level) {
        return level === 2 ? Kirigami.Theme.negativeTextColor
             : level === 1 ? Kirigami.Theme.neutralTextColor
             : Kirigami.Theme.textColor;
    }

    readonly property string summary: {
        if (probe === "checking") {
            return i18n("GPU");
        }
        if (probe === "error") {
            return i18n("GPU: error");
        }
        if (!first) {
            return i18n("GPU: N/A");
        }
        return i18n("GPU: %1 %2", percent(first.utilization), degrees(first.temperature));
    }

    function update(exitCode, stdout) {
        const found = exitCode === 0 ? Nvidia.parse(stdout) : [];
        gpus = found;
        if (found.length > 0) {
            probe = "ok";
        } else if (exitCode === 0 || exitCode === 127) {
            // 127: the shell could not find nvidia-smi, so no NVIDIA driver.
            probe = "absent";
        } else {
            probe = "error";
        }
    }

    Plasmoid.icon: "cpu"
    toolTipMainText: i18n("GPU Monitor")
    toolTipSubText: {
        if (probe === "ok") {
            return i18np("%1 NVIDIA GPU", "%1 NVIDIA GPUs", gpus.length);
        }
        if (probe === "error") {
            return i18n("nvidia-smi reported an error");
        }
        return probe === "absent" ? i18n("No NVIDIA GPU detected") : i18n("Checking for NVIDIA GPUs");
    }

    preferredRepresentation: compactRepresentation

    Plasmoid.contextualActions: [
        PlasmaCore.Action {
            text: i18n("Open Zernel Dashboard")
            icon.name: "internet-web-browser"
            onTriggered: Qt.openUrlExternally("http://localhost:3000")
        },
        PlasmaCore.Action {
            text: i18n("Open zernel watch in Terminal")
            icon.name: "utilities-terminal"
            onTriggered: runner.run("konsole -e zernel watch")
        }
    ]

    P5Support.DataSource {
        id: runner

        engine: "executable"
        connectedSources: []

        function run(command) {
            connectSource(command);
        }

        onNewData: (source, data) => {
            disconnectSource(source);
            if (source === Nvidia.QUERY) {
                root.update(data["exit code"], data["stdout"]);
            }
        }
    }

    Timer {
        interval: root.probe === "ok" || root.probe === "checking" ? root.pollInterval : root.idleInterval
        running: true
        repeat: true
        triggeredOnStart: true
        onTriggered: runner.run(Nvidia.QUERY)
    }

    compactRepresentation: MouseArea {
        id: compact

        Layout.minimumWidth: label.implicitWidth + Kirigami.Units.smallSpacing * 2
        Layout.preferredWidth: Layout.minimumWidth

        activeFocusOnTab: true
        hoverEnabled: true

        Accessible.role: Accessible.Button
        Accessible.name: root.toolTipMainText
        Accessible.description: label.text
        Accessible.onPressAction: root.expanded = !root.expanded

        onClicked: root.expanded = !root.expanded
        Keys.onPressed: event => {
            if (event.key === Qt.Key_Space || event.key === Qt.Key_Return || event.key === Qt.Key_Enter) {
                root.expanded = !root.expanded;
                event.accepted = true;
            }
        }

        PlasmaComponents.Label {
            id: label

            anchors.centerIn: parent
            text: root.summary
            textFormat: Text.PlainText
            color: root.levelColor(root.firstLevel)
            opacity: root.probe === "ok" ? 1 : 0.75
        }
    }

    fullRepresentation: PlasmaExtras.Representation {
        Layout.minimumWidth: Kirigami.Units.gridUnit * 20
        Layout.minimumHeight: Kirigami.Units.gridUnit * 12
        Layout.preferredWidth: Kirigami.Units.gridUnit * 24
        Layout.preferredHeight: Kirigami.Units.gridUnit * 14

        collapseMarginsHint: true

        header: PlasmaExtras.PlasmoidHeading {
            contentItem: Kirigami.Heading {
                level: 3
                text: i18n("GPU Monitor")
                textFormat: Text.PlainText
                leftPadding: Kirigami.Units.smallSpacing
            }
        }

        contentItem: Item {
            PlasmaExtras.PlaceholderMessage {
                anchors.centerIn: parent
                width: parent.width - Kirigami.Units.gridUnit * 4
                visible: root.probe !== "ok"
                iconName: "cpu"
                text: root.probe === "checking" ? i18n("Checking for NVIDIA GPUs")
                    : root.probe === "error" ? i18n("Could not read GPU status")
                    : i18n("No NVIDIA GPU detected")
                explanation: root.probe === "error" ? i18n("nvidia-smi reported an error. Check the NVIDIA driver.")
                           : root.probe === "absent" ? i18n("GPU readings appear here when an NVIDIA GPU and its driver are present.")
                           : ""
            }

            ListView {
                id: list

                anchors.fill: parent
                anchors.margins: Kirigami.Units.smallSpacing
                visible: root.probe === "ok"
                clip: true
                spacing: Kirigami.Units.smallSpacing
                model: root.gpus

                delegate: ColumnLayout {
                    id: row

                    required property var modelData
                    readonly property int level: Nvidia.level(modelData)

                    width: list.width
                    spacing: 0

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: Kirigami.Units.smallSpacing

                        PlasmaComponents.Label {
                            Layout.fillWidth: true
                            text: i18n("GPU %1: %2", row.modelData.index, row.modelData.name)
                            textFormat: Text.PlainText
                            elide: Text.ElideRight
                            font.bold: true
                        }

                        // The level is always spelled out, never shown by color alone.
                        PlasmaComponents.Label {
                            text: root.levelLabel(row.level)
                            textFormat: Text.PlainText
                            color: root.levelColor(row.level)
                        }
                    }

                    PlasmaComponents.Label {
                        Layout.fillWidth: true
                        text: i18n("Load %1   Temperature %2   Memory %3",
                                   root.percent(row.modelData.utilization),
                                   root.degrees(row.modelData.temperature),
                                   root.memory(row.modelData))
                        textFormat: Text.PlainText
                        elide: Text.ElideRight
                        opacity: 0.85
                    }
                }
            }
        }
    }
}
