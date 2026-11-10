/*
 * Zernel login splash
 * Copyright (C) 2026 Dyber, Inc.
 *
 * Shown by ksplashqml while the session starts: the Zernel mark on the
 * lattice colours, with a thin glass bar that fills as startup advances.
 */

import QtQuick

Rectangle {
    id: root

    // Set by ksplashqml. Counts up from 1 to 6 as the session starts.
    property int stage: 0

    readonly property real unit: Math.min(width, height) / 100

    gradient: Gradient {
        GradientStop { position: 0.0; color: "#0d4166" }
        GradientStop { position: 0.55; color: "#062640" }
        GradientStop { position: 1.0; color: "#03152a" }
    }

    onStageChanged: {
        if (stage >= 1) {
            content.opacity = 1;
        }
    }

    Item {
        id: content

        anchors.fill: parent
        opacity: 0

        Behavior on opacity {
            NumberAnimation { duration: 500; easing.type: Easing.InOutQuad }
        }

        Image {
            id: mark

            anchors.centerIn: parent
            anchors.verticalCenterOffset: -root.unit * 3
            source: "images/zernel-mark.svg"
            sourceSize.width: Math.round(root.unit * 18)
            sourceSize.height: Math.round(root.unit * 18)
        }

        Rectangle {
            id: track

            anchors.top: mark.bottom
            anchors.topMargin: root.unit * 3
            anchors.horizontalCenter: parent.horizontalCenter
            width: mark.width * 1.3
            height: Math.max(3, Math.round(root.unit * 0.5))
            radius: height / 2
            color: Qt.rgba(1, 1, 1, 0.18)

            Rectangle {
                height: parent.height
                radius: parent.radius
                color: "#6ed7ff"
                width: parent.width * Math.min(1, root.stage / 6)

                Behavior on width {
                    NumberAnimation { duration: 400; easing.type: Easing.OutCubic }
                }
            }
        }
    }
}
