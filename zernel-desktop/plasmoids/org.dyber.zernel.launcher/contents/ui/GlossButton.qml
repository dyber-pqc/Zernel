/*
 * Zernel Launcher: a small glossy button (lock, power)
 * Copyright (C) 2026 Dyber, Inc.
 */

import QtQuick

import org.kde.kirigami as Kirigami
import org.kde.plasma.core as PlasmaCore

Rectangle {
    id: button

    property string iconName
    property string label
    property color topColor
    property color bottomColor

    signal clicked()

    implicitWidth: 44
    implicitHeight: 32
    radius: 5
    border.width: 1
    border.color: Qt.rgba(1, 1, 1, 0.5)

    gradient: Gradient {
        GradientStop { position: 0; color: mouse.containsMouse || button.activeFocus ? Qt.lighter(button.topColor, 1.18) : button.topColor }
        GradientStop { position: 1; color: mouse.pressed ? Qt.darker(button.bottomColor, 1.2) : button.bottomColor }
    }

    activeFocusOnTab: true

    Accessible.role: Accessible.Button
    Accessible.name: button.label
    Accessible.onPressAction: button.clicked()

    Keys.onPressed: event => {
        if (event.key === Qt.Key_Space || event.key === Qt.Key_Return || event.key === Qt.Key_Enter) {
            button.clicked();
            event.accepted = true;
        }
    }

    // top gloss
    Rectangle {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: 1
        height: parent.height / 2 - 1
        radius: 4
        color: Qt.rgba(1, 1, 1, 0.22)
    }

    Kirigami.Icon {
        anchors.centerIn: parent
        width: 18
        height: 18
        source: button.iconName
        isMask: true
        color: "#ffffff"
    }

    // keyboard focus ring
    Rectangle {
        anchors.fill: parent
        anchors.margins: -3
        radius: button.radius + 3
        color: "transparent"
        border.width: 2
        border.color: "#33c9ff"
        visible: button.activeFocus
    }

    PlasmaCore.ToolTipArea {
        anchors.fill: parent
        mainText: button.label

        MouseArea {
            id: mouse

            anchors.fill: parent
            hoverEnabled: true
            onClicked: button.clicked()
        }
    }
}
