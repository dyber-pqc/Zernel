/*
 * Zernel Launcher: the tile for the signed-in person, with their initials
 * Copyright (C) 2026 Dyber, Inc.
 */

import QtQuick

Rectangle {
    id: avatar

    property string fullName
    property string loginName
    property bool round: false

    readonly property string initials: {
        const words = (fullName || loginName || "").trim().split(/\s+/).filter(word => word.length > 0);
        if (words.length === 0) {
            return "";
        }
        if (words.length === 1) {
            return words[0].substring(0, 2).toUpperCase();
        }
        return (words[0][0] + words[1][0]).toUpperCase();
    }

    implicitWidth: 64
    implicitHeight: 64
    radius: round ? width / 2 : 10
    border.width: 2
    border.color: Qt.rgba(1, 1, 1, 0.85)

    gradient: Gradient {
        GradientStop { position: 0; color: "#6cc4f5" }
        GradientStop { position: 1; color: "#1a74b8" }
    }

    Text {
        anchors.centerIn: parent
        text: avatar.initials
        textFormat: Text.PlainText
        color: "#ffffff"
        font.family: "Titillium Web"
        font.weight: Font.DemiBold
        font.pixelSize: Math.round(avatar.height * 0.38)
    }
}
