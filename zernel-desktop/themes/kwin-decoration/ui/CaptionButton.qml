/*
 * Zernel Glass window frame: a caption button
 * Copyright (C) 2026 Dyber, Inc.
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * Minimize, maximize or close. The button hangs from the top edge of the
 * frame: flush with it when the window is maximized, one pixel below the
 * frame's light border otherwise. Other button types have no artwork yet
 * and take no room.
 */
import QtQuick
import org.kde.ksvg as KSvg
import org.kde.kwin.decoration

import "metrics.js" as Metrics

Item {
    id: holder

    property alias buttonType: button.buttonType
    property string art

    readonly property string image: {
        switch (button.buttonType) {
        case DecorationOptions.DecorationButtonMinimize:
            return "minimize";
        case DecorationOptions.DecorationButtonMaximizeRestore:
            return decoration.client.maximized ? "restore" : "maximize";
        case DecorationOptions.DecorationButtonClose:
            return "close";
        default:
            return "";
        }
    }

    // Which drawing of the button to show: the artwork has one per state.
    readonly property string look: {
        const dimmed = !decoration.client.active;
        if (!button.enabled) {
            return dimmed ? "deactivated-inactive" : "deactivated";
        }
        if (button.pressed || button.toggled) {
            return dimmed ? "pressed-inactive" : "pressed";
        }
        if (button.hovered) {
            return dimmed ? "hover-inactive" : "hover";
        }
        return dimmed ? "inactive" : "active";
    }

    visible: image !== ""
    width: visible ? button.width : 0
    height: Metrics.buttonHeight + 1

    DecorationButton {
        id: button
        y: decoration.client.maximized ? 0 : 1
        width: buttonType === DecorationOptions.DecorationButtonClose ? Metrics.closeWidth : Metrics.buttonWidth
        height: Metrics.buttonHeight

        KSvg.FrameSvgItem {
            anchors.fill: parent
            imagePath: holder.image === "" ? "" : holder.art + "/" + holder.image + ".svg"
            prefix: holder.look
        }
    }
}
