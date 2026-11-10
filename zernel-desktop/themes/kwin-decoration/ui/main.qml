/*
 * Zernel Glass window frame
 * Copyright (C) 2026 Dyber, Inc.
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * A KWin window decoration written in QML. The frame is drawn from the
 * nine-piece artwork in ../images, which build_glass.py generates. The
 * layout follows the QML KWin uses for its own SVG themes.
 *
 * Why this is QML and not a plain SVG theme: KWin's SVG themes draw the
 * window title exactly as the program sent it, "Document, long dash,
 * Program". Here the title goes through windowtitle.js first, the program
 * icon sits centered in the title bar, and the title is set in semibold.
 *
 * Installed twice, as org.dyber.zernel.glass and
 * org.dyber.zernel.glass.solid. The two differ only in their artwork and
 * in metrics.js.
 */
import QtQuick
import org.kde.ksvg as KSvg
import org.kde.kwin.decoration

import "metrics.js" as Metrics
import "windowtitle.js" as WindowTitle

Decoration {
    id: root

    readonly property string art: Qt.resolvedUrl("../images").toString().replace(/^file:\/\//, "")
    readonly property string frameArt: art + "/decoration.svg"
    readonly property bool windowActive: decoration.client.active
    readonly property bool windowMaximized: decoration.client.maximized
    // Where the glass starts inside this item. The shadow is drawn around
    // the glass, except when the window is maximized.
    readonly property int inset: windowMaximized ? 0 : Metrics.pad
    property bool animate: false

    // KWin reads these two: with a mask, it blurs what is behind the frame.
    readonly property bool supportsMask: !Metrics.solid
    property alias decorationMask: maskItem.mask

    // KWin's blur effect learns the mask when the frame says it has
    // changed. But a frame that replaces another one (a theme change, or
    // reduced transparency being switched off again) is only put on its
    // window once the program has agreed to the new size, and the effect
    // starts listening at that moment: after the frame has announced its
    // mask. The window then keeps sharp glass until it is resized.
    // So a moment after every change of size the mask moves by one pixel,
    // which the effect hears as a change.
    property bool maskNudge: false
    onWidthChanged: announceMask.restart()
    onHeightChanged: announceMask.restart()
    Timer {
        id: announceMask
        interval: 150
        onTriggered: root.maskNudge = !root.maskNudge
    }

    Component.onCompleted: {
        borders.left = Metrics.side;
        borders.right = Metrics.side;
        borders.bottom = Metrics.side;
        borders.top = Metrics.title;
        maximizedBorders.left = 0;
        maximizedBorders.right = 0;
        maximizedBorders.bottom = 0;
        maximizedBorders.top = Metrics.title;
        padding.left = Metrics.pad;
        padding.right = Metrics.pad;
        padding.top = Metrics.pad;
        padding.bottom = Metrics.pad;
        root.animate = true;
    }

    DecorationOptions {
        id: options
        deco: decoration
    }

    // The area that moves the window when dragged. A strip as tall as the
    // bottom border stays free above it, for resizing from the top edge.
    Item {
        id: titleRect
        x: root.windowMaximized ? 0 : root.borders.left
        y: root.windowMaximized ? 0 : root.borders.bottom
        width: decoration.client.width
        height: root.windowMaximized ? root.maximizedBorders.top : root.borders.top
        Component.onCompleted: decoration.installTitleItem(titleRect)
    }

    component Pane: KSvg.FrameSvgItem {
        property bool shown: true
        imagePath: root.frameArt
        opacity: shown ? 1 : 0
        Behavior on opacity {
            enabled: root.animate
            NumberAnimation {
                duration: 150
            }
        }
    }

    // Glass frame and shadow
    Pane {
        anchors.fill: parent
        prefix: "decoration"
        shown: !root.windowMaximized && root.windowActive
    }
    Pane {
        anchors.fill: parent
        prefix: "decoration-inactive"
        shown: !root.windowMaximized && !root.windowActive
    }

    // Maximized: a title bar only, edge to edge
    Pane {
        anchors {
            left: parent.left
            right: parent.right
            top: parent.top
        }
        height: root.maximizedBorders.top
        prefix: "decoration-maximized"
        enabledBorders: KSvg.FrameSvg.NoBorder
        shown: root.windowMaximized && root.windowActive
    }
    Pane {
        anchors {
            left: parent.left
            right: parent.right
            top: parent.top
        }
        height: root.maximizedBorders.top
        prefix: "decoration-maximized-inactive"
        enabledBorders: KSvg.FrameSvg.NoBorder
        shown: root.windowMaximized && !root.windowActive
    }

    // A hairline around the window contents
    component Hairline: Pane {
        anchors {
            fill: parent
            leftMargin: root.padding.left + root.borders.left - margins.left
            rightMargin: root.padding.right + root.borders.right - margins.right
            topMargin: root.padding.top + root.borders.top - margins.top
            bottomMargin: root.padding.bottom + root.borders.bottom - margins.bottom
        }
    }
    Hairline {
        prefix: "innerborder"
        shown: !root.windowMaximized && root.windowActive
    }
    Hairline {
        prefix: "innerborder-inactive"
        shown: !root.windowMaximized && !root.windowActive
    }

    // Caption buttons. Which ones, and on which side, is the person's
    // choice in System Settings.
    Component {
        id: minimizeButtonComponent
        CaptionButton {
            buttonType: DecorationOptions.DecorationButtonMinimize
            art: root.art
        }
    }
    Component {
        id: maximizeButtonComponent
        CaptionButton {
            buttonType: DecorationOptions.DecorationButtonMaximizeRestore
            art: root.art
        }
    }
    Component {
        id: closeButtonComponent
        CaptionButton {
            buttonType: DecorationOptions.DecorationButtonClose
            art: root.art
        }
    }
    Component {
        id: menuButtonComponent
        // The program icon, centered in the title bar. Click it for the
        // window menu.
        Item {
            width: 24
            height: Metrics.title
            MenuButton {
                width: 16
                height: 16
                anchors.verticalCenter: parent.verticalCenter
            }
        }
    }

    ButtonGroup {
        id: leftButtons
        minimizeButton: minimizeButtonComponent
        maximizeButton: maximizeButtonComponent
        closeButton: closeButtonComponent
        menuButton: menuButtonComponent
        explicitSpacer: 6
        buttons: options.titleButtonsLeft
        anchors {
            left: root.left
            leftMargin: root.inset + 12
            top: root.top
            topMargin: root.inset
        }
    }
    ButtonGroup {
        id: rightButtons
        minimizeButton: minimizeButtonComponent
        maximizeButton: maximizeButtonComponent
        closeButton: closeButtonComponent
        menuButton: menuButtonComponent
        explicitSpacer: 6
        buttons: options.titleButtonsRight
        anchors {
            right: root.right
            rightMargin: root.inset + (root.windowMaximized ? 0 : 6)
            top: root.top
            topMargin: root.inset
        }
    }

    Text {
        id: caption
        text: WindowTitle.format(decoration.client.caption)
        textFormat: Text.PlainText
        elide: Text.ElideRight
        verticalAlignment: Text.AlignVCenter
        height: Metrics.title
        color: root.windowActive ? Metrics.activeText : Metrics.inactiveText
        // a light edge under the letters, so they read on any backdrop
        style: Text.Raised
        styleColor: root.windowActive ? "#d0ffffff" : "#70ffffff"
        font.family: options.titleFont.family
        font.pointSize: options.titleFont.pointSize
        font.weight: Font.DemiBold
        renderType: Text.NativeRendering
        anchors {
            left: leftButtons.right
            right: rightButtons.left
            top: root.top
            topMargin: root.inset
            rightMargin: 8
        }
        Behavior on color {
            enabled: root.animate
            ColorAnimation {
                duration: 150
            }
        }
    }

    // Never drawn. Its outline tells KWin where the glass is.
    KSvg.FrameSvgItem {
        id: maskItem
        anchors.fill: parent
        // a pixel or two inside the frame, so the blur cannot show past
        // the soft edge of the rounded corners
        anchors.margins: root.maskNudge ? 2 : 1
        imagePath: root.frameArt
        opacity: 0
        enabledBorders: KSvg.FrameSvg.TopBorder | KSvg.FrameSvg.BottomBorder | KSvg.FrameSvg.LeftBorder | KSvg.FrameSvg.RightBorder
    }
}
