// Zernel Modern Centered taskbar: launcher and app icons in the middle,
// tray and clock at the right. 56 px. Two spacers center what sits
// between them.
// Written against the Plasma 6.3 desktop scripting API (Debian 13).

var panel = new Panel;
panel.location = "bottom";
panel.height = 56;
panel.lengthMode = "fill";
panel.floating = false;
panel.hiding = "none";
panel.opacity = "translucent";

panel.addWidget("org.kde.plasma.panelspacer");

var launcher = panel.addWidget("org.dyber.zernel.launcher");
launcher.currentConfigGroup = ["General"];
launcher.writeConfig("mode", "modern");

var tasks = panel.addWidget("org.kde.plasma.icontasks");
tasks.currentConfigGroup = ["General"];
tasks.writeConfig("launchers", [
    "applications:org.kde.dolphin.desktop",
    "applications:firefox-esr.desktop",
    "applications:org.kde.konsole.desktop"
]);

panel.addWidget("org.kde.plasma.panelspacer");

panel.addWidget("org.dyber.zernel.gpu");
panel.addWidget("org.kde.plasma.systemtray");
panel.addWidget("org.kde.plasma.digitalclock");
