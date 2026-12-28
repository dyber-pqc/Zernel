// Zernel Classic Glass taskbar: orb at the left, quick launch and labeled
// window buttons, tray and clock at the right. 48 px.
// Written against the Plasma 6.3 desktop scripting API (Debian 13).

var panel = new Panel;
panel.location = "bottom";
panel.height = 48;
panel.lengthMode = "fill";
panel.floating = false;
panel.hiding = "none";
panel.opacity = "translucent";

var launcher = panel.addWidget("org.dyber.zernel.launcher");
launcher.currentConfigGroup = ["General"];
launcher.writeConfig("mode", "classic");

// Pinned apps show as icons (quick launch), running windows get labels.
// Zernel's window bar writes those labels as "Program: Document". It is
// built from Plasma's task manager when the packages are installed; should
// it ever be missing, Plasma's own is the same bar with Plasma's labels.
var windowBar = knownWidgetTypes.indexOf("org.dyber.zernel.tasks") !== -1
    ? "org.dyber.zernel.tasks" : "org.kde.plasma.taskmanager";
var tasks = panel.addWidget(windowBar);
tasks.currentConfigGroup = ["General"];
tasks.writeConfig("launchers", [
    "applications:org.kde.dolphin.desktop",
    "applications:firefox-esr.desktop",
    "applications:org.kde.konsole.desktop"
]);

panel.addWidget("org.kde.plasma.marginsseparator");
panel.addWidget("org.dyber.zernel.gpu");
panel.addWidget("org.kde.plasma.systemtray");
panel.addWidget("org.kde.plasma.digitalclock");
