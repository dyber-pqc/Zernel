// Zernel desktop layout: the Classic Glass taskbar and the lattice
// wallpaper. The taskbar itself is a layout template, so the same
// definition serves first login, "Add Panel" and the taskbar style switch
// (zernel-taskbar-style).

loadTemplate("org.dyber.zernel.taskbar.classic");

// The sidebar gadgets are added here once the org.dyber.zernel.gadget.*
// plasmoids exist (Phase 4).
var desktopsArray = desktopsForActivity(currentActivity());
for (var i = 0; i < desktopsArray.length; i++) {
    var desktop = desktopsArray[i];
    desktop.wallpaperPlugin = "org.kde.image";
    desktop.currentConfigGroup = ["Wallpaper", "org.kde.image", "General"];
    desktop.writeConfig("Image", "file:///usr/share/wallpapers/ZernelLattice/");
}
