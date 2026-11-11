# Zernel look for the editor

A second, separate extension that changes how the editor itself looks. It
is kept apart from Zernel ML Studio so that installing ML Studio in an
editor of your own never rearranges it. It has no code: a colour theme and
default settings.

| Part | What it does |
|---|---|
| `themes/zernel-lattice-light.json` | The Zernel Lattice colours: dark blue window chrome, pale blue side panes, white content. Written by `build-theme.js` from the colours in `design/tokens.json` |
| `configurationDefaults` in `package.json` | The arrangement: lists on the right, tool tabs on top of them, the menu in the title bar, the product name in the window title, B612 Mono for code |

The editor draws its first window before it reads its extensions, so on a
first start these defaults would arrive a moment late. The choices that
are visible at once are therefore repeated in the settings a new user of
a Zernel machine starts with (`../skel/settings.json`). Keep the two in
step.

Every default can be changed in Settings. Nothing here copies the artwork,
icons, colours or names of another product.

```bash
node build-theme.js    # writes the theme, and fails if any text is too faint to read
```

Not done: the icon of the window and the About box still say VSCodium, and
there is no toolbar under the menu. Both need the editor itself to be
built under the Zernel name, which an extension cannot do.
