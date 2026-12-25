# Showcase

The 3D showcases on [suleymankilinc.com/showcase](https://suleymankilinc.com/showcase), one folder each.

| Folder | What it is | Live |
| --- | --- | --- |
| [`santiago-bernabeu`](santiago-bernabeu) | The view from any seat in the stadium, with path tracing, time of day and weather | [Open](https://suleymankilinc.com/showcase/santiago-bernabeu) |

## How a folder is laid out

Files keep the paths they have in the website's repository,
[SuleymanKilincc.github.io](https://github.com/SuleymanKilincc/SuleymanKilincc.github.io), so a folder can be
copied over it as it is. The website is what runs: it holds the shared parts (navigation, languages, theme),
and a folder here does not start on its own.

| Path | What is in it |
| --- | --- |
| `app/` | The page |
| `components/` | Its interface |
| `lib/` | The viewer |
| `scripts/` | What makes the model, light and textures, with its own README |
| `public/` | The finished files the browser loads |

## Adding a showcase

1. Build it in the website's repository under the same paths.
2. Copy its files into a new folder here.
3. Add a row to the table above.
