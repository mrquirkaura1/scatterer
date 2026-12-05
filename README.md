# Scatterer

**Paint rocks, ferns, grass, trees, or any of your models onto any surface in Blender with a circle brush, then tweak density, spacing and size live.**

Scatterer is a free, open-source Blender add-on for brush-based object scattering. Add the **Scatterer** modifier to a mesh, pick the models you want, and paint them on. You choose *where* objects go, and a Geometry Nodes setup works out *how* they're placed. Every setting stays editable after you paint, so you can make an area denser, sparser, bigger or more random without painting it again.

It also keeps a personal **Storage** library, so your favourite models are available in every project.

---

## Features

- **Circle brush painting** in the 3D Viewport: left-click to paint, Ctrl+click to erase. The brush wraps evenly around curved shapes like cylinders, spheres and rocks.
- **Live settings.** Density (objects per m²), spacing, seed, align-to-surface, random rotation and random tilt all update objects you've already painted.
- **Size control:** overall size, width (X/Y) and height (Z), each with its own randomness, plus an up/down offset.
- **Objects sit on the surface.** Each model is lifted so its lowest point touches the surface, keeping its own rotation and scale.
- **Several models at once.** Objects are picked at random from a collection.
- **Works on any mesh:** rotated or scaled objects, inside-out normals, big single-face planes, and a "Paint Hidden Side" option for thin objects.
- **Stable layouts.** Painting more area never moves the objects already there.
- **Storage library.** Right-click any object → *Scatterer: Put in Storage*. It's saved with its materials, a thumbnail picture is made, and it can be added to any Scatterer in any .blend file.
- **Models update themselves.** Rotate, rescale or swap a model and the painted copies follow.
- **Auto-updates from GitHub.** Push to `main` and every installed copy picks up the new version within minutes, with no restart. You can also drop a zip into the updates folder and click **Update Add-on**.
- **Non-destructive.** It's a normal Geometry Nodes modifier: hide it, reorder it, or apply it whenever you like.

## Requirements

- Blender **5.3** (that's what it's built and tested on). The manifest allows 4.2+, but older versions haven't been tested.

## Install

1. Download `scatterer-x.y.z.zip` from the [Releases](../../releases) page, or build it yourself (see below).
2. In Blender: **Edit → Preferences → Get Extensions → ⌄ (top-right) → Install from Disk…** and pick the zip.
3. Make sure **Scatterer** is ticked under **Add-ons**.

## Quick start

1. Select the mesh you want to paint on (a ground plane, a rock, a tree trunk…).
2. **Add Modifier → Scatterer**, or open the **Scatterer** tab in the 3D View sidebar (`N`) and click **Add Scatterer Modifier**.
3. Add models: click **Add Model from Storage**, or set the **Collection** field to any collection of your own models.
4. Click **Paint** and paint on the surface.
5. Change **Density**, **Spacing**, **Size** and so on in the panel, and the painted area updates straight away.

### Brush controls

| Action | Input |
| --- | --- |
| Paint | Left mouse |
| Erase | Ctrl + Left mouse |
| Brush size | `[` / `]` or Ctrl + Mouse wheel |
| Density | Shift + Mouse wheel |
| Navigate | Middle mouse, wheel, numpad (as usual) |
| Finish | Esc, Right mouse or Enter |

### Storage

- **Store:** right-click an object → **Scatterer: Put in Storage**, or use the **Storage** tab → *Put Selected in Storage*.
- **Use:** in the Paint tab click **Add Model from Storage**, or tick models in the Storage tab and click **Add Ticked to Scatterer**.
- **Delete:** the **X** next to a stored model, or right-click a stored object → *Scatterer: Delete from Storage*.

Stored models live in Blender's user data folder (`…/Blender/<version>/datafiles/scatterer_storage`) as one `.blend` file plus one `.png` thumbnail each. Use the **Folder** button to open it.

### Updating

**Automatic (from GitHub):** Scatterer checks this repo every 10 minutes and when Blender starts. When a newer commit changes the `scatterer/` folder on `main`, it downloads that commit and installs it in the background, with no restart. It waits until you finish painting first. The bottom of the Scatterer panel has the on/off switch, a "check now" button, and the installed build. This needs **Preferences → System → Allow Online Access**; if that's off, the panel shows a button to turn it on. A copy with a higher version number than GitHub's is never replaced by an older one.

**By hand:** put a newer `scatterer-x.y.z.zip` into `…/Blender/<version>/datafiles/scatterer_updates`. An **Update to x.y.z** button appears at the bottom of the Scatterer panel, and Blender doesn't need a restart.

Files painted with an older version show an **Upgrade (keeps your paint)** button. It keeps the painted area and object count.

## How it works

The brush doesn't place objects itself. It stores the **painted area**: small spots on the surface, each with a radius and a surface direction, kept in a hidden helper mesh. The Scatterer Geometry Nodes group then:

1. Spreads points evenly over the whole surface in world space (*Distribute Points on Faces*, Poisson disk), using **Density**, **Spacing** and **Seed**.
2. Keeps only the points inside the painted area and facing the painted side.
3. Picks a model per point, applies rotation, random tilt and spin, size and lift, and instances the collection.

Because the random values are set before the unpainted points are removed, adding more paint never moves the objects you already have.

## Build from source

```powershell
blender --command extension build --source-dir .\scatterer --output-dir .
```

This creates `scatterer-<version>.zip`, ready to install.

## Project layout

```
scatterer/
  __init__.py            # the whole add-on: node group, brush, storage, UI
  blender_manifest.toml  # extension manifest (id, version, license)
```

## Contributing

Issues and pull requests are welcome: bug reports, feature ideas, or tests on other Blender versions.

## License

[MIT](LICENSE). Use it, change it and share it, in free or commercial projects.
