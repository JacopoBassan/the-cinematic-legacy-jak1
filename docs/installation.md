# Install Jak and Daxter: The Cinematic Legacy

Install vanilla Jak and Daxter in OpenGOAL Launcher, then follow the [source install steps](../README.md#install). Add the shared source once to see all three games. Setup builds the models from your own installed files.

For a manual install, use **Jak and Daxter > Features > Mods > Add from File**. Select this game’s Windows x64 ZIP, Apple Silicon TAR.GZ or Linux x64 TAR.GZ without unpacking it.

Use official OpenGOAL tooling **v0.4.2**. Use Windows 10 or newer on x64, Apple Silicon macOS or Linux x64. Intel Macs are unsupported.

| Region | Supported disc |
| --- | --- |
| EU | SCES-50361 |
| USA | SCUS-97124, Black Label |
| USA | SCUS-97124, Rev 1 / Greatest Hits |

Setup distinguishes the two US editions by executable. For Rev 1 it checks the extraction against OpenGOAL’s retail fingerprint and compares the vanilla game archive with a fresh native build.
Install vanilla Jak II in the same launcher first. This mod reads the cinematic donors from that local installation. The donor disc revision and files must also pass the compatibility checks.

The installer includes Python and its dependencies. No terminal, Blender or separate Python installation is needed. Setup calculates required disk space before copying. Allow room for the installed mod and temporary conversion files.

## Updating from older tooling

Select **v0.4.2** in Launcher, rebuild the vanilla game, then update the same mod entry. The graphics format changed. Switching the tooling selector alone leaves the old graphics in place. If you use texture packs, check your selections again after the update.

## Texture packs

Enable Refreshed HUD under **Features > Texture Packs** and click **Apply Texture Changes** before running The Cinematic Legacy setup. Run setup again on the same mod entry after changing the pack selection.

## Saves and updates

Each mod has its own save folder. Vanilla saves stay in place and are not copied automatically. To continue an existing save, close the games and use the launcher's save-folder controls to copy it into the mod's save folder. Keep the original save. [Copy guide with screenshots](https://github.com/JacopoBassan/the-cinematic-legacy/blob/main/docs/copy-saves.md).

If you used **Add from File**, keep the local archive filename unchanged when updating. Launcher v2.11.2 uses that name to identify local imports. Use TAR.GZ on macOS; the checked launcher version cannot complete local Mac imports from ZIP.

## Troubleshooting

Windows setup now handles long license paths. If setup reports a missing file or checksum mismatch, reimport the complete archive. If it reports a read error, check file access and close applications using that file.

- **Tooling mismatch:** select v0.4.2, rebuild the vanilla game with it, then retry. Installing the tools alone does not update an older extraction.
- **Missing donors:** install a supported vanilla Jak II in the same launcher.
- **Game running:** close all OpenGOAL games before setup or rebuild.
- **Insufficient space:** free the amount shown by setup, then retry.
- **Failed conversion:** keep the logs in `OpenGOAL-Cinematic-Builds` inside the launcher data folder on Linux, or beside it on Windows and macOS. Report the error, disc revision and tooling version. Do not upload extracted assets or saves.
- **Interrupted install:** preserve the reported recovery file, stage and backup. Do not remove a lock while its process is running.

See [Mac support](macos.md), [Linux support](linux.md) and [verification](verification.md) for the checked scope.
