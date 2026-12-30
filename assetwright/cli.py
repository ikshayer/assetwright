"""Command line: one subcommand per stage, so a bad result is caught before the next one runs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from assetwright import pipeline, tools
from assetwright.config import ConfigError, load_machine
from assetwright.graphs import MESH_DETAIL
from assetwright.library import Asset, AssetError
from assetwright.outside import SERVICES
from assetwright.process import WorkerError
from assetwright.prompts import KIND_FRAMING, PICTURES_ONLY, available_styles


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="assetwright")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text)
        sub.add_argument("asset", help="asset name, e.g. crypt-guard")
        return sub

    image = command("image", "generate a reference image, or bring your own")
    source = image.add_mutually_exclusive_group(required=True)
    source.add_argument("--subject", help="what to make, in plain words")
    source.add_argument("--file", type=Path, help="use this picture instead")
    image.add_argument("--licence", help="licence of --file, recorded with the asset")
    image.add_argument("--kind", choices=sorted(KIND_FRAMING), default="prop")
    image.add_argument("--style", choices=available_styles(), help="optional look; none by default")
    image.add_argument("--with", dest="service", choices=["z-image", *SERVICES], default="z-image",
                       help="who draws it. z-image runs on this PC; the others are outside services, for when its "
                       "picture is wrong: they send the words out through your own Codex or agy sign-in")
    image.add_argument("--seed", type=int, help="for z-image; 1 by default")
    image.add_argument("--variants", type=int, choices=range(1, 9), default=1,
                       help="local Z-Image only: make this many new sibling assets (1 to 8)")
    image.add_argument("--wide", action="store_true", help="landscape, for wings and long bodies")

    command("cutout", "remove the background")

    mesh = command("mesh", "turn the cutout into a textured mesh")
    mesh.add_argument("--detail", choices=list(MESH_DETAIL), default="medium")
    mesh.add_argument("--seed", type=int, default=1)

    prop = command("prop", "give a mesh its real size and export it, standing on the floor")
    prop.add_argument("--height", type=float, required=True, help="metres")

    rig = command("rig", "add a humanoid skeleton, skinning and animation clips")
    rig.add_argument("--height", type=float, default=1.8, help="metres")
    rig.add_argument("--no-fingers", action="store_true", help="rig each hand as one piece")
    rig.add_argument("--clip-set", choices=pipeline.available_clip_sets(),
                     help="animation source; none by default")
    rig.add_argument("--clips", nargs="*", default=[], help="clip names; all of them if omitted")
    rig.add_argument("--skinning", choices=["make-it-animatable", "skintokens"],
                     default="make-it-animatable",
                     help="which model ties the mesh to the skeleton: skintokens is better on cloth "
                          "and raised shoulder plates, make-it-animatable (default) keeps wide "
                          "shoulders better")
    rig.add_argument("--seed", type=int, default=0, help="only affects --skinning skintokens")

    creature = command("creature", "add a skeleton to a creature with at least four legs, or two and wings, and the clips "
                       "in its clips.py (this runs that file, so only use one you trust)")
    creature.add_argument("--heading", type=float, default=0,
                          help="the angle in mesh_preview.png that shows its face; the pictures there are 0, "
                               "90, 180 and 270, left to right")
    creature.add_argument("--height", type=float, default=1.0, help="metres")
    creature.add_argument("--seed", type=int, default=1, help="another seed gives another skeleton")
    creature.add_argument("--clips", nargs="*", default=[], help="clip names; all of them if omitted")

    make = command("make", "turn an approved picture into a finished asset: cutout, mesh, then prop, "
                   "rig or creature, whichever the picture was made for. An up-to-date cutout and mesh are "
                   "kept; the last step is always redone, with the default skeleton seed and skinning")
    make.add_argument("--height", type=float, required=True, help="metres")
    make.add_argument("--detail", choices=list(MESH_DETAIL), default="medium")
    make.add_argument("--seed", type=int, default=1, help="another seed gives another mesh")
    make.add_argument("--clip-set", choices=pipeline.available_clip_sets(), help="for a character")
    make.add_argument("--clips", nargs="*", default=[], help="clip names; all of them if omitted")
    make.add_argument("--heading", type=float, default=0, help="for a creature; see `creature --help`")

    video = command("video", "film a rigged character or creature playing its clips")
    video.add_argument("--clips", nargs="*", default=[], help="clip names; all of them if omitted")
    video.add_argument("--size", type=int, default=1080, help="width and height in pixels")

    sound = command("sound", "generate a sound effect or ambience")
    sound.add_argument("name", help="what to call it, e.g. growl")
    sound.add_argument("--prompt", required=True, help="the sound, in plain words")
    sound.add_argument("--seconds", type=float, default=3, help="length of each take, at least 1")
    sound.add_argument("--takes", type=int, default=3, help="how many versions to make, up to 99")
    sound.add_argument("--seed", type=int, default=1, help="of the first take; the others count up")

    commands.add_parser("tools", help="list the tools used, whether they are here, and licences")
    return parser


def run(args: argparse.Namespace) -> Path | str:
    """The file a stage made, or the text to print."""
    if args.command == "tools":
        return tools.report()
    if args.command == "make":
        return make_asset(args)
    if (args.command == "image" and args.variants != 1
            and (args.file or args.service in SERVICES)):
        raise AssetError("--variants is only available for local Z-Image")
    unused = () if getattr(args, "skinning", None) == "skintokens" else (tools.SKINTOKENS,)
    if args.command == "image" and (args.file or args.service in SERVICES):
        machine = load_machine(set())
    else:
        machine = load_machine(tools.needs(args.command,
                                           without=unused if args.command == "rig" else ()))
    asset = Asset(machine.library, args.asset)
    if args.command == "image":
        if args.file:
            if not args.licence:
                raise AssetError("--file needs --licence, for example 'own work' or 'CC0'")
            return pipeline.use_image(asset, args.file, kind=args.kind, licence=args.licence)
        if args.service in SERVICES:
            if args.seed is not None:
                raise AssetError(f"{args.service} takes no --seed: it draws a new picture every time")
            return pipeline.make_outside_image(asset, args.subject, service=args.service, kind=args.kind,
                                               style=args.style, wide=args.wide)
        made = pipeline.make_image(machine, asset, args.subject, kind=args.kind, style=args.style,
                                   seed=1 if args.seed is None else args.seed, width=1280 if args.wide else 1024,
                                   height=1024 if args.wide else 1280, variants=args.variants)
        return "\n".join(str(path) for path in made) if isinstance(made, list) else made
    if args.command == "cutout":
        return pipeline.cut_out(machine, asset)
    if args.command == "mesh":
        return pipeline.make_mesh(machine, asset, detail=args.detail, seed=args.seed)
    if args.command == "prop":
        return pipeline.finish_prop(machine, asset, height_m=args.height)
    if args.command == "creature":
        return pipeline.rig_creature(machine, asset, heading=args.heading, height_m=args.height,
                                     seed=args.seed, clips=args.clips)
    if args.command == "sound":
        return pipeline.make_sound(machine, asset, args.name, args.prompt, seconds=args.seconds,
                                   takes=args.takes, seed=args.seed)
    if args.command == "video":
        return pipeline.film(machine, asset, clips=args.clips, size=args.size)
    return pipeline.rig(machine, asset, height_m=args.height, fingers=not args.no_fingers,
                        clip_set=args.clip_set, clips=args.clips, skinning=args.skinning,
                        seed=args.seed)


def make_asset(args: argparse.Namespace) -> str:
    asset = Asset(load_machine(set()).library, args.asset)
    asset.file("image")
    kind = asset.record["steps"]["image"]["settings"]["kind"]
    if kind in PICTURES_ONLY:
        raise AssetError(f"{asset.name} is a picture of kind {kind}, which is used as it is; there is no model to make")
    last = {"prop": "prop", "character": "rig", "creature": "creature"}[kind]
    machine = load_machine(tools.needs("cutout") | tools.needs("mesh") | tools.needs(
        last, without=(tools.SKINTOKENS,) if last == "rig" else ()))
    pipeline.choose_clips(machine, args.clip_set, [] if last == "creature" else args.clips)

    def finish() -> Path:
        if last == "prop":
            return pipeline.finish_prop(machine, asset, height_m=args.height)
        if last == "creature":
            return pipeline.rig_creature(machine, asset, heading=args.heading, height_m=args.height,
                                         clips=args.clips)
        return pipeline.rig(machine, asset, height_m=args.height, clip_set=args.clip_set,
                            clips=args.clips)

    made = pipeline.make(machine, asset, finish, detail=args.detail, seed=args.seed)
    preview = "prop_preview.png" if last == "prop" else "rig_preview.png"
    return f"{made}\nlook at {asset.path / preview}"


def main() -> None:
    try:
        print(run(build_parser().parse_args()))
    except (AssetError, ConfigError, WorkerError) as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
