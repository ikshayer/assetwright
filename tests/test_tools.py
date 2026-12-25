import dataclasses

import pytest

from assetwright import cli, tools
from assetwright.config import ConfigError, Machine, load_machine, missing_paths, read_machine

SECTIONS = {
    "comfyui": {"python": "comfy_python", "main": "comfy_main", "weights": "image_weights",
                "sound_weights": "sound_weights"},
    "trellis": {"python": "trellis_python", "main": "trellis_main"},
    "rig": {"python": "rig_python", "birefnet": "birefnet", "mia_source": "mia_source",
            "mia_weights": "mia_weights"},
    "creature": {"python": "creature_python", "skintokens_source": "skintokens_source",
                 "skintokens_weights": "skintokens_weights"},
}


def write_machine(folder, missing=()):
    """A machine.toml whose paths all exist except the named Machine fields."""
    def value(field):
        path = folder / field
        if field not in missing:
            path.touch()
        return f'"{path.as_posix()}"'

    lines = [f"{field} = {value(field)}" for field in ("library", "clips", "blender", "ffmpeg")]
    for section, keys in SECTIONS.items():
        lines.append(f"[{section}]")
        lines += [f"{key} = {value(field)}" for key, field in keys.items()]
    path = folder / "machine.toml"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def cli_commands():
    subparsers = cli.build_parser()._subparsers._group_actions[0]
    return set(subparsers.choices) - {"tools"}


def status(text, name):
    line = next(line for line in text.splitlines() if line.startswith(name + "  "))
    return next(word for word in ("ready", "missing", "experiment") if f"  {word}  " in line)


def test_every_command_has_a_tool_and_every_tool_command_exists():
    assert {command for tool in tools.TOOLS for command in tool.commands} == cli_commands()


def test_needs_name_machine_fields_and_doubtful_tools_say_why():
    fields = {field.name for field in dataclasses.fields(Machine)}
    for tool in tools.TOOLS:
        assert set(tool.needs) <= fields
        assert tool.commercial == "yes" or tool.why


def test_a_command_needs_only_its_own_tools(tmp_path):
    path = write_machine(tmp_path, missing={"skintokens_weights"})
    load_machine(tools.needs("cutout"), path)
    load_machine(tools.needs("rig", without=(tools.SKINTOKENS,)), path)
    with pytest.raises(ConfigError, match="skintokens_weights"):
        load_machine(tools.needs("creature"), path)


def test_a_missing_path_shows_as_missing(tmp_path):
    path = write_machine(tmp_path, missing={"mia_weights"})
    assert list(missing_paths(read_machine(path))) == ["mia_weights"]
    text = tools.report(path)
    assert status(text, "Make-It-Animatable") == "missing"
    assert status(text, "SkinTokens") == "ready"
    assert status(text, "AniGen") == "experiment"


def test_tools_command_without_machine_toml(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSETWRIGHT_MACHINE", str(tmp_path / "caf\u00e9" / "machine.toml"))
    text = cli.run(cli.build_parser().parse_args(["tools"]))
    assert text.isascii()
    assert "not found" in text
    assert status(text, "SkinTokens") == "missing"
    assert max(map(len, text.split("\n")[2:])) <= 120
