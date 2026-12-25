from PIL import Image

from assetwright.sheet import contact_sheet


def test_pictures_keep_their_shape(tmp_path):
    Image.new("RGB", (480, 480)).save(tmp_path / "square.png")
    contact_sheet([("views", [tmp_path / "square.png"] * 4)], tmp_path / "sheet.png")
    with Image.open(tmp_path / "sheet.png") as sheet:
        assert sheet.size == (1200, 300)
