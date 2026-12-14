import base64
import io
import os

import pytest
from PIL import Image

from grasp.multimodal.utils import (
    audio_base64_to_file,
    extract_user_input,
    guess_modality_type,
    is_multimodal_payload,
    media_reference_hint,
    rescale_image,
)
from grasp.utils import FunctionCallException


def png_bytes(width: int, height: int) -> bytes:
    img = Image.new("RGB", (width, height), color="red")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def decode_data_url(data_url: str) -> Image.Image:
    encoded = data_url.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(encoded)))


def test_extract_user_input_returns_indexed_media():
    assert extract_user_input("USER_INPUT2", ["a", "b", "c"]) == "b"


def test_extract_user_input_passthrough():
    assert extract_user_input("https://example.com/x.png", ["a"]) == "https://example.com/x.png"


def test_extract_user_input_out_of_range():
    with pytest.raises(FunctionCallException, match="out of range"):
        extract_user_input("USER_INPUT5", ["a"])


def test_extract_user_input_invalid_reference():
    with pytest.raises(FunctionCallException, match="Invalid USER_INPUT"):
        extract_user_input("USER_INPUTabc", ["a"])


def test_extract_user_input_without_index():
    with pytest.raises(FunctionCallException, match="Invalid USER_INPUT"):
        extract_user_input("USER_INPUT", ["a"])


def test_extract_user_input_without_media():
    with pytest.raises(FunctionCallException, match="No user media input"):
        extract_user_input("USER_INPUT1", None)


def test_guess_modality_type_url():
    assert guess_modality_type("http://example.com/x.png") == "url"
    assert guess_modality_type("https://example.com/x.png") == "url"


def test_guess_modality_type_base64():
    assert guess_modality_type("data:image/png;base64,AAAA") == "base64"


def test_guess_modality_type_file():
    assert guess_modality_type("/tmp/image.png") == "file"


def test_is_multimodal_payload_with_media():
    assert is_multimodal_payload({"input": "go", "image_input": ["x"]})
    assert is_multimodal_payload({"input": "go", "image_url": "x"})
    assert is_multimodal_payload({"input": "go", "audio_input": "x"})


def test_is_multimodal_payload_without_media():
    assert not is_multimodal_payload({"input": "go"})
    assert not is_multimodal_payload({"image_input": ["x"]})
    assert not is_multimodal_payload("go")


def test_media_reference_hint_empty():
    assert media_reference_hint(0, 0) == ""


def test_media_reference_hint_indices():
    hint = media_reference_hint(2, 1)
    assert "USER_INPUT1 (modality='image')" in hint
    assert "USER_INPUT2 (modality='image')" in hint
    assert "USER_INPUT3 (modality='audio')" in hint


def test_rescale_image_small_image_unchanged():
    data_url = rescale_image(png_bytes(200, 100), "image/png", 1024)
    assert data_url.startswith("data:image/jpeg;base64,")
    img = decode_data_url(data_url)
    assert img.size == (200, 100)


def test_rescale_image_downscales():
    data_url = rescale_image(png_bytes(3000, 2000), "image/png", 1024)
    img = decode_data_url(data_url)
    assert max(img.size) == 1024


def test_audio_base64_to_file_roundtrip():
    encoded = base64.b64encode(b"audio-bytes").decode()
    path = audio_base64_to_file(encoded)
    try:
        with open(path, "rb") as f:
            assert f.read() == b"audio-bytes"
    finally:
        os.remove(path)


def test_audio_base64_to_file_strips_data_prefix():
    encoded = base64.b64encode(b"audio-bytes").decode()
    path = audio_base64_to_file(f"data:audio/wav;base64,{encoded}", suffix=".mp3")
    try:
        assert path.endswith(".mp3")
        with open(path, "rb") as f:
            assert f.read() == b"audio-bytes"
    finally:
        os.remove(path)
