import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from PIL import Image

import app


class ModelTests(unittest.TestCase):
    def test_model_and_preprocess_are_loaded_together(self):
        model = Mock()
        preprocess = Mock()
        with (
            patch.object(app, "get_device", return_value="cpu"),
            patch.object(app.clip, "load", return_value=(model, preprocess)) as load,
        ):
            result = app.get_model.__wrapped__()

        self.assertEqual(result, (model, preprocess))
        load.assert_called_once_with(app.MODEL_NAME, device="cpu")

    def test_pinned_torch_provides_the_clip_jit_loader(self):
        self.assertTrue(callable(getattr(app.torch.jit, "load", None)))


class DownloadTests(unittest.TestCase):
    def test_download_replaces_corrupt_files_and_reuses_valid_files(self):
        content = b"1\n2\n"
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "nested" / "app_ids.txt"
            path.parent.mkdir()
            path.write_bytes(b"partial")
            data_files = ((path, "file-id", hashlib.sha256(content).hexdigest()),)
            calls = []

            def fake_run(command, check, timeout):
                calls.append((command, check, timeout))
                Path(command[-1]).write_bytes(content)

            with (
                patch.object(app, "DATA_FILES", data_files),
                patch.object(app.subprocess, "run", side_effect=fake_run),
            ):
                app.download_data.__wrapped__()
                app.download_data.__wrapped__()

            self.assertEqual(path.read_bytes(), content)
            self.assertEqual(len(calls), 1)
            command, check, timeout = calls[0]
            self.assertEqual(command[:3], ["gdown", "file-id", "-O"])
            self.assertTrue(check)
            self.assertEqual(timeout, app.DOWNLOAD_TIMEOUT_SECONDS)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_download_rejects_a_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "image_features.npy"
            data_files = ((path, "file-id", hashlib.sha256(b"expected").hexdigest()),)

            def fake_run(command, check, timeout):
                Path(command[-1]).write_bytes(b"corrupt")

            with (
                patch.object(app, "DATA_FILES", data_files),
                patch.object(app.subprocess, "run", side_effect=fake_run),
                self.assertRaisesRegex(ValueError, "Checksum mismatch"),
            ):
                app.download_data.__wrapped__()

            self.assertFalse(path.exists())
            self.assertEqual(list(path.parent.iterdir()), [])


class ImageRequestTests(unittest.TestCase):
    def test_image_request_has_a_timeout_and_validates_the_response(self):
        buffer = io.BytesIO()
        Image.new("RGBA", (2, 3), (255, 0, 0, 128)).save(buffer, format="PNG")
        buffer.seek(0)
        response = MagicMock()
        response.__enter__.return_value = response
        response.raw = buffer
        url = "https://example.com/image.png"

        with patch.object(app.requests, "get", return_value=response) as get:
            image = app.load_image_from_url(url)

        get.assert_called_once_with(
            url=url,
            stream=True,
            timeout=app.IMAGE_REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status.assert_called_once_with()
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (2, 3))


class SearchTests(unittest.TestCase):
    def test_match_features_clamps_the_limit_and_filters_invalid_indices(self):
        index = Mock()
        index.ntotal = 2
        index.search.return_value = (None, np.array([[0, -1]], dtype=np.int64))

        with (
            patch.object(app.faiss, "normalize_L2"),
            patch.object(app, "get_app_ids", return_value=[10, 20]),
        ):
            result = app.match_features(np.array([[1.0, 0.0]]), index, 10)

        self.assertEqual(result, [10])
        self.assertEqual(index.search.call_args.args[1], 2)

    def test_match_features_handles_an_empty_index(self):
        index = Mock()
        index.ntotal = 0

        with patch.object(app.faiss, "normalize_L2") as normalize:
            result = app.match_features(np.array([[1.0, 0.0]]), index, 4)

        self.assertEqual(result, [])
        index.search.assert_not_called()
        normalize.assert_not_called()

    def test_match_text_rejects_a_blank_query(self):
        with patch.object(app.clip, "tokenize") as tokenize:
            with self.assertRaisesRegex(ValueError, "cannot be empty"):
                app.match_text("   ", Mock(), 4, Mock())

        tokenize.assert_not_called()

    def test_build_index_does_not_modify_the_source_features(self):
        features = np.array([[3.0, 4.0], [0.0, 2.0]], dtype=np.float32)
        original = features.copy()

        index = app.build_index.__wrapped__(features)

        np.testing.assert_array_equal(features, original)
        self.assertEqual(index.ntotal, 2)


if __name__ == "__main__":
    unittest.main()
