from base64 import b64decode
import io
from pathlib import Path
import subprocess
from unittest import TestCase
from unittest.mock import patch
import wave

from injury_audio import voice_clip


class BackupAudioTests(TestCase):
    @patch('injury_audio.sys.platform', 'darwin')
    @patch('injury_audio.shutil.which', return_value=None)
    def test_mac_fallback_allows_time_for_a_full_sentence(self, _engine):
        with patch('injury_audio.subprocess.run', side_effect=OSError()) as render:
            self.assertEqual(voice_clip('Test player is now questionable.'), '')
            self.assertEqual(render.call_args.args[0][0], '/usr/bin/say')
            self.assertGreaterEqual(render.call_args.kwargs['timeout'], 5)

    @patch('injury_audio.shutil.which', return_value='/usr/bin/espeak-ng')
    def test_short_clip_and_private_temporary_file(self, _engine):
        def render(command, **kwargs):
            self.assertIn('--stdin', command)
            self.assertEqual(kwargs['input'].decode(), 'Test Player is now out.')
            self.assertNotIn('Test Player', ' '.join(command))
            self.path = Path(command[command.index('-w') + 1])
            with wave.open(str(self.path), 'wb') as audio:
                audio.setparams((1, 2, 22050, 0, 'NONE', ''))
                audio.writeframes(b'\x00\x20' * 22050)
        with patch('injury_audio.subprocess.run', side_effect=render):
            data = voice_clip('Test Player is now out.')
        self.assertFalse(self.path.exists())
        self.assertTrue(data.startswith('data:audio/wav;base64,'))
        with wave.open(io.BytesIO(b64decode(data.split(',')[1]))) as audio:
            self.assertEqual(audio.getnframes(), 22050)

    @patch('injury_audio.shutil.which', return_value='/usr/bin/espeak-ng')
    def test_unavailable_engine_timeout_or_invalid_output_leaves_native_speech_intact(self, _engine):
        for problem in (OSError(), subprocess.TimeoutExpired('speech', 2), None):
            with patch('injury_audio.subprocess.run', side_effect=problem):
                self.assertEqual(voice_clip('Test Player is now out.'), '')
