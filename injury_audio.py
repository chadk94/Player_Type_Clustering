"""Short, offline fallback clips for browsers that silently skip speech."""
from base64 import b64encode
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave


def voice_clip(text):
    """Return only a playable, bounded WAV. Never let audio block visual alerts."""
    engine = shutil.which('espeak-ng')
    if not engine and sys.platform != 'darwin':
        return ''
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'announcement.wav'
            # Only the message goes to stdin. Do not interpret source markup,
            # select a system playback device, or send text to a speech service.
            command = ([engine, '-v', 'en-us', '-s', '160', '-w', str(path), '--stdin']
                       if engine else ['/usr/bin/say', '-v', 'Samantha', '-o', str(path),
                                       '--file-format=WAVE', '--data-format=LEI16@22050'])
            words = text[:240].replace('[', ' ').replace(']', ' ')
            # macOS can render at speaking speed. The hosted Linux engine
            # renders offline in a fraction of a second.
            subprocess.run(command, input=words.encode('utf-8'), timeout=2 if engine else 10, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if path.stat().st_size > 1_000_000:
                return ''
            with wave.open(str(path), 'rb') as clip:
                if clip.getnframes() < clip.getframerate() // 4:
                    return ''
            return 'data:audio/wav;base64,' + b64encode(path.read_bytes()).decode('ascii')
    except (OSError, EOFError, wave.Error, subprocess.SubprocessError):
        return ''
