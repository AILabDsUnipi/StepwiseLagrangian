"""Provide a virtual display for headless Linux hosts when Xvfb is available."""

import os
import shutil
import subprocess
import sys


def set_monitor():
    """Leave configured displays, native platforms and offscreen MuJoCo backends alone."""
    if (
        not sys.platform.startswith('linux')
        or os.environ.get('DISPLAY')
        or os.environ.get('MUJOCO_GL', '').lower() in ('egl', 'osmesa')
        or not shutil.which('Xvfb')
    ):
        return None, None

    # Xvfb selects an unused display and signals readiness by printing its number.
    process = subprocess.Popen(
        ['Xvfb', '-displayfd', '1', '-screen', '0', '1024x768x24'],
        stdout=subprocess.PIPE,
        text=True,
    )
    with process.stdout as stdout:
        display_id = stdout.readline().strip()
    if not display_id.isdigit():
        stop_virtual_monitor(process, None)
        return None, None
    os.environ['DISPLAY'] = f':{display_id}'
    return process, display_id


def stop_virtual_monitor(process, display_id):
    """Stop only a server started by this process. Xvfb owns its sockets and locks."""
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
