"""Keep the Qt scene and Chromium compositor on the same rendering path."""
import pytest

import desktop_app as desktop


def configure(*argv, windows=True, **env):
    args = desktop._build_arg_parser().parse_args(argv)
    software = desktop._configure_rendering(args, env, windows=windows)
    return software, env


def test_windows_default_uses_software_for_both_layers():
    software, env = configure(QTWEBENGINE_CHROMIUM_FLAGS="--lang=zh-CN --disable-gpu-rasterization")
    assert software and env["QT_QUICK_BACKEND"] == "software"
    flags = env["QTWEBENGINE_CHROMIUM_FLAGS"].split()
    assert "--lang=zh-CN" in flags and flags.count("--disable-gpu") == 1
    software, env = configure("--software-gpu", STRONGHOLD_SOFTWARE_GPU="0", **env)
    assert software and env["QTWEBENGINE_CHROMIUM_FLAGS"].split().count("--disable-gpu") == 1


def test_hardware_opt_in_and_headless_priority():
    mode, env = configure("--hardware-gpu", STRONGHOLD_SOFTWARE_GPU="1", QT_QUICK_BACKEND="software",
                          QTWEBENGINE_CHROMIUM_FLAGS='--disable-gpu --foo="alpha beta"')
    assert not mode and "QT_QUICK_BACKEND" not in env
    assert env["QTWEBENGINE_CHROMIUM_FLAGS"] == '--foo="alpha beta"'
    assert configure("--headless", "--hardware-gpu")[0]
    assert configure(QT_QPA_PLATFORM="offscreen", windows=False)[0]
    assert not configure(STRONGHOLD_SOFTWARE_GPU="0")[0]
    assert not configure(windows=False)[0]
    with pytest.raises(SystemExit):
        configure("--software-gpu", "--hardware-gpu")
