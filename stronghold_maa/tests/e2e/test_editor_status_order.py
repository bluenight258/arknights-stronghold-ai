"""Delay a real status snapshot across an editor write, without wall-clock sleeps."""

from typing import Any


def _hold_next_snapshot(browser: Any, *, empty: bool) -> None:
    browser.eval_js("""(() => {
        const read = Workbench.readStatus;
        window.heldEmpty = null;
        Workbench.readStatus = async signal => {
            Workbench.readStatus = read;
            const snapshot = await read(signal);
            window.heldEmpty = !snapshot.ai_memory || !!snapshot.ai_memory.empty;
            await new Promise(resolve => { window.releaseStatus = resolve; });
            return snapshot;
        };
        pollStatus();
    })()""")
    browser.wait_for("window.heldEmpty !== null")
    assert browser.eval_js("window.heldEmpty") is empty


def _release_snapshot(browser: Any) -> None:
    browser.eval_js("window.releaseStatus()")
    browser.wait_for("!pollingInFlight")


def test_late_status_cannot_erase_prediction_or_restore_reset_memory(
    live_server: dict[str, Any], qt_browser: Any,
) -> None:
    assert qt_browser.open(live_server["base_url"] + "/")
    qt_browser.wait_for(
        "metadataReady && connected && "
        """document.querySelector('#selModel option[value="models/local_e2e.onnx"]') !== null"""
    )
    assert qt_browser.set_value("#selBrain", "onnx")
    assert qt_browser.set_value("#selModel", "models/local_e2e.onnx")
    assert qt_browser.click("#dtabEditor")
    assert qt_browser.set_value("#edRound", 6)
    assert qt_browser.set_value("#edMoney", 15)
    assert qt_browser.set_value("#edLevel", 3)
    assert qt_browser.set_value("#edMapId", "m12")

    _hold_next_snapshot(qt_browser, empty=True)
    assert qt_browser.click("#btnApplyAiMemory")
    prediction = "document.getElementById('memPredictResult').textContent"
    qt_browser.wait_for(f"{prediction}.includes('即时决策重算完成')")
    result = qt_browser.eval_js(prediction)
    _release_snapshot(qt_browser)
    assert qt_browser.eval_js(prediction) == result
    assert qt_browser.eval_js("latestAiMemory.ocr.money") == 15

    _hold_next_snapshot(qt_browser, empty=False)
    qt_browser.eval_js("void resetMemoryNow()")
    qt_browser.wait_for("latestAiMemory === null")
    _release_snapshot(qt_browser)
    assert qt_browser.eval_js("latestAiMemory === null") is True
    assert qt_browser.eval_js(prediction) == ""
