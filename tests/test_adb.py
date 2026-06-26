import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from tests.harness.adb import ADBCommandError, ADBController, ADBTimeoutError, CallState


@pytest.mark.asyncio
async def test_get_call_state_idle():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="mCallState=0"):
        assert await adb.get_call_state() == CallState.IDLE


@pytest.mark.asyncio
async def test_get_call_state_ringing():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="mCallState=1"):
        assert await adb.get_call_state() == CallState.RINGING


@pytest.mark.asyncio
async def test_get_call_state_offhook():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="mCallState=2"):
        assert await adb.get_call_state() == CallState.OFFHOOK


@pytest.mark.asyncio
async def test_get_call_state_unknown_on_parse_failure():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="garbage output"):
        assert await adb.get_call_state() == CallState.UNKNOWN


@pytest.mark.asyncio
async def test_get_call_state_unknown_on_timeout():
    adb = ADBController()
    with patch.object(adb, "shell", side_effect=ADBTimeoutError("timeout")):
        assert await adb.get_call_state() == CallState.UNKNOWN


@pytest.mark.asyncio
async def test_shell_timeout():
    adb = ADBController()
    with patch("asyncio.create_subprocess_exec") as mock_exec:
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError)
        mock_proc.kill = AsyncMock()
        mock_proc.wait = AsyncMock()
        mock_exec.return_value = mock_proc
        with pytest.raises(ADBTimeoutError):
            await adb.shell("slow command", timeout=0.1)


@pytest.mark.asyncio
async def test_shell_command_error():
    adb = ADBController()
    with patch("asyncio.create_subprocess_exec") as mock_exec:
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"", b"error msg"))
        mock_proc.returncode = 1
        mock_exec.return_value = mock_proc
        with pytest.raises(ADBCommandError):
            await adb.shell("bad command")


@pytest.mark.asyncio
async def test_answer_call():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="") as mock:
        await adb.answer_call()
        mock.assert_called_once_with("input keyevent 5")


@pytest.mark.asyncio
async def test_place_call():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="") as mock:
        await adb.place_call("+18005551234")
        mock.assert_called_once_with("am start -a android.intent.action.CALL -d tel:+18005551234")


@pytest.mark.asyncio
async def test_hang_up():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="") as mock:
        await adb.hang_up()
        mock.assert_called_once_with("input keyevent 6")


@pytest.mark.asyncio
async def test_device_id_passed_to_args():
    adb = ADBController(device_id="ABC123")
    assert adb._adb_args() == ["adb", "-s", "ABC123"]


@pytest.mark.asyncio
async def test_no_device_id():
    adb = ADBController()
    assert adb._adb_args() == ["adb"]


@pytest.mark.asyncio
async def test_get_call_state_fallback_uppercase():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="some RINGING state text"):
        assert await adb.get_call_state() == CallState.RINGING


# --- Missing coverage: get_caller_id ---


@pytest.mark.asyncio
async def test_get_caller_id_parses_number():
    adb = ADBController()
    call_log = "Row: 0 number=+15551234567, type=1, date=1775062184281"
    with patch.object(adb, "shell", return_value=call_log):
        result = await adb.get_caller_id()
        assert result == "+15551234567"


@pytest.mark.asyncio
async def test_get_caller_id_returns_unknown_on_error():
    adb = ADBController()
    with patch.object(adb, "shell", side_effect=ADBTimeoutError("timeout")):
        result = await adb.get_caller_id()
        assert result == "unknown"


@pytest.mark.asyncio
async def test_get_caller_id_returns_unknown_on_empty():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="no match here"):
        result = await adb.get_caller_id()
        assert result == "unknown"


# --- Missing coverage: is_connected ---


@pytest.mark.asyncio
async def test_is_connected_true():
    adb = ADBController()
    with patch("asyncio.create_subprocess_exec") as mock_exec:
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"device", b""))
        mock_exec.return_value = mock_proc
        assert await adb.is_connected() is True


@pytest.mark.asyncio
async def test_is_connected_false_on_error():
    adb = ADBController()
    with patch("asyncio.create_subprocess_exec", side_effect=Exception("no device")):
        assert await adb.is_connected() is False


# --- Missing coverage: is_rooted ---


@pytest.mark.asyncio
async def test_is_rooted_true():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="uid=0(root) gid=0(root)"):
        assert await adb.is_rooted() is True


@pytest.mark.asyncio
async def test_is_rooted_false():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="uid=1000(shell)"):
        assert await adb.is_rooted() is False


@pytest.mark.asyncio
async def test_is_rooted_false_on_error():
    adb = ADBController()
    with patch.object(adb, "shell", side_effect=ADBCommandError(1, "not found")):
        assert await adb.is_rooted() is False


# --- Missing coverage: keep_awake ---


@pytest.mark.asyncio
async def test_keep_awake_enable():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="") as mock:
        await adb.keep_awake(True)
        assert mock.call_count == 2
        mock.assert_any_call("svc power stayon true")
        mock.assert_any_call("settings put global stay_on_while_plugged_in 3")


@pytest.mark.asyncio
async def test_keep_awake_disable():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="") as mock:
        await adb.keep_awake(False)
        mock.assert_called_once_with("svc power stayon false")


# --- Missing coverage: start_capture/start_playback args ---


@pytest.mark.asyncio
async def test_start_capture_args():
    adb = ADBController(device_id="PHONE1")
    with patch("asyncio.create_subprocess_exec") as mock_exec:
        mock_exec.return_value = AsyncMock()
        await adb.start_capture(card=0, device=37, rate=8000, channels=1)
        args = mock_exec.call_args[0]
        assert "adb" in args
        assert "-s" in args
        assert "PHONE1" in args
        assert "tinycap" in " ".join(str(a) for a in args)
        assert "-D 0" in " ".join(str(a) for a in args)
        assert "-d 37" in " ".join(str(a) for a in args)
        assert "-r 8000" in " ".join(str(a) for a in args)


@pytest.mark.asyncio
async def test_start_playback_args():
    adb = ADBController()
    with patch("asyncio.create_subprocess_exec") as mock_exec:
        mock_exec.return_value = AsyncMock()
        await adb.start_playback(card=0, device=36, rate=8000, channels=1)
        args = mock_exec.call_args[0]
        assert "tinyplay" in " ".join(str(a) for a in args)
        assert "-d 36" in " ".join(str(a) for a in args)


# --- Missing coverage: get_call_state fallback for OFFHOOK and IDLE ---


@pytest.mark.asyncio
async def test_get_call_state_fallback_offhook():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="call state OFFHOOK now"):
        assert await adb.get_call_state() == CallState.OFFHOOK


@pytest.mark.asyncio
async def test_get_call_state_fallback_idle():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="phone is IDLE"):
        assert await adb.get_call_state() == CallState.IDLE


@pytest.mark.asyncio
async def test_get_call_state_command_error_returns_unknown():
    adb = ADBController()
    with patch.object(adb, "shell", side_effect=ADBCommandError(1, "error")):
        assert await adb.get_call_state() == CallState.UNKNOWN


# --- VoLTE method tests ---


@pytest.mark.asyncio
async def test_start_volte_capture_args():
    adb = ADBController(device_id="PHONE1")
    with patch("asyncio.create_subprocess_exec") as mock_exec:
        mock_exec.return_value = AsyncMock()
        await adb.start_volte_capture()
        args = mock_exec.call_args[0]
        cmd_str = " ".join(str(a) for a in args)
        assert "su -c" in cmd_str
        assert "VoLTECapture" in cmd_str
        kwargs = mock_exec.call_args[1]
        assert kwargs["stdout"] == asyncio.subprocess.PIPE
        assert kwargs["stderr"] == asyncio.subprocess.PIPE


@pytest.mark.asyncio
async def test_start_volte_inject_args():
    adb = ADBController(device_id="PHONE1")
    with patch("asyncio.create_subprocess_exec") as mock_exec:
        mock_exec.return_value = AsyncMock()
        await adb.start_volte_inject()
        args = mock_exec.call_args[0]
        cmd_str = " ".join(str(a) for a in args)
        assert "su 1001" in cmd_str
        assert "VoLTEInject" in cmd_str
        kwargs = mock_exec.call_args[1]
        assert kwargs["stdin"] == asyncio.subprocess.PIPE
        assert kwargs["stderr"] == asyncio.subprocess.PIPE


@pytest.mark.asyncio
async def test_mute_microphone_success():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="") as mock:
        await adb.mute_microphone()
        call_cmd = mock.call_args[0][0]
        assert "--mute" in call_cmd


@pytest.mark.asyncio
async def test_unmute_microphone_success():
    adb = ADBController()
    with patch.object(adb, "shell", return_value="") as mock:
        await adb.unmute_microphone()
        call_cmd = mock.call_args[0][0]
        assert "--unmute" in call_cmd


@pytest.mark.asyncio
async def test_push_dex_success():
    adb = ADBController(device_id="PHONE1")
    with patch("asyncio.create_subprocess_exec") as mock_exec:
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"", b""))
        mock_exec.return_value = mock_proc
        await adb.push_dex("/local/volte.dex", "/data/local/tmp/volte.dex")
        args = mock_exec.call_args[0]
        assert "push" in args
        assert "/local/volte.dex" in args
        assert "/data/local/tmp/volte.dex" in args


@pytest.mark.asyncio
async def test_mute_microphone_custom_dex_path():
    adb = ADBController()
    custom_path = "/data/local/tmp/custom_volte.dex"
    with patch.object(adb, "shell", return_value="") as mock:
        await adb.mute_microphone(dex_path=custom_path)
        call_cmd = mock.call_args[0][0]
        assert custom_path in call_cmd
