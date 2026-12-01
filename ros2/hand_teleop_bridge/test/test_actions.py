from hand_teleop_bridge.actions import GestureActions, gesture_from_msg


def test_gripper_follows_pinch_and_open():
    a = GestureActions()
    assert not a("open").gripper_closed
    assert a("pinch").gripper_closed
    assert not a("open").gripper_closed


def test_fist_clutches_and_keeps_the_gripper_closed():
    a = GestureActions()
    a("pinch")
    cmd = a("fist")
    assert cmd.clutch and cmd.gripper_closed
    assert a("other").gripper_closed


def test_recenter_only_once_per_thumbs_up():
    a = GestureActions()
    assert a("thumbs_up").recenter
    assert not a("thumbs_up").recenter
    a("open")
    assert a("thumbs_up").recenter


def test_old_tracker_messages():
    assert gesture_from_msg({"closed": True}) == "pinch"
    assert gesture_from_msg({"closed": False}) == "open"
    assert gesture_from_msg({"closed": True, "gesture": "fist"}) == "fist"


def test_letting_go_through_other_opens_the_gripper():
    a = GestureActions()
    a("pinch", pinch=0.2)
    assert a("other", pinch=0.4).gripper_closed  # still in the hysteresis band
    assert not a("other", pinch=0.8).gripper_closed


def test_fist_and_thumbs_up_never_release():
    a = GestureActions()
    a("pinch", pinch=0.2)
    assert a("fist", pinch=0.9).gripper_closed
    assert a("thumbs_up", pinch=1.2).gripper_closed


def test_other_without_pinch_value_keeps_state():
    a = GestureActions()
    a("pinch")
    assert a("other").gripper_closed
