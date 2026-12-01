"""What each gesture does to the robot. Kept apart from the ROS node so it's testable
and so the real arm (ESP32) can reuse the same rules later.

  open       move, gripper open
  pinch      move, gripper closed
  fist       clutch: arm holds still, gripper keeps its state
  thumbs_up  recenter: drop the clutch offset
  other      move, gripper keeps its state unless thumb and index are clearly apart
"""
from dataclasses import dataclass

# pinch closes below 0.35 (gestures.PINCH_THRESHOLD), the gap is the hysteresis
RELEASE_RATIO = 0.55


@dataclass
class Command:
    clutch: bool
    gripper_closed: bool
    recenter: bool


def gesture_from_msg(m: dict) -> str:
    # older tracker versions only send "closed"
    return m.get("gesture") or ("pinch" if m.get("closed") else "open")


class GestureActions:
    def __init__(self, release_ratio: float = RELEASE_RATIO):
        self.release_ratio = release_ratio
        self.gripper_closed = False
        self.gesture = None

    def __call__(self, gesture: str, pinch: float | None = None) -> Command:
        if gesture == "pinch":
            self.gripper_closed = True
        elif gesture == "open":
            self.gripper_closed = False
        elif gesture == "other" and pinch is not None and pinch > self.release_ratio:
            # letting go of a pinch rarely lands on a clean "open": the hand passes
            # through half-open poses the classifier calls "other" and the gripper stayed shut
            self.gripper_closed = False
        recenter = gesture == "thumbs_up" and self.gesture != "thumbs_up"
        self.gesture = gesture
        return Command(clutch=gesture == "fist", gripper_closed=self.gripper_closed, recenter=recenter)
