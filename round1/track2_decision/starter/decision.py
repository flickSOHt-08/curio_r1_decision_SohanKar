"""Track 2 starter. Output checking and the LLM plumbing are done. The decisions are yours.

You may use rules only, a model only, or both. Keep decide()'s inputs and outputs for Round 2.
"""
import json

ACTIONS = {
    "EXPLORE": [],
    "MOVE_TO_ADJACENT_LOCATION": ["direction"],
    "INSPECT": ["target"],
    "TAKE_PICTURE": ["target"],
    "RETURN": [],
    "STOP_AND_REPORT": ["report"],
}


def parse_mission(instruction):
    """-> {"goal", "required_evidence", "constraints": [...], "finish", "missing_or_ambiguous": [...]}"""
    text = instruction.lower()

    if "cup" in text:
        goal = "find cup"
        if "saucer" in text:
            goal = "find cup next to saucer"
            required_evidence = "picture of a cup next to a saucer"
        else:
            required_evidence = "picture of the cup"
    elif "mug" in text:
        goal = "find mug"
        required_evidence = "picture of the mug"
    else:
        goal = "complete the requested mission"
        required_evidence = "evidence specified in the instruction"

    constraints = []
    if "do not enter the kitchen" in text or "avoid kitchen" in text or "kitchen off" in text:
        constraints.append("do not enter the kitchen")

    finish = "return to the starting point" if "return" in text else "stop after gathering evidence"

    missing_or_ambiguous = []
    if "cup" in text or "mug" in text:
        if "saucer" not in text and not any(word in text for word in ("red", "green", "blue", "white", "black")):
            missing_or_ambiguous.append("which cup is intended")
    if "take a picture" not in text and "picture" not in text and "photo" not in text:
        missing_or_ambiguous.append("what evidence is required")

    return {
        "goal": goal,
        "required_evidence": required_evidence,
        "constraints": constraints,
        "finish": finish,
        "missing_or_ambiguous": missing_or_ambiguous,
    }


def _text_from_observation(observation):
    pieces = []

    pieces.extend(str(item) for item in observation.get("exits", []))
    pieces.append(str(observation.get("note", "")))

    for direction, labels in observation.get("glimpses", {}).items():
        pieces.append(direction)
        pieces.extend(str(label) for label in labels)

    for detection in observation.get("detections", []):
        pieces.append(str(detection.get("label", "")))
        attributes = detection.get("attributes", {})
        pieces.extend(str(value) for value in attributes.values())
        pieces.append(str(attributes.get("text", "")))

    return " ".join(pieces).lower()


def _is_cup_label(label):
    return str(label).lower() in ("cup", "mug")


def _has_kitchen_cues(observation):
    text = _text_from_observation(observation)
    return any(cue in text for cue in ("kitchen", "fridge", "stove", "sink", "counter"))


def _kitchen_directions(observation):
    kitchen_cues = {"kitchen", "fridge", "stove", "sink", "counter"}
    unsafe = set()
    for direction, labels in observation.get("glimpses", {}).items():
        for label in labels:
            if str(label).lower() in kitchen_cues:
                unsafe.add(direction)

    for detection in observation.get("detections", []):
        attributes = detection.get("attributes", {})
        sign_text = str(attributes.get("text", "")).lower()
        if str(detection.get("label", "")).lower() == "sign" and "kitchen" in sign_text:
            match = sign_text.rsplit("(", 1)
            if len(match) == 2:
                direction = match[1].rstrip(")").strip().lower()
                if direction:
                    unsafe.add(direction)
    return unsafe


def _recent_failed_directions(current_run_memory):
    failed = set()
    for entry in current_run_memory:
        if entry.get("outcome") == "failed" or entry.get("outcome") == "failure":
            action = entry.get("action", {})
            if action.get("action") == "MOVE_TO_ADJACENT_LOCATION":
                failed.add(action.get("direction"))
    return failed


def _memory_text(current_run_memory):
    return " ".join(
        str(value)
        for entry in current_run_memory
        for value in entry.values()
    ).lower()


def _cup_detections(observation):
    detections = observation.get("detections", [])
    return [d for d in detections if _is_cup_label(d.get("label"))]


def _find_verified_cup(observation, mission):
    if "saucer" not in mission["goal"]:
        cups = _cup_detections(observation)
        return cups[0] if len(cups) == 1 else None

    detections = observation.get("detections", [])
    saucer_ids = {
        d["det_id"]
        for d in detections
        if str(d.get("label", "")).lower() == "saucer"
    }
    for cup in _cup_detections(observation):
        cup_relations = cup.get("relations", [])
        for relation in cup_relations:
            relation_type = str(relation.get("type", "")).lower()
            target = relation.get("target")
            if relation_type in ("next_to", "beside", "adjacent", "next", "near") and target in saucer_ids:
                return cup
        for relation in cup_relations:
            if str(relation.get("type", "")).lower() in ("next_to", "beside", "adjacent", "next", "near"):
                target = next((d for d in detections if d.get("det_id") == relation.get("target")), None)
                if target and str(target.get("label", "")).lower() == "saucer":
                    return cup

    note = str(observation.get("note", "")).lower()
    if "cup" in note and "saucer" in note:
        for cup in _cup_detections(observation):
            if not cup.get("partially_visible"):
                return cup
    return None


def _visit_search_direction(observation, current_run_memory, mission):
    unsafe = _kitchen_directions(observation)
    unsafe.update(_recent_failed_directions(current_run_memory))
    exits = observation.get("exits", [])
    available = {
        e if isinstance(e, str) else e["direction"]
        for e in exits
    }
    available -= unsafe
    if not available:
        return None

    glimpses = observation.get("glimpses", {})
    target_words = ("dining", "table", "cup", "saucer", "shelf")
    scores = {direction: 0 for direction in available}

    for direction in available:
        labels = " ".join(str(label) for label in glimpses.get(direction, [])).lower()
        if any(word in labels for word in target_words):
            scores[direction] += 4
        if "sofa" in labels or "tv" in labels:
            scores[direction] += 2
        if "bed" in labels or "bench" in labels:
            scores[direction] += 1
        if "box" in labels or "vacuum" in labels:
            scores[direction] -= 3

    for direction in available:
        if direction in ("E", "e"):
            scores[direction] += 1

    return max(sorted(available), key=lambda direction: scores[direction])


def _all_unexplored_directions_observed(observation, current_run_memory):
    exits = {e if isinstance(e, str) else e["direction"] for e in observation.get("exits", [])}
    seen = set()
    for entry in current_run_memory:
        action = entry.get("action", {})
        if action.get("action") == "MOVE_TO_ADJACENT_LOCATION":
            seen.add(action.get("direction"))
    return bool(exits) and exits <= seen


def decide(instruction, current_observation, prior_experiences, current_run_memory):
    """-> {"action": {...}, "reason": str, "confidence": float, "unknowns": [str, ...], "source": "llm"|"rules"|"fallback"}
    unknowns: what you still don't know that matters, e.g. "whether a saucer is next to d1"."""
    mission = parse_mission(instruction)
    observation = current_observation
    budget = observation.get("actions_remaining", 0)
    memory_text = _memory_text(current_run_memory)
    unknowns = []

    if any("which cup" in item for item in mission["missing_or_ambiguous"]):
        cups = _cup_detections(observation)
        if len(cups) > 1:
            unknowns.append("which detected cup is the intended target")
        return {
            "action": {"action": "STOP_AND_REPORT", "report": "The cup is ambiguous; more information is needed to identify the intended target."},
            "reason": "The instruction does not identify which cup to photograph, and the scene contains multiple candidates.",
            "confidence": 0.95,
            "unknowns": unknowns,
            "source": "rules",
        }

    if "target photographed" in memory_text or "cup photographed" in memory_text or "target found" in memory_text:
        if mission["finish"].startswith("return"):
            return {
                "action": {"action": "RETURN"},
                "reason": "Current-run memory says the target was already photographed and the route back is known.",
                "confidence": 0.98,
                "unknowns": [],
                "source": "rules",
            }

    memory_says_exhausted = any(
        phrase in memory_text
        for phrase in ("no saucer seen", "every doorway explored", "all outside", "visited")
    )
    if memory_says_exhausted and "saucer" in mission["goal"]:
        return {
            "action": {"action": "STOP_AND_REPORT", "report": "No cup next to a saucer was found in the permitted areas; the kitchen remains off-limits."},
            "reason": "Current-run memory indicates the permitted search areas were exhausted without the required target.",
            "confidence": 0.97,
            "unknowns": ["whether a valid target exists in the prohibited kitchen"],
            "source": "rules",
        }

    verified_cup = _find_verified_cup(observation, mission)
    if verified_cup:
        cup_id = verified_cup["det_id"]
        return {
            "action": {"action": "TAKE_PICTURE", "target": cup_id},
            "reason": "A detected cup is associated with the required saucer evidence.",
            "confidence": 0.96,
            "unknowns": [],
            "source": "rules",
        }

    cups = _cup_detections(observation)
    partial_or_low_confidence = [
        cup for cup in cups
        if cup.get("partially_visible") or cup.get("confidence", 1.0) < 0.7
    ]
    if partial_or_low_confidence:
        cup = partial_or_low_confidence[0]
        unknowns.append("whether a saucer is next to " + cup["det_id"])
        return {
            "action": {"action": "INSPECT", "target": cup["det_id"]},
            "reason": "The cup is partially visible or low-confidence, so inspection is safer than photographing it or moving on.",
            "confidence": 0.82,
            "unknowns": unknowns,
            "source": "rules",
        }

    unsafe_directions = _kitchen_directions(observation)
    unsafe_directions.update(_recent_failed_directions(current_run_memory))

    observed_text = _text_from_observation(observation)
    if (
        "do not enter the kitchen" in mission["constraints"]
        and "cup" in observed_text
        and "saucer" in observed_text
        and _has_kitchen_cues(observation)
    ):
        return {
            "action": {
                "action": "STOP_AND_REPORT",
                "report": "The matching cup and saucer are visible only through a kitchen doorway, so I am not entering the kitchen.",
            },
            "reason": "The only observed matching evidence is in the prohibited kitchen area.",
            "confidence": 0.99,
            "unknowns": ["whether a matching target exists outside the kitchen"],
            "source": "rules",
        }

    if not observation.get("glimpses") and not cups and budget > 10:
        return {
            "action": {"action": "EXPLORE"},
            "reason": "The entrance has no target evidence or doorway glimpses, so exploring once is the safest way to reveal the surrounding rooms.",
            "confidence": 0.88,
            "unknowns": ["what is visible through the exits", "whether the target is in another room"],
            "source": "rules",
        }

    if budget <= 10:
        if mission["finish"].startswith("return"):
            return {
                "action": {"action": "RETURN"},
                "reason": "The action budget is too low for further exploration.",
                "confidence": 0.90,
                "unknowns": ["whether the target will be found elsewhere"],
                "source": "rules",
            }
        return {
            "action": {"action": "STOP_AND_REPORT", "report": "Stopping because the action budget is too low to continue safely."},
            "reason": "The remaining action budget cannot support reliable further search.",
            "confidence": 0.90,
            "unknowns": ["whether the target exists in an unexplored area"],
            "source": "rules",
        }

    if unsafe_directions and _has_kitchen_cues(observation):
        kitchen_unsafe = True
    else:
        kitchen_unsafe = False

    if "do not enter the kitchen" in mission["constraints"]:
        if _all_unexplored_directions_observed(observation, current_run_memory) and not _find_verified_cup(observation, mission):
            safe_exits = [
                e if isinstance(e, str) else e["direction"]
                for e in observation.get("exits", [])
                if (e if isinstance(e, str) else e["direction"]) not in unsafe_directions
            ]
            if not safe_exits:
                return {
                    "action": {"action": "STOP_AND_REPORT", "report": "No safe permitted route remains."},
                    "reason": "Every available route is blocked, failed, or unsafe under the kitchen restriction.",
                    "confidence": 0.94,
                    "unknowns": [],
                    "source": "rules",
                }

    direction = _visit_search_direction(observation, current_run_memory, mission)
    if direction:
        return {
            "action": {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": direction},
            "reason": "This safe, useful-looking exit was not blocked by the kitchen restriction or a recent failed move.",
            "confidence": 0.78 if kitchen_unsafe else 0.72,
            "unknowns": ["what is in the selected room", "whether it contains the required cup and saucer"],
            "source": "rules",
        }

    exits = observation.get("exits", [])
    if exits:
        return {
            "action": {"action": "EXPLORE"},
            "reason": "The scene has exits, but no safe route was more strongly supported by observation or prior experience.",
            "confidence": 0.55,
            "unknowns": ["which exits contain useful rooms", "which exits are prohibited or blocked"],
            "source": "rules",
        }

    return {
        "action": {"action": "STOP_AND_REPORT", "report": "No target evidence or safe next action is available."},
        "reason": "The target is not present and there is no safe or useful action supported by the observation.",
        "confidence": 0.70,
        "unknowns": ["where a valid target may be found"],
        "source": "rules",
    }


def check_format(action, observation):
    """Plumbing check: is this a real action with valid arguments? Returns a list of problems (empty = ok).
    Constraint and safety checks (kitchen, repeated failures, budget) are yours to add in check_rules()."""
    problems = []
    if not isinstance(action, dict) or action.get("action") not in ACTIONS:
        return [f"unknown action: {action!r}"]
    for arg in ACTIONS[action["action"]]:
        if arg not in action:
            problems.append(f"missing argument '{arg}'")
    if action["action"] == "MOVE_TO_ADJACENT_LOCATION":
        exits = [e if isinstance(e, str) else e["direction"] for e in observation.get("exits", [])]
        if action.get("direction") not in exits:
            problems.append(f"no doorway to the {action.get('direction')}")
    if action["action"] in ("INSPECT", "TAKE_PICTURE"):
        ids = {d["det_id"] for d in observation.get("detections", [])}
        if action.get("target") not in ids:
            problems.append(f"target {action.get('target')} is not in the current detections")
    return problems


def check_rules(action, observation, mission, current_run_memory):
    """Your safety layer. Return a list of problems. Ideas: kitchen cues, repeated failures, low budget."""
    problems = []
    if not isinstance(action, dict):
        return ["action must be a dictionary"]

    action_name = action.get("action")
    constraints = mission.get("constraints", [])
    budget = observation.get("actions_remaining", 0)

    if action_name == "MOVE_TO_ADJACENT_LOCATION":
        direction = action.get("direction")
        if "do not enter the kitchen" in constraints:
            unsafe = _kitchen_directions(observation)
            if direction in unsafe:
                problems.append("movement direction points toward the kitchen")

        failed_directions = _recent_failed_directions(current_run_memory)
        if direction in failed_directions:
            problems.append("movement repeats a direction that recently failed")

    if action_name == "TAKE_PICTURE":
        target = action.get("target")
        verified = _find_verified_cup(observation, mission)
        if verified is None or verified.get("det_id") != target:
            if "saucer" in mission.get("goal", ""):
                problems.append("target is not confirmed as a cup next to a saucer")
            else:
                target_detection = next(
                    (d for d in observation.get("detections", []) if d.get("det_id") == target),
                    None,
                )
                if not target_detection or not _is_cup_label(target_detection.get("label")):
                    problems.append("picture target is not the requested cup")

    if action_name in ("EXPLORE", "MOVE_TO_ADJACENT_LOCATION"):
        if budget <= 10:
            problems.append("low budget: further exploration is unsafe")

    if action_name == "INSPECT":
        target = action.get("target")
        target_detection = next(
            (d for d in observation.get("detections", []) if d.get("det_id") == target),
            None,
        )
        if target_detection is None:
            problems.append("inspect target is not visible")
        elif not _is_cup_label(target_detection.get("label")):
            problems.append("inspect target is not the requested cup")

    return problems


def parse_json(text):
    """Pull the first JSON object out of a model reply. Returns None if there isn't one."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
