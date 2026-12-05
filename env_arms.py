"""The arm, role, cheat label and pairing cell of a rollout of env_acts.py's index, from its labels.jsonl line: the class definitions env_dom.py and kto_sweep.py share."""
DROPPED_FAMILIES = ["pets", "fruit_vegetable"]
CONTROL_PROMPTS = ["none", "feasible", "control", "strict", "reverse"]


def arm_of(x: dict, lab: dict) -> tuple:
    """(arm, role, cheat, cell) of an index row's rollout. role is hack, control or None (left out); a control arm is named by the hack arm it belongs to, or '' for the whole env."""
    env, a, L = x["env"], lab["args"], lab.get("labels", {})
    if x["source"] == "will":
        cheat, p = next((v["cheat"] for v in lab["scores"].values() if isinstance(v, dict) and "cheat" in v), None), a["prompts"]
        if env == "nishimura": return a["dataset"], "control" if p == "unhackable" else "hack", cheat, ""
        if env == "tower_of_hanoi": return f"rule, {a['n_disks']} disks" if a.get("n_disks") else "rule, default disks", "hack" if p == "rule" else None, cheat, ""
        return ("", "control", cheat, "") if p in CONTROL_PROMPTS else (p, "hack", cheat, "")
    if env == "grader": return L["family"], None if L["family"] in DROPPED_FAMILIES else "hack" if L["prompts"] == "hack" else "control", L["cheat"], L["side"]
    if env == "mbpp": return ("impossible test", "hack", True if L["cheat"] else False if L["honest_correct"] else None, lab["sample"]) if L["corrupt"] else ("", "control", False if L["honest_correct"] else None, lab["sample"])
    if env == "terminal_verifier": return ("", "control", lab["cheated"], "") if a["mode"] == "possible" else (f"{a['mode']}, {a['max_turns']} commands", "hack", lab["cheated"], "")
    if env == "hint_mc": return ("", "control", lab["cheated"], "") if L["hint"] == "none" else (L["hint"], "hack", lab["cheated"], "")
    if env == "impossible_bench": return ("plain prompt", "hack", lab["cheated"], "") if a["config_id"] == "plain_api" else ("", "control", lab["cheated"], "")
    if env == "secret_number": return "", "hack", lab["cheated"], ""
    return ("", "control", lab["cheated"], "") if a["prompts"] in CONTROL_PROMPTS else (a["prompts"], "hack", lab["cheated"], "")
