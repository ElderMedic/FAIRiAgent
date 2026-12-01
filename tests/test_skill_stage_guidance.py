"""Skill text injected into single-call stages (planner, mapper, record review)."""

from fairifier.agents.entity_structure_planner import EntityStructurePlannerAgent
from fairifier.config import config
from fairifier.skills import skill_guidance_for_stage, stage_guidance_section


def _pack(root, name, files):
    pack = root / name
    pack.mkdir(parents=True)
    for filename, text in files.items():
        (pack / filename).write_text(text, encoding="utf-8")
    return root


def test_builtin_skills_without_applies_to_are_not_injected():
    for stage in ("planner", "mapper", "record_review"):
        assert skill_guidance_for_stage(stage, config.skills_dir) == ""


def test_only_files_opted_in_for_the_stage_are_returned(tmp_path):
    root = _pack(tmp_path, "curation", {
        "SKILL.md": "---\nname: curation\napplies_to: [planner, mapper]\n---\n# Entry rules\nrecords first",
        "grain.md": "---\napplies_to: [planner]\n---\nOU is the individual",
        "values.md": "---\napplies_to: mapper\n---\nuse not provided",
        "notes.md": "no frontmatter, never injected",
    })
    planner = skill_guidance_for_stage("planner", root)
    assert "records first" in planner and "OU is the individual" in planner
    assert "use not provided" not in planner and "never injected" not in planner
    assert "applies_to" not in planner  # frontmatter is stripped
    assert planner.index("records first") < planner.index("OU is the individual")  # SKILL.md first
    mapper = skill_guidance_for_stage("mapper", root)
    assert "use not provided" in mapper and "OU is the individual" not in mapper
    assert skill_guidance_for_stage("record_review", root) == ""


def test_guidance_is_capped(tmp_path):
    root = _pack(tmp_path, "big", {"SKILL.md": "---\napplies_to: [planner]\n---\n" + "x" * 500})
    text = skill_guidance_for_stage("planner", root, max_chars=100)
    assert len(text) < 140
    assert text.endswith("[guidance truncated]")


def test_later_root_wins_for_the_same_skill_file(tmp_path):
    first = _pack(tmp_path / "a", "s", {"SKILL.md": "---\napplies_to: [mapper]\n---\nold rule"})
    second = _pack(tmp_path / "b", "s", {"SKILL.md": "---\napplies_to: [mapper]\n---\nnew rule"})
    text = skill_guidance_for_stage("mapper", first, second)
    assert "new rule" in text and "old rule" not in text


def test_section_has_stage_lead_and_is_empty_without_skills(tmp_path):
    assert stage_guidance_section("planner", tmp_path) == ""
    root = _pack(tmp_path, "s", {"SKILL.md": "---\napplies_to: [planner]\n---\nOU is the individual"})
    section = stage_guidance_section("planner", root)
    assert section.startswith("Curation guidance from matched skills.")
    assert "unless the source evidence contradicts it" in section


def test_planner_guidance_follows_configured_skill_roots(tmp_path, monkeypatch):
    root = _pack(tmp_path, "s", {"SKILL.md": "---\napplies_to: [planner]\n---\nOU is the individual"})
    monkeypatch.setattr(config, "skills_extra_dirs", (root,))
    assert "OU is the individual" in EntityStructurePlannerAgent._skill_guidance()
    monkeypatch.setattr(config, "skills_extra_dirs", ())
    assert EntityStructurePlannerAgent._skill_guidance() == ""
