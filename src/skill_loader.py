from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SKILLS_DIR = PROJECT_ROOT / "skills"


def parse_skill(file_path: Path) -> dict:
    """Parse a SKILL.md file into metadata and instructions."""

    content = file_path.read_text(encoding="utf-8")

    parts = content.split("---", 2)

    if len(parts) != 3 or parts[0].strip():
        raise ValueError(f"Invalid skill format: {file_path}")

    metadata = yaml.safe_load(parts[1])

    if not isinstance(metadata, dict):
        raise ValueError("Invalid skill metadata.")

    name = metadata.get("name")
    description = metadata.get("description")

    if not isinstance(name, str) or not name:
        raise ValueError("Skill name is required.")

    if name != file_path.parent.name:
        raise ValueError("Skill name must match directory name.")

    if not isinstance(description, str) or not description:
        raise ValueError("Skill description is required.")

    return {
        "name": name,
        "description": description,
        "instructions": parts[2].strip()
    }


def discover_skills() -> list[dict]:
    """Discover available skills and return only their metadata."""

    skills = []

    for file_path in sorted(SKILLS_DIR.glob("*/SKILL.md")):

        skill = parse_skill(file_path)

        skills.append({
            "name": skill["name"],
            "description": skill["description"]
        })

    return skills


def load_skill(name: str) -> dict:
    """Load the full instructions of a registered skill."""

    for file_path in sorted(SKILLS_DIR.glob("*/SKILL.md")):

        skill = parse_skill(file_path)

        if skill["name"] == name:
            return skill

    raise ValueError(f"Unknown skill: {name}")


def main():

    import json

    print("Available skills:")
    print(json.dumps(discover_skills(), indent=2))

    print("\nFull scientific analysis skill:")
    print(load_skill("scientific-analysis")["instructions"])


if __name__ == "__main__":
    main()
