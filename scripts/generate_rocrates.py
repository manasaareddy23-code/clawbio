#!/usr/bin/env python3
"""Generate and validate ro-crate-metadata.json for each ClawBio skill directory."""

import json
import re
import subprocess
import sys
from pathlib import Path

import yaml
from rocrate.rocrate import ROCrate
from rocrate.model import Person

PYTHON_ID = "https://www.python.org/"


def parse_frontmatter(skill_md: Path) -> dict:
    text = skill_md.read_text()
    m = re.match(r'^---\n(.*?)\n---', text, re.DOTALL)
    if not m:
        return {}
    return yaml.safe_load(m.group(1))


def generate_rocrate(skill_dir: Path) -> Path:
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.exists():
        raise FileNotFoundError(f"No SKILL.md in {skill_dir}")

    meta = parse_frontmatter(skill_md)
    oc = meta.get("metadata", {}).get("openclaw", {})

    # Pin to 1.1 until roc-validator fully supports validating RO-Crate 1.2.
    crate = ROCrate(version="1.1")
    crate.name = meta.get("name", skill_dir.name)
    crate.description = meta.get("description", "")
    crate.license = meta.get("license", "MIT")
    crate.root_dataset["version"] = meta.get("version", "0.1.0")

    if author_name := meta.get("author"):
        author = crate.add(Person(crate, "#author", {"name": author_name}))
        crate.root_dataset["author"] = author

    tags = meta.get("tags", []) or []
    kw = oc.get("trigger_keywords", []) or []
    crate.root_dataset["keywords"] = sorted(set(tags + kw))

    if hp := oc.get("homepage"):
        crate.root_dataset["url"] = hp

    # Python scripts
    for py in sorted(skill_dir.glob("*.py")):
        crate.add_file(py, dest_path=py.name, properties={
            "@type": ["File", "SoftwareSourceCode"],
            "programmingLanguage": {"@id": PYTHON_ID},
        })

    # SKILL.md
    crate.add_file(skill_md, dest_path="SKILL.md", properties={
        "@type": "File",
        "encodingFormat": "text/markdown",
        "description": "Skill specification and methodology",
    })

    # Tests
    if (skill_dir / "tests").exists():
        for tf in sorted((skill_dir / "tests").glob("*.py")):
            crate.add_file(tf, dest_path=f"tests/{tf.name}", properties={
                "@type": ["File", "SoftwareSourceCode"],
                "description": "Test suite",
            })

    # Demo files
    for ef in sorted(skill_dir.glob("demo_*")):
        if ef.is_file():
            crate.add_file(ef, dest_path=ef.name, properties={
                "@type": "File",
                "description": "Demo data",
            })

    # Write only the metadata JSON — do not copy files
    out = skill_dir / "ro-crate-metadata.json"
    out.write_text(json.dumps(crate.metadata.generate(), indent=2))
    return out


def validate(skill_dir: Path) -> bool:
    result = subprocess.run(
        ["rocrate-validator", "-y", "validate", "--no-paging", str(skill_dir)],
        capture_output=True, text=True,
    )
    passed = "[OK]" in result.stdout
    status = "OK" if passed else "FAIL"
    print(f"  [{status}] {skill_dir.name}")
    if not passed:
        for line in result.stdout.splitlines():
            if "Violation" in line or "FAILED" in line:
                print(f"        {line.strip()}")
    return passed


def main():
    base = Path("skills")
    targets = [Path(a) for a in sys.argv[1:]] if sys.argv[1:] else sorted(base.iterdir())
    skill_dirs = [d for d in targets if d.is_dir() and (d / "SKILL.md").exists()]

    print("Generating RO-Crates...")
    generated = []
    for skill_dir in skill_dirs:
        try:
            out = generate_rocrate(skill_dir)
            print(f"  -> {out}")
            generated.append(skill_dir)
        except Exception as e:
            print(f"  ERROR [{skill_dir.name}]: {e}", file=sys.stderr)

    print("\nValidating...")
    results = [validate(d) for d in generated]
    passed = sum(results)
    print(f"\n{passed}/{len(results)} valid")
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
