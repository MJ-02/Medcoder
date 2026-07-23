from pathlib import Path

from utils.icd_tree import IcdTree


def test_tree_builds_inferred_prefixes(tmp_path: Path) -> None:
    source = tmp_path / "codes.txt"
    source.write_text(
        "S52101  Colles fracture of right radius, initial encounter\n"
        "S52102  Colles fracture of left radius, initial encounter\n",
        encoding="utf-8",
    )

    tree = IcdTree.from_file(source)

    assert tree.entry_count == 2
    assert [node.code for node in tree.children_for("S52")] == ["S521"]
    assert [node.code for node in tree.children_for("S521")] == ["S5210"]
    assert [node.code for node in tree.children_for("S5210")] == ["S52101", "S52102"]
    assert tree.get_node("S52101").description.startswith("Colles fracture")
