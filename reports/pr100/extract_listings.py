"""Extract the paired code excerpts for the CAPE* report from the two formula commits and their parents."""

import argparse
import subprocess
from pathlib import Path
from textwrap import dedent

BASE = "aca61f507bdad3396a19fdf9ba66706031370eba"
INTERPOLATION = "ad631a8b342f92c980b307d42ca9b7e61a5471bf"
INTEGRATION = "1d5804d73947889b86e6827a2ce095fbb2084436"
KERNEL = "src/tcpyPI/pi.py"
CHECK = "tests/test_cape_log_pressure.py"

# Omitted source lines are marked with an ellipsis. Use each formula commit and
# its immediate parent so the paired snippets contain the same surrounding code.
LISTINGS = [
    ("oldLaunch", BASE, KERNEL, [(313, 320)]),
    ("newLaunch", INTERPOLATION, KERNEL, [(315, 320)]),
    ("oldLayers", INTERPOLATION, KERNEL, [(340, 340)]),
    ("newWork", INTEGRATION, KERNEL, [(345, 345)]),
    ("oldCross", BASE, KERNEL, [(332, 332), (337, 340)]),
    ("newCross", INTERPOLATION, KERNEL, [(330, 330), (332, 333), (338, 338)]),
    ("oldPeakWork", INTERPOLATION, KERNEL, [(334, 334)]),
    ("newPeakWork", INTEGRATION, KERNEL, [(339, 339)]),
    ("sharedTest", INTERPOLATION, CHECK, [(14, 18)]),
]


# The if guard and density-temperature interpolation survive the change verbatim.
CONTEXT = {"oldLaunch": {315, 318, 319}, "newLaunch": {316, 318, 319}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tex = []
    for name, revision, file, ranges in LISTINGS:
        source = subprocess.check_output(
            ["git", "-C", str(args.repo), "show", f"{revision}:{file}"], text=True
        ).splitlines()
        numbered = [
            (i, source[i - 1]) for first, last in ranges for i in range(first, last + 1)
        ]
        lines = dedent("\n".join(line for _, line in numbered)).splitlines()
        mark = "-" if name.startswith("old") else "+"
        tex.append("\\newcommand{\\" + name + "}{\\sourcebox{%")
        previous = numbered[0][0] - 1
        for (index, _), line in zip(numbered, lines, strict=True):
            if index != previous + 1:
                tex.append(r"\sourcegap%")
            previous = index
            code = line.lstrip()
            indent = len(line) - len(code)
            code = code.replace("_", r"\_").replace("#", r"\#")
            marker = " " if index in CONTEXT.get(name, ()) else mark
            tex.append(r"\srcline{%d}{%s}{%d}{%s}%%" % (index, marker, indent, code))
        tex.append("}}")
    args.output.write_text("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()
