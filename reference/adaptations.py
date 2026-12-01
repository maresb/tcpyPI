"""Reviewable, test-only Octave changes. Never edit the MIT file in place."""

from octave_batch import DIGEST, REFERENCE, digest
from revisions import replace_once

STATE = (
    "iterations",
    "pm_two_back",
    "pm_old",
    "pm_new",
    "cape_a",
    "cape_m",
    "cape_star",
    "to_star",
    "m_jmin",
    "m_inb",
    "star_jmin",
    "star_inb",
    "star_pa",
    "star_pat",
    "star_na",
)


def published():
    if digest(REFERENCE) != DIGEST:
        raise ValueError("MIT source checksum mismatch")
    return REFERENCE.read_text()


def observe(code):
    """Add outputs only; preserve statements and early returns of both solvers."""
    edits = [
        ("[PMIN,VMAX,TO,IFL]= pcmin(", "[PMIN,VMAX,TO,IFL,state,history]= pcmin_observed("),
        ("TO=230.0;", "state=NaN(1,15); history=[]; previous=NaN;\n    TO=230.0;"),
        ("[CAPEM, ~, IFLAG]", "[CAPEM, ~, IFLAG, dm]"),
        ("[CAPEMS, TOMS, IFLAG]", "[CAPEMS, TOMS, IFLAG, ds]"),
        ("PMOLD=PM;\n\tPM=PNEW;", "previous=PMOLD;\n\tPMOLD=PM;\n\tPM=PNEW;"),
        (
            "NP=NP+1;",
            """NP=NP+1;
    state=[NP previous PMOLD PNEW CAPEA CAPEM CAPEMS TOMS ...
           dm.jmin dm.inb ds.jmin ds.inb ds.pa ds.pat ds.na];
    if nargout > 5
      history(end+1,:)=state;
    end""",
        ),
        ("[CAPED,TOB,IFLAG]= cape(", "[CAPED,TOB,IFLAG,d]= cape("),
        (
            "TVRDIF=zeros(1,N);",
            """TVRDIF=zeros(1,N);
      d=struct('n',N,'jmin',NaN,'inb',NaN,'plcl',NaN,'buoyancy',[], ...
               'pa',0,'pat',0,'na',0,'crossing',NaN);""",
        ),
        ("JMIN=i;", "JMIN=i; d.jmin=i;"),
        ("PLCL=PP*(RH^CHI);", "PLCL=PP*(RH^CHI); d.plcl=PLCL;"),
        ("if INB == JMIN", "d.inb=INB; d.buoyancy=TVRDIF;\n    if INB == JMIN"),
        ("PAT=RD*TVRDIF(INB)", "d.crossing=PINB;\n        PAT=RD*TVRDIF(INB)"),
        ("CAPED=PA+PAT-NA;", "d.pa=PA; d.pat=PAT; d.na=NA;\n     CAPED=PA+PAT-NA;"),
    ]
    for old, new in edits:
        code = replace_once(code, old, new)
    return code


def python_epsilon(code):
    if code.count("0.622") != 5:
        raise ValueError("outer epsilon audit failed")
    return code.replace("0.622", "(287.04/461.5)")


def parcel_settings(code, *, ascent=0, heating=1, ckcd=0.9, wind=0.8):
    """Apply the physical options to the reference with matched numerical settings."""
    for old, new in [
        ("SIG=0.0;", f"SIG={ascent};"),
        ("IDISS=1;", f"IDISS={heating};"),
        ("CKCD=0.9;", f"CKCD={ckcd};"),
        ("VREDUC=0.8;", f"VREDUC={wind};"),
    ]:
        code = replace_once(code, old, new)
    return code
