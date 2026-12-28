"""AIRAC data of each provider, as listed in the configuration file.

One section per provider, under ``airac``: the folder of all the cycles
(``root``), and/or the path of each cycle (``2612 = ...``)::

    [airac.eurocontrol.aixm]
    root = ~/Documents/data/airac/eurocontrol_aixm/
    2612 = ~/elsewhere/AIRAC_2612

    [airac.eurocontrol.ddr]
    2111 = ~/Documents/data/airac/eurocontrol_ddr/ENV_PostOPS_AIRAC_2111.zip

    [airac.aixm]
    # one folder per country: china/, france/, uk/…
    root = ~/Documents/data/airac/open_aixm/
           ~/Documents/data/airac/other_aixm/

    [airac.faa.nasr]
    # 28DaySubscription_Effective_*.zip
    root = ~/.cache/traffic/nasr/

    [airac.faa.cifp]
    # CIFP_YYMMDD.zip
    root = ~/Documents/data/airac/faa_cifp/

    [airac.aiploader]
    # <region>/<country>/<date>.tar.zst
    root = ~/Documents/data/airac/aiploader/

    [airac.xplane]
    # xplane11_native_1901.zip
    root = ~/Documents/data/airac/xplane/

In a ``root`` folder, the cycle of each file or folder is read in its name
(``AIRAC_2612``, ``AIRAC 1903``, ``_AIRAC2612_``, and else a folder named
``1901`` or an archive named ``..._1901.zip`` or
``...-2613-r1.zip``). A cycle given by its own
key comes first. A section written ``[[...]]`` is read as ``[...]``.
"""

from __future__ import annotations

import configparser
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

#: The providers, by section name.
SECTIONS = {
    "airac.eurocontrol.aixm": "eurocontrol.aixm",
    "airac.eurocontrol.ddr": "eurocontrol.ddr",
    "airac.aixm": "aixm",
    # the former sections of the data sets of China and France
    "airac.eaipchina": "eaipchina",
    "airac.sia_france": "sia_france",
    "airac.faa.arcgis": "faa.arcgis",
    "airac.faa.nasr": "faa.nasr",
    "airac.faa.cifp": "faa.cifp",
    "airac.aiploader": "aiploader",
    "airac.xplane": "xplane",
}

_CYCLE = re.compile(r"AIRAC[ _]?(\d{4})(?!\d)", re.IGNORECASE)
#: Otherwise, a folder ``1901`` or an archive ``xplane11_native_1901.zip``,
#: ``xplane12-native-2613-r1.zip`` (with the revision of the cycle)
_BARE_CYCLE = re.compile(
    r"^(\d{4})$|[_-](\d{4})(?:[_-]r\d+)?\.zip$", re.IGNORECASE
)


@dataclass
class AiracCycles:
    """Where the cycles of a provider are."""

    root: None | Path = None
    cycles: dict[str, Path] = field(default_factory=dict)
    #: all the folders of ``root`` (one per line), the first one in ``root``
    roots: list[Path] = field(default_factory=list)

    def all(self) -> dict[str, Path]:
        """Every cycle available: in ``root``, then given one by one."""
        found: dict[str, Path] = {}
        if self.root is not None and self.root.is_dir():
            for child in sorted(self.root.iterdir()):
                if (cycle := cycle_of(child)) is not None:
                    found[cycle] = child  # sorted: the latest version wins
        return {**found, **self.cycles}


def cycle_of(path: str | Path) -> None | str:
    """The AIRAC cycle in a file or folder name, if any."""
    name = Path(path).name
    if (m := _CYCLE.search(name)) is not None:
        return m.group(1)
    if (m := _BARE_CYCLE.search(name)) is not None:
        return m.group(1) or m.group(2)
    return None


def wanted_cycle(airac: None | str, when: None | pd.Timestamp) -> None | str:
    """The cycle asked for: ``airac``, or the one in effect at ``when``."""
    if airac is not None or when is None:
        return airac
    from thrust.airac import airac_code_from_date

    return airac_code_from_date(when.strftime("%Y-%m-%d"))


def select_cycle(
    cycles: dict[str, Path], airac: None | str, when: None | pd.Timestamp
) -> tuple[str, Path, bool]:
    """The cycle to read: ``airac``, or the one in effect at ``when``, or the
    latest one; when it is missing, the latest one before it, else the
    earliest one (and False): the rule of ``thrust`` for all the
    collections of files (``airac::select``)."""
    if not cycles:
        raise FileNotFoundError("No AIRAC cycle available")
    wanted = wanted_cycle(airac, when)
    if wanted is None:
        cycle = max(cycles)  # YYCC
        return cycle, cycles[cycle], True
    if wanted in cycles:
        return wanted, cycles[wanted], True

    from thrust.airac import effective_date_from_airac_code

    target = effective_date_from_airac_code(wanted)  # YYYY-MM-DD
    ordered = sorted(cycles, key=effective_date_from_airac_code)
    before = [c for c in ordered if effective_date_from_airac_code(c) <= target]
    cycle = before[-1] if before else ordered[0]
    return cycle, cycles[cycle], False


def read_config(config: configparser.ConfigParser) -> dict[str, AiracCycles]:
    """The AIRAC data of each provider listed in the configuration."""
    result: dict[str, AiracCycles] = {}
    for section in config.sections():
        name = section.strip("[] ").lower()
        provider = SECTIONS.get(name)
        if provider is None:
            continue
        entry = result.setdefault(provider, AiracCycles())
        for key, value in config[section].items():
            if key in config.defaults():
                continue
            if key == "root":
                entry.roots = [
                    Path(line.strip()).expanduser()
                    for line in value.splitlines()
                    if line.strip()
                ]
                entry.root = entry.roots[0] if entry.roots else None
                continue
            path = Path(value).expanduser()
            if re.fullmatch(r"\d{4}", key):
                entry.cycles[key] = path
    return result
