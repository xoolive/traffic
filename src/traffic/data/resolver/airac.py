"""AIRAC data of each provider, as listed in the configuration file.

One section per provider, under ``airac``: the folder of all the cycles
(``root``), and/or the path of each cycle (``2612 = ...``)::

    [airac.eurocontrol.aixm]
    root = ~/Documents/data/airac/eurocontrol_aixm/
    2612 = ~/elsewhere/AIRAC_2612

    [airac.eurocontrol.ddr]
    2111 = ~/Documents/data/airac/eurocontrol_ddr/ENV_PostOPS_AIRAC_2111.zip

    [airac.eaipchina]
    root = ~/Documents/data/airac/eaipchina/

    [airac.faa.nasr]
    root = ~/.cache/traffic/nasr/  # 28DaySubscription_Effective_*.zip

    [airac.aiploader]
    root = ~/Documents/data/airac/aiploader/  # <country>/<date>.tar.zst

In a ``root`` folder, the cycle of each file or folder is read in its name
(``AIRAC_2612``, ``AIRAC 1903``, ``_AIRAC2612_``). A cycle given by its own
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
    "airac.eaipchina": "eaipchina",
    "airac.faa.nasr": "faa.nasr",
    "airac.aiploader": "aiploader",
}

_CYCLE = re.compile(r"AIRAC[ _]?(\d{4})(?!\d)", re.IGNORECASE)


@dataclass
class AiracCycles:
    """Where the cycles of a provider are."""

    root: None | Path = None
    cycles: dict[str, Path] = field(default_factory=dict)

    def all(self) -> dict[str, Path]:
        """Every cycle available: in ``root``, then given one by one."""
        found: dict[str, Path] = {}
        if self.root is not None and self.root.is_dir():
            for child in sorted(self.root.iterdir()):
                if (m := _CYCLE.search(child.name)) is not None:
                    found[m.group(1)] = child  # sorted: the latest version wins
        return {**found, **self.cycles}


def cycle_of(path: str | Path) -> None | str:
    """The AIRAC cycle in a file or folder name, if any."""
    m = _CYCLE.search(Path(path).name)
    return m.group(1) if m else None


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
    latest one; when it is missing, the closest one (and False)."""
    if not cycles:
        raise FileNotFoundError("No AIRAC cycle available")
    wanted = wanted_cycle(airac, when)
    if wanted is None:
        cycle = max(cycles)  # YYCC
        return cycle, cycles[cycle], True
    if wanted in cycles:
        return wanted, cycles[wanted], True

    from thrust.airac import effective_date_from_airac_code

    target = pd.Timestamp(effective_date_from_airac_code(wanted))

    def gap(cycle: str) -> float:
        effective = pd.Timestamp(effective_date_from_airac_code(cycle))
        return abs((effective - target).total_seconds())

    cycle = min(cycles, key=gap)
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
            path = Path(value).expanduser()
            if key == "root":
                entry.root = path
            elif re.fullmatch(r"\d{4}", key):
                entry.cycles[key] = path
    return result
