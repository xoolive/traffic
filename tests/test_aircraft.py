import pickle
from pathlib import Path

import pytest

import pandas as pd
from traffic.data import aircraft
from traffic.data.basic.aircraft import Aircraft


def test_getter() -> None:
    a = aircraft["PH-BHA"]
    assert a is not None
    a_dict = aircraft.get("PH-BHA")
    assert a_dict is not None
    assert a_dict["icao24"] == "4851ad"
    assert a_dict["typecode"] == "B789"

    a = aircraft["39b415"]
    assert a is not None
    a_dict = aircraft.get("39b415")
    assert a_dict is not None
    assert a_dict["registration"] == "F-HNAV"
    assert a_dict["typecode"] == "BE20"


@pytest.mark.skipif(aircraft.data is not None, reason="OpenSky database")
def test_opensky_dl() -> None:
    aircraft.download_opensky()
    assert aircraft.data is not None


def test_operator() -> None:
    df = aircraft.operator("British Antarctic Survey")
    assert df is not None
    assert df.data.registration.str.startswith("VP-F").all()


def test_stats() -> None:
    df = aircraft.stats("Lufthansa")
    assert df is not None
    assert df.shape[0] > 0
    assert df.icao24.sum() > 200


def test_query() -> None:
    # KLM only appears in the operatoricao and owner columns
    df = aircraft.query(operator="KLM", model="b789")
    assert df is not None
    assert (df.data.typecode == "B789").all()
    assert df.data.registration.str.startswith("PH-").all()

    # a criterion matching no aircraft gives no result
    assert aircraft.query(operator="No such operator", model="b789") is None


def test_country() -> None:
    reg = "9T-ABC"
    act = {
        "icao24": ["000001"],
        "registration": [reg],
    }
    a = Aircraft(pd.DataFrame(act)).get(reg)
    assert a is not None
    assert a["country"] == "Democratic Republic of the Congo"


def test_pickling() -> None:
    original = aircraft["PH-BHA"]
    p = pickle.dumps(original)
    restored = pickle.loads(p)
    assert restored is not None


def test_aircraft_types() -> None:
    from traffic.data.basic.aircraft import aircraft_types

    table = aircraft_types()
    assert table.typecode.is_unique
    a320 = table.query('typecode == "A320"').iloc[0]
    assert (a320.type_description, a320.category) == ("L2J", "landplane")
    assert (a320.engine_count, a320.engine_type) == ("2", "jet")
    ec35 = table.query('typecode == "EC35"').iloc[0]
    assert (ec35.category, ec35.engine_type) == ("helicopter", "turboprop")
    # gliders, microlights, airships and unknown types have no description
    assert not {"GLID", "ULAC", "SHIP", "ZZZZ"} & set(table.typecode)


def test_aircraft_types_generate() -> None:
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts" / "aircraft_types.py"
    spec = importlib.util.spec_from_file_location("aircraft_types", path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    opensky_db = pd.DataFrame(
        {
            "typecode": ["A320", "A320", "A320", "EC35", "", "G650"],
            # typing errors happen: the most frequent description is kept
            "icaoaircrafttype": ["L2J", "L2J", "L2T", "H2T", "L1P", "GLF6"],
        }
    )
    table = script.generate(opensky_db)
    assert table.to_dict("list") == {
        "typecode": ["A320", "EC35"],
        "type_description": ["L2J", "H2T"],
    }

    # GLID is any glider, not a type: one of them must not describe them all
    opensky_db = pd.DataFrame(
        {
            "typecode": ["A320", "GLID", "GLID", "GLID"],
            "icaoaircrafttype": ["L2J", "", "", "L1P"],
        }
    )
    assert script.generate(opensky_db).typecode.to_list() == ["A320"]


def test_enrich_type_custom_database() -> None:
    # any database with a typecode column, unknown types get empty values
    custom = Aircraft(
        pd.DataFrame(
            {
                "icao24": ["4009f9", "3c6444", "abcdef"],
                "registration": ["G-TEST", "D-HXXX", "N0000"],
                "typecode": ["B733", "EC35", "XXXX"],
            }
        )
    )
    data = custom.enrich_type().data
    assert len(data) == 3
    assert data.category.tolist()[:2] == ["landplane", "helicopter"]
    assert data.category.isna().tolist() == [False, False, True]


def test_merge_aircraft(tmp_path: Path) -> None:
    """For each field, the first database which knows it wins."""
    import sqlite3

    from traffic.data.basic.aircraft import (
        merge_aircraft,
        read_aircraft_file,
        read_basestation,
    )

    sqb = tmp_path / "basestation.sqb"
    with sqlite3.connect(sqb) as connection:
        connection.execute(
            "CREATE TABLE Aircraft (ModeS, Registration, ICAOTypeCode, Type, "
            "Manufacturer, RegisteredOwners, OperatorFlagCode, SerialNo, "
            "YearBuilt)"
        )
        connection.execute(
            "INSERT INTO Aircraft VALUES ('3991EA', 'F-HEPK', 'a320', "
            "'A320 214SL', 'Airbus', 'Air France', 'AFR', '', '')"
        )
    basestation = read_basestation(sqb)
    assert basestation.icao24.tolist() == ["3991ea"]
    assert basestation.typecode.tolist() == ["A320"]

    table = tmp_path / "mine.csv"
    table.write_text("icao,regid\n3991EA,F-TEST\n4ca7b5,\n")
    mine = read_aircraft_file(
        table, {"icao": "icao24", "regid": "registration"}
    )
    opensky = pd.DataFrame(
        dict(
            icao24=["3991ea", "4ca7b5"],
            registration=["F-HEPK", "EI-EFZ"],
            typecode=["A320", "B738"],
            operator=["", "Ryanair"],
        )
    )
    merged = merge_aircraft([mine, basestation, opensky]).set_index("icao24")
    assert merged.loc["3991ea", "registration"] == "F-TEST"
    assert merged.loc["3991ea", "model"] == "A320 214SL"
    assert merged.loc["3991ea", "operator"] == ""
    assert merged.loc["4ca7b5", "registration"] == "EI-EFZ"
    assert merged.loc["4ca7b5", "operator"] == "Ryanair"
