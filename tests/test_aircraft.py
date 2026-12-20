import pickle

import pytest

import pandas as pd
from traffic.data import aircraft
from traffic.data.basic.aircraft import Aircraft, add_type_description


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


def test_type_description() -> None:
    data = pd.DataFrame(
        {
            "typecode": ["A320", "EC35", "DHC2", "UNKN", "G650"],
            # the last value is a typecode in the wrong column: it happens
            "icaoaircrafttype": ["L2J", "H2T", "A1P", "", "GLF6"],
        }
    )
    df = add_type_description(data)

    assert df.description.to_list() == ["L2J", "H2T", "A1P", "", ""]
    assert df.aircraft_description.to_list() == [
        "LandPlane",
        "Helicopter",
        "Amphibian",
        "",
        "",
    ]
    assert df.engine_type.to_list() == [
        "Jet",
        "Turboprop/Turboshaft",
        "Piston",
        "",
        "",
    ]
    assert df.engine_count.to_list() == ["2", "2", "1", "", ""]
    # the original data is left untouched
    assert list(data.columns) == ["typecode", "icaoaircrafttype"]


def test_query_type_description() -> None:
    # a criterion of #176: only keep helicopters
    df = aircraft.query("aircraft_description == 'Helicopter'")
    assert df is not None
    typecodes = set(df.data.typecode)
    assert "EC35" in typecodes
    assert "A320" not in typecodes
