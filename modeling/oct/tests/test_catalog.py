import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catalog import UnknownProtocol, parse_filename  # noqa: E402
from common import load_config  # noqa: E402

PR = load_config()["protocol_region"]
UID = "1.2.3.4.5"


@pytest.mark.parametrize("name,dev,proto,region,lat", [
    (f"1052_spectralis_ppol_mac_hr_oct_l_{UID}.dcm", "spectralis", "ppol_mac_hr", "macula", "l"),
    (f"1052_spectralis_onh_rc_hr_oct_r_{UID}.dcm", "spectralis", "onh_rc_hr", "onh", "r"),
    (f"1052_maestro2_3d_macula_oct_l_{UID}.dcm", "maestro2", "3d_macula", "macula", "l"),
    (f"1052_maestro2_3d_wide_oct_r_{UID}.dcm", "maestro2", "3d_wide", "wide", "r"),
    (f"1052_triton_3d_radial_oct_l_{UID}.dcm", "triton", "3d_radial", "radial", "l"),
    (f"1052_triton_macula_12x12_oct_l_{UID}.dcm", "triton", "macula_12x12", "macula", "l"),
    (f"1052_cirrus_mac_oct_oct_l_{UID}.dcm", "cirrus", "mac_oct", "macula", "l"),
    (f"1052_cirrus_disc_oct_oct_r_{UID}.dcm", "cirrus", "disc_oct", "onh", "r"),
    (f"1052_cirrus_macula_6x6_octa_oct_l_{UID}.dcm", "cirrus", "macula_6x6_octa", "macula", "l"),
    (f"1052_cirrus_disc_6x6_octa_oct_r_{UID}.dcm", "cirrus", "disc_6x6_octa", "onh", "r"),
])
def test_parse_real_patterns(name, dev, proto, region, lat):
    p = parse_filename(name, PR)
    assert (p["pid"], p["device_token"], p["protocol"], p["region"], p["laterality"]) == ("1052", dev, proto, region, lat)


def test_unknown_protocol_fails():
    with pytest.raises(UnknownProtocol):
        parse_filename(f"1052_cirrus_weird_scan_oct_l_{UID}.dcm", PR)
