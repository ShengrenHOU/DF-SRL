import pandapower as pp
import pandas as pd

_BUS_GEODATA = {
    "x": {
        0: 0.2,
        1: 0.2,
        2: -1.4583333333,
        3: -1.4583333333,
        4: -1.4583333333,
        5: -1.9583333333,
        6: -2.7083333333,
        7: -2.7083333333,
        8: -3.2083333333,
        9: -3.2083333333,
        10: -3.2083333333,
        11: -3.7083333333,
        12: -0.9583333333,
        13: -1.2083333333,
        14: -1.2083333333,
        15: -1.2083333333,
        16: -1.2083333333,
        17: -2.2083333333,
        18: -2.7083333333,
        19: -3.7083333333,
    },
    "y": {
        0: 1.0,
        1: 1.0,
        2: 2.0,
        3: 3.0,
        4: 4.0,
        5: 5.0,
        6: 6.0,
        7: 7.0,
        8: 8.0,
        9: 9.0,
        10: 10.0,
        11: 11.0,
        12: 5.0,
        13: 6.0,
        14: 7.0,
        15: 8.0,
        16: 9.0,
        17: 8.0,
        18: 11.0,
        19: 12.0,
    },
}


def create_cigre_lv_resident():
    """Create the CIGRE LV residential benchmark feeder in pandapower format.

    Reference: CIGRE Task Force C6.04.02, "Benchmark Systems for Network
    Integration of Renewable and Distributed Energy Resources", 2014.
    """
    net_cigre_lv = pp.create_empty_network()

    # Standard line types
    std_types = {
        "UG1": {"c_nf_per_km": 0.0, "r_ohm_per_km": 0.162, "x_ohm_per_km": 0.0832, "max_i_ka": 1.0, "type": "cs"},
        "UG3": {"c_nf_per_km": 0.0, "r_ohm_per_km": 0.822, "x_ohm_per_km": 0.0847, "max_i_ka": 1.0, "type": "cs"},
        "OH1": {"c_nf_per_km": 0.0, "r_ohm_per_km": 0.4917, "x_ohm_per_km": 0.2847, "max_i_ka": 1.0, "type": "ol"},
        "OH2": {"c_nf_per_km": 0.0, "r_ohm_per_km": 1.3207, "x_ohm_per_km": 0.321, "max_i_ka": 1.0, "type": "ol"},
        "OH3": {"c_nf_per_km": 0.0, "r_ohm_per_km": 2.0167, "x_ohm_per_km": 0.3343, "max_i_ka": 1.0, "type": "ol"},
    }
    for type_name, line_data in std_types.items():
        pp.create_std_type(net_cigre_lv, line_data, name=type_name, element="line")

    # Buses
    bus0 = pp.create_bus(net_cigre_lv, name="Bus 0", vn_kv=20.0, type="b", zone="CIGRE_LV")
    bus_r0 = pp.create_bus(net_cigre_lv, name="Bus R0", vn_kv=20.0, type="b", zone="CIGRE_LV")
    bus_r1 = pp.create_bus(net_cigre_lv, name="Bus R1", vn_kv=0.4, type="b", zone="CIGRE_LV")
    lv_buses = [bus_r1]
    for idx in range(2, 19):
        lv_buses.append(pp.create_bus(net_cigre_lv, name=f"Bus R{idx}", vn_kv=0.4, type="m", zone="CIGRE_LV"))

    # Lines (1-based indexing matching R1..R18)
    line_specs = [
        (1, 2, 0.035, "UG1"),
        (2, 3, 0.035, "UG1"),
        (3, 4, 0.035, "UG1"),
        (4, 5, 0.035, "UG1"),
        (5, 6, 0.035, "UG1"),
        (6, 7, 0.035, "UG1"),
        (7, 8, 0.035, "UG1"),
        (8, 9, 0.035, "UG1"),
        (9, 10, 0.035, "UG1"),
        (3, 11, 0.030, "UG3"),
        (4, 12, 0.035, "UG3"),
        (12, 13, 0.035, "UG3"),
        (13, 14, 0.035, "UG3"),
        (14, 15, 0.030, "UG3"),
        (6, 16, 0.030, "UG3"),
        (9, 17, 0.030, "UG3"),
        (10, 18, 0.030, "UG3"),
    ]
    for from_idx, to_idx, length_km, std_type in line_specs:
        pp.create_line(
            net_cigre_lv,
            lv_buses[from_idx - 1],
            lv_buses[to_idx - 1],
            length_km=length_km,
            std_type=std_type,
            name=f"Line R{from_idx}-R{to_idx}",
        )

    # Transformer
    pp.create_transformer_from_parameters(
        net_cigre_lv,
        bus_r0,
        bus_r1,
        sn_mva=0.5,
        vn_hv_kv=20.0,
        vn_lv_kv=0.4,
        vkr_percent=1.0,
        vk_percent=4.123106,
        pfe_kw=0.0,
        i0_percent=0.0,
        shift_degree=30.0,
        tap_neutral=0,
        tap_max=5,
        tap_min=-5,
        tap_step_percent=1.0,
        tap_pos=0,
        name="Trafo R0-R1",
    )

    # External grid
    pp.create_ext_grid(
        net_cigre_lv,
        bus0,
        vm_pu=1.0,
        va_degree=0.0,
        s_sc_max_mva=100.0,
        s_sc_min_mva=100.0,
        rx_max=1.0,
        rx_min=1.0,
    )

    # Loads (one per LV residential node R1..R18)
    for idx, bus in enumerate(lv_buses, start=1):
        pp.create_load(net_cigre_lv, bus, p_mw=0.02, q_mvar=0.00019, name=f"Load R{idx}")

    # Bus-bus circuit breaker switch
    pp.create_switch(net_cigre_lv, bus0, bus_r0, et="b", closed=True, type="CB", name="S1")

    # Bus coordinates (optional attribute in pandapower >=3; preserve for plotting)
    bus_geodata = pd.DataFrame(_BUS_GEODATA)
    net_cigre_lv.bus_geodata = bus_geodata.loc[net_cigre_lv.bus.index]
    return net_cigre_lv


if __name__ == "__main__":
    net = create_cigre_lv_resident()
    print(net)
    pp.runpp(net)
    print("Converged:", net.converged, "Min/Max Vm (p.u.):", net.res_bus.vm_pu.min(), net.res_bus.vm_pu.max())
