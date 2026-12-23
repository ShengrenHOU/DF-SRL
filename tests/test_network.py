import pandapower as pp

from network import create_cigre_lv_resident


def test_create_cigre_lv_resident_runs_powerflow():
    net = create_cigre_lv_resident()
    assert len(net.bus) == 20
    assert len(net.load) == 18
    assert len(net.line) == 17
    pp.runpp(net, algorithm="nr")
    assert bool(net.converged)
    vm_pu = net.res_bus["vm_pu"].to_numpy()
    assert vm_pu.shape == (20,)
    assert (vm_pu > 0.8).all() and (vm_pu < 1.2).all()
