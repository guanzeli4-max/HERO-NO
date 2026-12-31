from hero_no.d2.dgm1d import drop_dgm, drop_isobaric


def test_large_pores_recover_isobaric():
    rel = []
    for d in (1e-3, 1e-2):
        a = drop_isobaric(0.02, 0.5e-3, 0.1, d, 1073.0)
        b, _ = drop_dgm(0.02, 0.5e-3, 0.1, d, 1073.0, 0.9)
        rel.append(abs(b - a) / a)
    assert rel[1] < 1e-3
    assert rel[1] < rel[0] / 5        # difference vanishes as Knudsen effects vanish


def test_pressure_rises_toward_reaction_zone():
    drop, dp = drop_dgm(0.03, 0.5e-3, 0.05, 0.5e-6, 1073.0, 0.7)
    assert drop > 0 and dp > 0
