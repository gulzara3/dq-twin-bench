#@title 10 · Experiment C: models trained and calibrated on noisy records
# For each noise level the models are retrained and recalibrated on noisy data, the reference is the test
# set with the same noise, and the twelve faults are injected on top of it.
for s in CFG['base_noise']:
    scen = f'noise{s:.2f}'
    train_all(scen, CFG['scenario_seeds'])
    n = run_all('main', scen, CFG['scenario_seeds'])
    log(f'Experiment C, {scen}: finished,', n, 'new evaluations')
