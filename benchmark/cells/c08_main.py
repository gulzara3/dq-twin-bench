#@title 8 · Experiment A: main sweep (12 faults x 5 severities x 10 realisations, every model)
n = run_all('main', 'clean', CFG['train_seeds'])
log('Experiment A finished,', n, 'new evaluations')
