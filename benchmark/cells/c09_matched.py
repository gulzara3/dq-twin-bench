#@title 9 · Experiment B: value faults compared at equal disturbance size
# Gaussian noise, heavy-tailed noise, bias and drift are scaled to the same RMS over the window and applied
# to the same number of channels (one channel, about a fifth of the channels, all channels). Bias and drift
# are run in three directions: towards the degradation trend of each channel, away from it, and mixed.
n = run_all('matched', 'clean', CFG['train_seeds'])
log('Experiment B finished,', n, 'new evaluations')
