import sys, pandas as pd
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
d = pd.read_csv(sys.argv[1])
d['auc_'] = d['auc'].fillna(d[['auc_up', 'auc_dn']].mean(axis=1)) if 'auc_up' in d else d['auc']
d['mcc_'] = d['mcc'].fillna(d[['mcc_up', 'mcc_dn']].mean(axis=1)) if 'mcc_up' in d else d['mcc']
c = ['H', 'label', 'feat', 'model', 'rule', 'auc_', 'mcc_', 'trades', 'hit', 'npt_barrier_f1.5_s0', 'net_barrier_f1.5_s0', 'net_ci', 'net_time_f1.5_s0', 'net_barrier_f1.5_s1']
b = d[d.label == 'bench'][['H', 'model', 'trades', 'npt_barrier_f1.5_s0', 'net_barrier_f1.5_s0', 'net_time_f1.5_s0']]
print('BENCHMARKS'); print(b.round(2).to_string(index=False))
m = d[d.label != 'bench']
print('\nPOSITIVE (barrier, fee only):', (m['net_barrier_f1.5_s0'] > 0).sum(), '/', len(m), ' | time-exit positive:', (m['net_time_f1.5_s0'] > 0).sum(), ' | positive with 1 tick slip:', (m['net_barrier_f1.5_s1'] > 0).sum())
print('\nTOP 8 by barrier net'); print(m.sort_values('net_barrier_f1.5_s0', ascending=False)[c].head(8).round(3).to_string(index=False))
