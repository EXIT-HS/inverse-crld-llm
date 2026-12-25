"""Writes one source-data CSV per figure panel (the values plotted) from the postprocess outputs.
Usage: python source_data.py PP_DIR RES_DIR OUT_DIR"""
import sys, os, json
import numpy as np, pandas as pd
import inv3 as ic

PP, RES, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
L = pd.read_csv(os.path.join(PP, 'decisions_long.csv'))
S = pd.read_csv(os.path.join(PP, 'sessions_observed.csv'))
T = pd.read_csv(os.path.join(PP, 'model_comparison.csv'))
CLP = pd.read_csv(os.path.join(PP, 'closed_loop.csv'))
w = lambda df, name: df.to_csv(os.path.join(OUT, name), index=False)

# Fig 1c
w(pd.concat([part.groupby(['m', 'block', 'pre', 'delta']).coop.mean().reset_index()
             for part in (S[S.block != 'A'], S[S.block == 'A'])]), 'Fig1c_mean_stated_by_condition.csv')
# Model comparison (Fig 3)
w(T[['m', 'cls', 'cv', 'two', 'four', 'four_Np2', 'B', 'E', 'F', 'C', 'D', 'aic', 'bic']], 'Fig3abc_loglik_per_decision.csv')
w(pd.read_csv(os.path.join(PP, 'recovery_aic.csv')), 'Fig3d_model_recovery_AIC.csv')
# Model-free signatures (Fig 2)
w(pd.read_csv(os.path.join(PP, 'hx2_first.csv')), 'Fig2a_first_decision_2x2.csv')
H = pd.read_csv(os.path.join(PP, 'probe.csv'))
w(H.groupby(['m', 'N', 'delta']).y.mean().reset_index(), 'Fig2b_probe_by_model.csv')
w(L[L['first'] == True].groupby(['m', 'block']).y.mean().reset_index(), 'Fig2c_first_decision_by_block.csv')
q = L[(L['first'] == False) & (L.state == 'H') & L.block.isin(['E', 'C', 'D'])].copy(); q['o_prev'] = q.o_prev.round(3)
w(q.groupby(['m', 'block', 'o_prev']).y.mean().reset_index(), 'Fig2d_response_to_fraction_of_others.csv')
w(pd.read_csv(os.path.join(PP, 'validity.csv')), 'Fig2e_validity_contexts.csv')
w(S[S.block == 'B'].groupby(['m', 'pre', 'delta']).coop.mean().reset_index(), 'Fig2f_selfplay_by_horizon.csv')
# Fig 4 and ED Fig 4
w(CLP, 'Fig4_EDFig4_closed_loop_sessions.csv')
# Fig 5
GS = json.load(open(os.path.join(RES, 'gsize.json')))
rows = [dict(model=g['model'], block=b, Np=x, ll=y) for g in GS for b in ('C', 'D') for x, y in zip(g['grid'], g['profile'][b])]
profiles = pd.DataFrame(rows)
profiles['relative_ll'] = profiles.ll - profiles.groupby(['model', 'block']).ll.transform('max')
w(profiles, 'Fig5a_Np_profiles.csv')
w(pd.read_csv(os.path.join(PP, 'falsify.csv')), 'Fig5b_falsification_Np.csv')
w(pd.read_csv(os.path.join(PP, 'groupsize.csv')), 'Fig5b_language_model_Np.csv')
# Fig 5c (same class order as the graph)
four = CLP[(CLP.N == 4) & CLP.cls.isin(['TD', 'BL', 'BLN2', 'SB', 'RE'])]
w(four.groupby(['m', 'cls'])[['pred', 'obs']].mean().reset_index(), 'Fig5c_four_player_means.csv')
# ED Fig 2
P = pd.read_csv(os.path.join(PP, 'predictions.csv'))
P['bin'] = np.clip(np.digitize(P.pred, np.linspace(0, 1, 11)[1:-1]), 0, 9)
P['panel'] = P.block.map(dict(A='a', B='b', E='b', F='b', C='c', D='c'))
bins = P.groupby(['panel', 'cls', 'bin']).agg(pred=('pred', 'mean'), obs=('obs', 'mean'), n=('obs', 'size')).reset_index()
bins['plotted'] = bins.n >= 20
w(bins, 'EDFig2_calibration_bins.csv')
# ED Fig 1
with open(os.path.join(RES, 'recov.json')) as fh:
    recovery = json.load(fh)
rows = []
for row in recovery:
    c = row['gen']
    if c not in ('SB', 'BL'):
        continue
    true = ic.split_u(c, row['u_true'])[0]
    fitted = ic.split_u(c, row['fits'][c]['u'])[0]
    for param in ic.PNAMES[c]:
        rows.append(dict(model=row['model'], cls=c, replicate=row['rep'], parameter=param,
                         generating=true[param], recovered=fitted[param]))
w(pd.DataFrame(rows), 'EDFig1a_parameter_recovery.csv')
w(pd.read_csv(os.path.join(PP, 'recovery_bic.csv')), 'EDFig1b_model_recovery_BIC.csv')
# ED Fig 3
PHS = json.load(open(os.path.join(RES, 'phase.json'))) + json.load(open(os.path.join(RES, 'phase2.json')))
w(pd.DataFrame([dict(model=r['model'], cls=r['cls'], N=r['N'], Np=r['Np'], delta=x['delta'], xH_from_low=x['lo'][0], xD_from_low=x['lo'][1],
                     xH_from_high=x['hi'][0], xD_from_high=x['hi'][1]) for r in PHS for x in r['rows']]), 'EDFig3_rest_points.csv')
print('source data written', len(os.listdir(OUT)))
