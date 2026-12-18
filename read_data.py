# -*- coding: utf-8 -*-
"""Leitor da base WQ, lagos do Amazonas, PANGAEA 974320.

Alvo Chl a [µg/l]. Entradas mantidas por decisão de Leo em
17/12/2026: Altitude, Season, Temp, pH, Depth water, EC,
Turbidity, O2 sat, O2, pH em mV e Ubat.

Esquema de validação pelo parâmetro scheme:
- area: teste em uma área inteira, heldout Site_1 a Site_4,
  padrão. Mede lago novo.
- season: teste em uma estação, heldout dry ou wet.
- temporal: treino 2021 e 2022, teste 2023.
- group_date: sorteio com datas inteiras de um lado só.
- random: sorteio embaralhado, benchmark, erro otimista.

Retorna dicionário com X_train, y_train, X_test, y_test,
feature_names, target_names, scheme e heldout.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pylab as pl
from sklearn.model_selection import GroupShuffleSplit, train_test_split
np.bool = np.bool_
import platform

if platform.system() == 'Windows':
    pass
else:
    pl.rc('font', family='serif', serif='Times')
    pl.rc('text', usetex=True)

from sklearn.preprocessing import LabelEncoder

dataset = 'WQ'
target_column = 'Chl a [µg/l]'
test_size = .8
seed = 1
plot = True


def read_data_wq(target='Removal efficiency %', dataset=None,
                 test_size=None, seed=None, type_dataset='original',
                 plot=False, scheme='area', heldout=None):
    fn = './data/RoBiMoTrop_hydrographical-profiles.csv'
    data = pd.read_csv(fn, header=41, sep='\t')
    target_column = 'Chl a [µg/l]'
    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' not found in the dataset.")

    # colunas de desenho guardadas antes do corte de entradas
    desenho = data[['Area', 'Season', 'Date/Time']].copy()
    desenho['Date/Time'] = pd.to_datetime(desenho['Date/Time'])

    label_encoders = {}
    for col in data.select_dtypes(include=['object', 'category']).columns:
        if col != target_column:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))
            label_encoders[col] = le

    data = data.dropna(subset=[target_column])
    desenho = desenho.loc[data.index]

    cols = ['Altitude [m]', 'Season', 'Temp [°C]', 'pH',
            'Depth water [m]', 'EC [µS/cm]', 'Turbidity [FNU]',
            'O2 sat [%]', 'O2 [mg/l]', 'Chl a [µg/l]',
            'pH ([mV])', 'Ubat [V]']
    if type_dataset == 'expanded':
        cols = [c for c in data.columns if c != 'Event']

    data = data[cols]
    X = data.drop(columns=[target_column])
    y = data[target_column]

    X.columns = ['$x_{' + str(i + 1) + '}$' for i in range(X.shape[1])]
    if type_dataset == 'expanded':
        X.columns = ['$x_{' + str(i + 0) + '}$' for i in range(X.shape[1])]

    X = pd.get_dummies(X, drop_first=True)
    variable_names = feature_names = X.columns.tolist()
    target_names = ['$y$']
    X[target_names[0]] = y.values
    X['__area'] = desenho['Area'].values
    X['__season'] = desenho['Season'].values
    X['__date'] = desenho['Date/Time'].values
    X.dropna(inplace=True)

    if scheme == 'area':
        grupo = heldout or 'Site_1'
        teste_mask = X['__area'] == grupo
    elif scheme == 'season':
        grupo = heldout or 'wet'
        teste_mask = X['__season'] == grupo
    elif scheme == 'temporal':
        grupo = '2023'
        teste_mask = pd.to_datetime(X['__date']).dt.year == 2023
    elif scheme in ('group_date', 'random'):
        grupo = scheme
        teste_mask = None
    else:
        raise ValueError(f"scheme desconhecido: {scheme}. "
                         "Use area, season, temporal, group_date ou random.")

    if test_size == 0 or test_size is None and scheme in ('group_date', 'random'):
        X_train = X[variable_names].values
        y_train = X[target_names].values.ravel()
        X_test = pd.DataFrame([[], ]).values
        y_test = pd.DataFrame([[], ]).values.ravel()
    elif scheme in ('area', 'season', 'temporal'):
        X_train = X.loc[~teste_mask, variable_names].values
        y_train = X.loc[~teste_mask, target_names].values.ravel()
        X_test = X.loc[teste_mask, variable_names].values
        y_test = X.loc[teste_mask, target_names].values.ravel()
    elif scheme == 'group_date':
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=test_size or 0.2, random_state=seed)
        idx_train, idx_test = next(splitter.split(
            X[variable_names], X[target_names],
            groups=pd.to_datetime(X['__date']).dt.date))
        X_train = X[variable_names].values[idx_train]
        y_train = X[target_names].values.ravel()[idx_train]
        X_test = X[variable_names].values[idx_test]
        y_test = X[target_names].values.ravel()[idx_test]
    else:  # random
        X_train, X_test, y_train, y_test = train_test_split(
            X[variable_names].values, X[target_names].values,
            test_size=test_size, shuffle=True, random_state=seed)
        y_train, y_test = y_train.ravel(), y_test.ravel()

    df = X[variable_names + target_names].copy()

    if plot:
        pl.figure(figsize=(5, 4))
        corr = df.corr().round(2)
        mask = np.triu(np.ones_like(corr, dtype=np.bool_))
        heatmap = sns.heatmap(corr, mask=mask, vmin=-1, vmax=1,
                              annot=True, cmap='BrBG')
        heatmap.set_title('WQ: Correlation Heatmap ',
                          fontdict={'fontsize': 12}, pad=12)
        pl.savefig('WQ_heatmap_correlation.png',
                   bbox_inches='tight', dpi=300)
        pl.show()

    n_samples, n_features = X_train.shape
    df_train = pd.DataFrame(X_train, columns=variable_names)
    df_train[target_names] = y_train.reshape(-1, 1)
    stat_train = df_train.describe().T
    try:
        stat_train.to_latex(buf='wq_train.tex', float_format="%.2f",
                            index=True,
                            caption='Basic statistics for dataset WQ.')
    except ImportError:
        print('jinja2 ausente, tabela LaTeX pulada')

    task = 'regression'
    regression_data = {
        'task': task,
        'name': 'WQ',
        'feature_names': np.array(variable_names),
        'target_names': target_names,
        'n_samples': n_samples,
        'n_features': n_features,
        'X_train': X_train,
        'y_train': y_train.reshape(1, -1),
        'X_test': X_test,
        'y_test': y_test.reshape(1, -1),
        'targets': target_names,
        'predicted_labels': None,
        'descriptions': 'None',
        'reference': "https://doi.org/10.1594/PANGAEA.974320",
        'items': None,
        'normalize': None,
        'scheme': scheme,
        'heldout': grupo,
    }
    return regression_data
