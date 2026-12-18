#!/usr/bin/python
# -*- coding: utf-8 -*-
# pip install --break-system-packages --user

uncertainty_calculation=False

# https://acsess.onlinelibrary.wiley.com/doi/10.2136/vzj2018.07.0141
import numpy as np
import matplotlib
import pandas as pd
import math 
import matplotlib.pyplot as pl
import scipy as sp
import glob
import seaborn as sns
import re
import os, sys
import itertools
import hydroeval as he
from scipy import stats
import pickle
from permetrics.regression import RegressionMetric
import platform
from sklearn.metrics import  r2_score, mean_squared_error, mean_absolute_error

#from util.metrics import rrmse, agreementindex,  lognashsutcliffe,  nashsutcliffe

import skill_metrics as sm

#%%-----------------------------------------------------------------------------
pd.options.display.float_format = '{:.3f}'.format
palette_color="crest_r"

def fmt(x,fm='%1.3f'): 
    if (type(x) == str or type(x) == tuple or type(x) == list):
        return str(x)
    elif (abs(x)>0.001 and abs(x)<1e0):
        return fm % x   
    else:
        return fm % x #return '%1.3f' % x
  
    
def fstat(x):
  #m,s= '{:1.4g}'.format(np.mean(x)), '{:1.4g}'.format(np.std(x))
  #m,s, md= fmt(np.mean(x)), fmt(np.std(x)), fmt(np.median(x)) 
  m,s, md= np.mean(x), np.std(x), np.median(x) 
  #text=str(m)+'$\pm$'+str(s)
  s = '--' if s<1e-8 else s
  text=fmt(m)+' ('+fmt(s)+')'#+' ['+str(md)+']'
  return text



if platform.system()== 'Windows':
    pass
else:
    pl.rc('font', family='serif',  serif='Times')
    pl.rc('text', usetex=True)
    

# http://www.jesshamrick.com/2016/04/13/reproducible-plots/
def set_style():
    # This sets reasonable defaults for size for
    # a figure that will go in a paper
    sns.set_context("paper")
    #pl.style.use(['seaborn-white', 'seaborn-paper'])
    #matplotlib.rc("font", family="Times New Roman")
    #(_palette("Greys", 1, 0.99, )
    #sns.set_palette("Oranges_r", 1, 0.99, )
    sns.set_palette(palette_color, )
    sns.set_context("paper", font_scale=1.8, 
        rc={"font.size":16,"axes.titlesize":16,"axes.labelsize":16,
            'xtick.labelsize':16,'ytick.labelsize':16,
            'font.family':"Times New Roman", }
        ) 
    # Set the font to be serif, rather than sans
    #sns.set(font='serif', font_scale=1.4,)
    
    # Make the background white, and specify the
    # specific font family
    sns.set_style(style="white", rc={
        #"font.family": "serif",
        "font.serif": ["Times", "Palatino", "serif"]
    })
    
    #os.system('rm -rf ~/.cache/matplotlib/tex.cache/')
    #pl.rc('font',**{'family':'sans-serif','sans-serif':['Helvetica']})
    
    if platform.system()== 'Windows':
        pass
    else:
        pl.rc('font', family='serif',  serif='Times')
        pl.rc('text', usetex=True)
    
#%%-----------------------------------------------------------------------------
basename=BASENAME='sc_'

tex_dic={
'dir'                   :['./latex_'+basename+'/'],
'anova_table'           :[],
'tukey_table'           :[],
'comp_table'            :[],
'comp_fig'              :[],
'radar_fig'             :[],
'param_fig'             :[],
'unc_table'             :[],
'unc_fig'               :[],
'err_table'             :[],
'bstmdlsct_fig'         :[],
'bstmdlvar_fig'         :[],
'actvar_fig'            :[],
'comp_table'            :[],
'var_fig'               :[],
'comp_table'            :[],
'fsen_table'            :[],
'faux_table'            :[],
"comp_metrics_fig"      :[],
'pi_fig'                :[],
}

cpt = 'Caption to be inserted.'
#%%-----------------------------------------------------------------------------
    
#set_style()
    

# from pandas.compat.pickle_compat import _class_locations_map

# _class_locations_map.update({
#     ('pandas.core.internals.managers', 'BlockManager'): ('pandas.core.internals', 'BlockManager')
# }) 

# path='./pkl_irati*'
pkl_list  = []
# for (k,p) in enumerate(glob.glob(path)):
#     pkl_list += glob.glob(p+'/'+'*.pkl')
#pkl_list   += glob.glob('./pkl_gwo_d*[1-7]*/*.pkl')

#pkl_list   += glob.glob('./pkl_pfoa*/*.pkl')
pkl_list   += glob.glob('./old_pkl_pfoa*/*.pkl')

#pkl_list   += glob.glob('./pkl_fbhp__as/*.pkl')

#
pkl_list.sort()
#
# leitura dos dados
#
A=[]
for pkl in pkl_list:
    #print(pkl)
    #df = pd.read_pickle(pkl)      ]
    with open(pkl, "rb") as f: 
        df = pickle.load(f) 

    A.append(df)
#
A = pd.concat(A, sort=False)

# import pickle5 
# with open(pkl, "rb") as fh:
#    data = pickle5.load(fh)
  
  
#%%
# remove/collect information

#A=A[A['ALGO']=='CMA-ES: Covariance Matrix Adaptation Evolutionary Strategy']
#A=A[A['RUN']<30]
#A=A[A['RUN']>0]

#%%
aux = A.iloc[0]

#%%
models_to_remove = [
                    #'ELM','ELM-FS',
                    #
                    #'MARS', 
                    #'XGB', 'XGB-FS',
                    #'GPR', 'RF', 
                    #'AB', #'GMDH',
                    #'RBFNN',  
                    #'RBFNN-FS',
                    #'MLP', 
                    #'LSSVR',
                    #'ANN',
                    #'SVR', 
                    #'EN', 'EN-FS',
                    #'GMDH',
                    #'SVR', 'KRR', 'RBN', 
                    #'GPR-FS', 'SVR-FS', 
                    #'ELM-FS',
                    #'MCN-FS', 'MCN', 'KNN', 'GMDH',                    
                    #'SVM',
                    #'SVR-L', 'LSSVR',
                    #'STR',
                    ]
#models_to_remove = []
for m in models_to_remove:
    A = A[A['EST_NAME'] != m]    


#datasets_to_remove = ['LDC case 8', 'LDC case 9',]
datasets_to_remove = []
#datasets_to_remove = ['LDC case '+str(i) for i in range(8)]
for m in datasets_to_remove:
    A = A[A['DATASET_NAME'] != m]    

# Deixar comentadas as linhas abaixo
#if A['DATASET_NAME'].unique()[0] == 'Energy Efficiency':
#    A['DATASET_NAME'] = A['OUTPUT']; A['OUTPUT']='Load'         
#A['DATASET_NAME'] = 'Irati'

#A['DATASET_NAME'] = [x.split('-')[0] for x in A['DATASET_NAME']]

#%%
#df1              = pd.read_csv('./data/data_ggbs/ggbs_train.csv', delimiter=';')
#df2              = pd.read_csv('./data/data_ggbs/ggbs_test.csv', delimiter=';')
#ref_estimator   = 'GEP2'#df['Estimator'].unique()[0]
#gep2=df2['GEP2'].values

#aux = A.iloc[0].copy()


#aux[ 'Y_TRAIN_PRED']= df1['Compression (MPa)'].values
#aux[ 'Y_TEST_PRED']= df2['GEP2'].values
#aux['EST_NAME']=ref_estimator
#aux['PARAMS']=None
#aux['EST_PARAMS']={'scaler':None}
#A = pd.concat([A,pd.DataFrame(aux).T])

#%%

    
metrics_dict={
        'R':'R',
        'R2':'R$^2$', 
        'RMSE':'RMSE',
        'MAE':'MAE',
        'MAPE':'MAPE',
        'A10':'A10',
      }
metrics = list(metrics_dict.values())
metrics_max =  ['NSE', 'VAF', 'R', 'Accuracy','R$^2$', 'KGE', 'WI', 'A10']    



steps=['TRAIN', 'TEST'] if 'Y_TEST_PRED' in A.columns else ['TRAIN']

C = []
for step in steps:
    for k in range(len(A)):
        df=A.iloc[k]
        y_true = pd.DataFrame(df['Y_'+step+'_TRUE'], columns=[df['OUTPUT']])#['0'])
        y_pred = pd.DataFrame(df['Y_'+step+'_PRED'], columns=[df['OUTPUT']])#['0'])
        #print (k, df['EST_PARAMS'])
        
        run = df['RUN']
        av = df['ACTIVE_VAR']
        ds_name = df['DATASET_NAME']
        s0 = ''.join([str(i) for i in av])
        s1 = ' '.join(['x_'+str(i) for i in av])
        s2 = '|'.join(['$x_'+str(i)+'$' for i in av])
        var_names = y_true.columns
        
        
        if len(y_true)>0:
            for v in var_names:
                y_true_, y_pred_ = y_true[v].values, y_pred[v].values
                evaluator = RegressionMetric(y_true_, y_pred_, decimal=3)
                list_metrics = list(metrics_dict.keys())
                dict_results = evaluator.get_metrics_by_list_names(list_metrics)

                dic     = {'Run':run, 'Output':v, 
                          'Active Features':s2, 'Seed':df['SEED'], 
                          'Dataset':ds_name, 'Phase':step, 'SI':None,
                          'Active Variables': ', '.join(df['ACTIVE_VAR_NAMES']),
                          #'RMSELKX':rmsekx, 'RMSELQ':rmseq, 
                          #'Scaler': df['SCALER'], 
                         'Parameters':df['EST_PARAMS'],
                          'y_true':y_true.values.ravel(), 
                          'y_pred':y_pred.values.ravel(),
                          'Optimizer':df['ALGO'].split(':')[0], #A['ALGO'].iloc[0].split(':')[0],                    
                          'Estimator':df['EST_NAME']}
                for j in dict_results:
                    dic[metrics_dict[j]]=dict_results[j]
                    
                C.append(dic)
    
#        if step=='TEST':
#            pl.plot(y_true.values,y_true.values,'r-',y_true.values, y_pred.values, 'b.', )
#            t=ds_name+' - '+df['EST_NAME']+': '+step+': '+str(fmt(r2))
#            pl.title(t)
#            pl.show()
del(A)
#%%

        
C = pd.DataFrame(C)
C = C.reindex(sorted(C.columns), axis=1)

C['Dataset'] = [i.split('-')[0] for i in C['Dataset']]

C['Active Features'] = [j.replace("|",',') for j in C['Active Features']]
#C['Active Features'] = ['$'+j.replace("$",'')+'$' for j in C['Active Features']]
C['No. Var.']=[len(j.replace("$",'').split(',')) for j in C['Active Features']]

def replace_var(x):
    x=x.replace('(bbl/day)','').replace('(inches)','').replace('(ft)','')
    x=x.replace('(f)','').replace('(psia)','').replace('(mscf/day)','')
    return(x)

C['Act. Var.'] = [replace_var(i) for i in C['Active Variables']]
#-
C['Act. Var.'] = [list(np.sort(i.replace(' ','').split(','))) for i in C['Act. Var.'] ]
C['Act. Var.'] = [ ','.join(i) for i in C['Act. Var.'] ]

#aux=[ '' if 'CS' in i else '('+i+')' for i in C['Dataset']]
#C['Estimator'] = [C['Estimator'].iloc[i]+aux[i]  for i in range(len(C))]
#C['Dataset']='fc'
#%%

#%%
#aux=A.iloc[0]
#D1=pd.read_csv('./references/deng_2002.csv', delimiter=';')
#D2=pd.read_csv('./data/data_ldc_vijay/tayfur_2005.csv', delimiter=';')
#
#D1.sort_values(by=['Measured'], axis=0, inplace=True)
#D2.sort_values(by=['Kx(m2/s)'], axis=0, inplace=True)

#for x,df in C.groupby('Estimator'): print(x,df[['R$^2$']].plot(kind='hist', title=x))
#%%
#idx_drop = C[['Dataset','Estimator', 'Run', 'Phase', 'Output']].drop_duplicates().index
#C=C.iloc[idx_drop]

#C1 = pd.read_csv('./references/reference_zaher_elm.csv')
#C1['Estimator']=ref_estimator
#C1 = C1.reindex(sorted(C1.columns), axis=1)

#C.sort_index(axis=0, level=['Dataset','Estimator'], inplace=True)
#C=C.append(C1,)# sort=True)
#C=C.append(C1, sort=True)
#%%
#S=[]   
#for (i,j), df in C.groupby(['Dataset','Active Variables']): 
#    S.append({' Dataset':i, 'Active Variables':j})
#    print('\t',i,'\t','\t',j)

#S=pd.DataFrame(S)
#print(S)
#sns.catplot(x='Dataset', y='R$^2$', data=C, hue='Phase', kind='bar', col='Estimator')
#%%
#for (p,e,o), df in C.groupby(['Phase','Estimator', 'Output']):
# if p=='TEST':
#  #if e!= ref_estimator:  
#    print ('='*80+'\n'+' - '+e+' - '+str(o)+'\n'+'='*80+'\n')
#       
#    df1 = df.groupby(['Active Variables'])
#    
#    active_variables=pd.DataFrame()
#    for m in metrics: 
#        grp  = list(df1.groups.keys())
#        mean = df1[m].agg(np.mean).values
#        std  = df1[m].agg(np.std).values
#        v    = [fmt(i)+' ('+fmt(j)+')' for (i,j) in zip(mean,std)]
#        
#        active_variables['Set']=grp
#        active_variables[m]=v
#    
#    active_variables.sort_values(by=['Accuracy'], axis=0, inplace=True, ascending=False)    
#    
#    print(active_variables)

#%%
for f,df in C.groupby(['Phase', ]):
 if f!='TRAIN':
    anova=[]
    #df1 = df[df['Estimator']!=ref_estimator]
    df1=df
    for (d,o),df2 in df1.groupby(['Dataset','Output', ]):    
            #if f=='TRAIN':
                print('\n'+'='*80+'\n'+str(d)+' '+str(f)+' '+str(o)+'\n'+'='*80)
                nam = 'Estimator'
                groups=df2.groupby(nam,)
                print(df2['Estimator'].unique())
                if len(groups)>1:
                    for m in metrics:
                        #-pl.figure()
                        dic={}
                        for g, dg in groups: 
                            #-h=sns.distplot(dg[m].values, label=g)
                            dic[g]=dg[m].values
                            
                        #f_, p_ = stats.f_oneway(*dic.values())
                        f_, p_ = stats.kruskal(*dic.values())
                        #-h.legend(); h.set_xlabel(m); 
                        #-h.set_title('Dataset: '+d+'\n F-statistic = '+fmt(f_)+', '+'$p$-value = '+fmt(p_));
                        #-h.set_title('Dataset: '+d+' ($p = $'+fmt(p_)+')');
                        #-pl.ylabel(m)
                        #-pl.show()     
                        anova.append({ #m:fmt(p_),
                                      'Phase':f, 
                                      'Output':o,'Metric':m, 'F-value':fmt(f_), 
                                      'p-value':fmt(p_,"%1.3e"), 'Dataset':d})

    if len(groups)>1:
        anova=pd.DataFrame(anova)
        #print(anova)
        
        
        groups=anova.groupby(['Dataset', 'Output'])
        p_value_table=[]
        for g, dg in groups:
            dic = dict(zip(dg['Metric'],dg['p-value']))
            dic[' Dataset'] = g[0]
            dic[' Output'] = g[1]
            p_value_table.append(dic)
        
        p_value_table = pd.DataFrame(p_value_table)        
        
        fn = f"{basename}_p_values_{f}.tex"        
        fn = re.sub('-', '_', re.sub('/', '', fn)).lower()      
        p_value_table = p_value_table.reindex(sorted(p_value_table.columns), axis=1)        
        p_value_table.to_latex(buf=fn, index=False)        
        print(p_value_table)
        aux = p_value_table.to_latex(index=False, escape=False, label=fn, caption=cpt)       
        # Append LaTeX table to dictionary entry
        tex_dic['anova_table'].append(aux)
        
#%%   
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multicomp import MultiComparison

for (f,dt),df in C.groupby(['Phase', 'Dataset',]):
    #df1 = df[df['Estimator']!=ref_estimator]
    if f!='TRAIN':
        df1=df
        print('\n'+'='*80+'\n'+str(dt)+' '+str(f)+'\n'+'='*80)
        for (o),df2 in df1.groupby(['Output', ]):    
                #print(str(d))
                nam = 'Estimator'
                groups=df2.groupby(nam,)
                #print(df2[nam].unique())
                            
                reject_table=pd.DataFrame()
                for m in metrics:
                    #print ('\n', o, m)
                    l=[]
                    for g, dg in groups: 
                        l+=[{nam:g, m:i} for i in dg[m] ]
                      
                    df1 = pd.DataFrame(l)
                    mc = MultiComparison(df1[m].values, df1[nam].values)
                    result = mc.tukeyhsd()         
                    #print(result)
                    #print(mc.groupsunique)
                    
                    d = pd.DataFrame()
                    for ng in range(len(mc.pairindices)):
                        p = mc.pairindices[ng]
                        d['$G_'+str(ng)+'$']=[mc.groupsunique[j] for j in p]
                        
                        
                    d['$\mu_{G_1}-\mu_{G_2}$']=result.meandiffs
                    d['Lower']=result.confint[:,0]
                    d['Upper']=result.confint[:,1]
                    d['Reject']=result.reject
                    #print (d.to_latex(index=None))
                    
                    reject_table['$G_0$']=d['$G_0$']
                    reject_table['$G_1$']=d['$G_1$']
                    reject_table[m]=d['Reject']
            
                #print (reject_table.to_latex(index=None))
                print (reject_table)
                
                # Construct the filename
                fn = f"{basename}tukey_{o}_{dt}_{f}.tex"
                
                # Sanitize filename: remove slashes, replace spaces and hyphens with underscores, make lowercase
                fn = re.sub(r'[\/\- ]', '_', fn).lower()
                
                # Save the LaTeX table to a file
                reject_table.to_latex(buf=fn, index=False, caption=cpt)
                
                # Print the final filename for debugging
                print(fn)
                
                # Generate LaTeX table string with caption and label (escape=False preserves LaTeX syntax)
                aux = reject_table.to_latex(index=False, escape=False, label=fn, caption=cpt)
                
                # Append the LaTeX table to the dictionary entry
                tex_dic['tukey_table'].append(aux)                

#%%
#from statsmodels.stats.multicomp import pairwise_tukeyhsd
#from statsmodels.stats.multicomp import MultiComparison
#
#for (f,d),df1 in C.groupby(['Phase', 'Dataset',]):
#    #df1 = df[df['Estimator']!=ref_estimator]
#    if f=='TRAIN':
#        df9=df1
#
#    df9=df1
#      
#    for (e,o), df in df9.groupby(['Estimator','Output',]):
#        print(e,'\t', o,'\t')
#        nam = 'Active Features'
#        groups=df.groupby(nam)
#        if '-FS' or 'BRF-' in e:
#         for m in metrics:
#            print('\n', e, o, m)
#            l=[]
#            for g, dg in groups: 
#                l+=[{nam:g, m:i} for i in dg[m] ]
#              
#            df2 = pd.DataFrame(l)
#            print(df2)
#            
#            mc = MultiComparison(df2[m].values, df2[nam].values)
#            result = mc.tukeyhsd()         
#            print(result)
#            #print(mc.groupsunique)
#            
#            d = pd.DataFrame()
#            for ng in range(len(mc.pairindices)):
#                p = mc.pairindices[ng]
#                d['$G_'+str(ng)+'$']=[mc.groupsunique[j] for j in p]
#                
#                
#            d['$\mu_{G_1}-\mu_{G_2}$']=result.meandiffs
#            d['Lower']=result.confint[:,0]
#            d['Upper']=result.confint[:,1]
#            d['Reject']=result.reject
#            print (d.to_latex(index=None, caption=cpt,))
        
#%%

def format_df_table(df, ref_colum, columns):
        
    # Recreate the formatted summary using string format mean (± std)
    formatted_summary = pd.DataFrame()
    
    # Format each metric as "mean (± std)"
    for metric in columns:
        formatted_summary[metric] = df.groupby(ref_colum)[metric].agg(['mean', 'std']).apply(
            lambda row: f"{row['mean']:.3f} (± {row['std']:.3f})" if pd.notnull(row['std']) else f"{row['mean']:.3f}",
            axis=1
        )

    # Convert to LaTeX table with caption and label
    latex_table = formatted_summary.to_latex(
        caption="Performance metrics by model (mean ± std).",
        label="tab:model_metrics_summary",
        escape=False,
        index=True,
        column_format="l" + "c" * len(formatted_summary.columns),    )
    
    # Save to file
    latex_file_path = "./model_metrics_summary.tex"
    with open(latex_file_path, "w") as f:
        f.write(latex_table)
    
    return formatted_summary


def plot_model_metrics(df, METRICS, save_fig=False, output_dir='./img'):
   
    
    if save_fig and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    n_metrics = len(METRICS)
    ncols = 2
    nrows = math.ceil(n_metrics / ncols)
    
    fig, axes = pl.subplots(nrows=nrows, ncols=ncols, figsize=(12, 12))
    axes = axes.flatten()

    for ax, metric in zip(axes, METRICS):
        # ✅ COMPUTE STATISTICS FOR ERROR BARS
        model_stats = df.groupby('Model')[metric].agg(['mean', 'std', 'count']).reset_index()
        model_stats['sem'] = model_stats['std'] / np.sqrt(model_stats['count'])  # Standard Error
        
        # ✅ PROFESSIONAL BARPLOT WITH ERROR BARS
        bars = ax.bar(model_stats['Model'], model_stats['mean'],
                     yerr=model_stats['sem'],
                     capsize=6,
                     error_kw={
                         'elinewidth': 1.8,
                         'capthick': 1.0,
                         'ecolor': '#d62728',  # Publication red
                         #'ecolor': '#d62728',  # Publication red
                     },
                     color=pl.cm.Oranges_r(np.linspace(0.3, 0.9, len(model_stats))),
                     alpha=0.85,
                     edgecolor='black',
                     linewidth=1.0)
        
        # ✅ VALUE LABELS ON BARS
        for bar, mean_val, sem_val in zip(bars, model_stats['mean'], model_stats['sem']):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., 
                   height + sem_val*1.2,
                   f'{mean_val:.3f}', 
                   ha='center', va='bottom',
                   fontweight='bold', 
                   rotation=90,
                   #fontsize=9,
                   )
        
        # ✅ SCIENTIFIC FORMATTING
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        #ax.set_title(f'{metric}', fontweight='bold', pad=12, fontsize=12)
        ax.grid(axis='y', linestyle='--', alpha=0.4, linewidth=0.8)
        ax.set_ylabel(f'{metric}', fontweight='bold')
        
        # ✅ REFERENCE LINES (publication standard)
        if metric == 'MSE':
            ax.axhline(y=0.025, color='red', ls=':', lw=2, alpha=0.8, 
                      label='Baseline')
        elif metric == 'R²':
            ax.axhline(y=0.80, color='red', ls=':', lw=2, alpha=0.8, 
                      label='Baseline')
        
        # ✅ CLEAN SPINES
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.2)
        ax.spines['bottom'].set_linewidth(1.2)

    # Remove extra subplots
    for i in range(len(METRICS), len(axes)):
        fig.delaxes(axes[i])

    # ✅ MAIN TITLE & SUBTITLE
    #fig.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold', y=0.98)
    #fig.supxlabel('Models', fontsize=12, fontweight='bold')
    #fig.text(0.02, 0.02, 
    #         'Mean ± SEM | 5×3 Repeated Cross-Validation | n=120 samples', 
    #         fontsize=9, style='italic',
    #         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))

    pl.tight_layout(pad=2.0)
    
    # ✅ MULTI-FORMAT PUBLICATION EXPORT
    if save_fig:
        os.system(f"mkdir -p {FOLDER_FIG}")
        filename = f"{BASENAME}_cmp_metrics.png".replace(" ", "_").replace("/", "_")

        # High-quality PNG
        pl.savefig(os.path.join(output_dir, filename), 
                   dpi=300, bbox_inches='tight', facecolor='white')
        
        # Vector formats for papers
        pl.savefig(os.path.join(output_dir, filename.replace('.png', '.pdf')), 
                   format='pdf', bbox_inches='tight')
        pl.savefig(os.path.join(output_dir, filename.replace('.png', '.svg')), 
                   format='svg', bbox_inches='tight')
        
        pl.show()
        pl.close()
        print(f"✅ Publication plots saved: {filename} (PNG/PDF/SVG)")

    else:
        pl.show()
    tex_dic['comp_metrics_fig'].append(filename)


def compute_performance_index(df_results, METRICS, save_fig=False, output_dir='./img'):
    """Compute a weighted Performance Index (PI) and rank models."""
    weight_array = np.array([1/len(METRICS)] * len(METRICS))
    df_normalized = df_results[METRICS].copy()

    if save_fig and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Normalize and invert error metrics so higher is better
    for col in df_normalized.columns:
        df_normalized[col] = (df_normalized[col] - df_normalized[col].min()) / \
                             (df_normalized[col].max() - df_normalized[col].min())

    error_metrics = [i if i not  in metrics_max else None for i in metrics]
    for m in error_metrics:
        if m in df_normalized.columns:
            df_normalized[m] = 1 - df_normalized[m]

    # Compute PI
    df_results['PI'] = (df_normalized * weight_array).sum(axis=1)
    df_ranked = df_results.sort_values(by='PI', ascending=False).reset_index(drop=True)
    df_ranked['Rank'] = df_ranked.index + 1
    print("\n📊 Ranked Models by Performance Index (PI):")
    print(df_ranked[['Model', 'PI', 'Rank'] + METRICS])
        
    # Group by model and calculate mean PI
    model_stats = df_ranked.groupby('Model')['PI'].agg(['mean', 'std']).reset_index()
    model_stats = model_stats.sort_values(by='mean', ascending=False).reset_index(drop=True)
    model_stats['Rank'] = model_stats.index + 1
    print("\n📊 Mean PI Scores Across Runs:")
    print(model_stats[['Rank', 'Model', 'mean', 'std']])

    pi_scores_df = model_stats[['Rank', 'Model', 'mean', 'std']]
    # Format mean ± std as a single column
    pi_scores_df["PI"] = pi_scores_df.apply(
        lambda row: f"{row['mean']:.3f} (± {row['std']:.3f})", axis=1
    )
    
    # Select only desired columns
    latex_df = pi_scores_df[["Rank", "Model", "PI"]]
    
    # Generate LaTeX table
    latex_pi_path = "./pi_scores_table.tex"
    latex_pi = latex_df.to_latex(
        index=False,
        escape=False,
        caption="Mean PI scores across model runs with standard deviation.",
        label="tab:pi_scores",
        column_format="ccl"
    )
    
    with open(latex_pi_path, "w") as f:
        f.write(latex_pi)
        
    # In compute_performance_index, replace plot section with:
    fig, ax = pl.subplots(figsize=(6, 5))
    bars = ax.bar(range(len(model_stats)), model_stats['mean'], 
                  yerr=model_stats['std'], capsize=6, alpha=0.85, 
                  edgecolor='black', linewidth=1.0, color=sns.color_palette("Oranges_r", len(model_stats)))
                  
    # Value labels
    for i, (bar, mean_val) in enumerate(zip(bars, model_stats['mean'])):
        ax.text(bar.get_x() + bar.get_width()/2., mean_val + model_stats['std'].iloc[i]*1.1,
               f'{mean_val:.3f}', ha='center', va='bottom', fontweight='bold', rotation=90)
    
    ax.set_xticks(range(len(model_stats)))
    ax.set_xticklabels(model_stats['Model'], rotation=45, ha='right')
    ax.set_ylabel('Performance Index (PI)', fontweight='bold')
    #ax.set_title('Model Ranking by Performance Index', fontweight='bold', pad=35)
    ax.grid(True, axis='y', alpha=0.3)
    
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    
    pl.tight_layout()
    
    
    
    if save_fig:
        filename = f"{BASENAME}_pi.png".replace(" ", "_").replace("/", "_")
        pl.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight', transparent=True)
        pl.show()
        pl.close()
    else:
        pl.show()

    tex_dic['pi_fig'].append(filename)


    return df_ranked


def run_anova_and_tukey(df, METRICS):
    for metric in METRICS:
        groups = df.groupby('Model')[metric].apply(list).values
        f, p = stats.f_oneway(*groups)
        print(f"\nANOVA {metric}: F={f:.2f}, p={p:.4f}")
        tukey = pairwise_tukeyhsd(endog=df[metric], groups=df['Model'], alpha=0.05)
        print(tukey.summary())

    # Prepare ANOVA summary table
    anova_results = []
    
    # Calculate ANOVA F and p-values for each metric
    for metric in metrics:
        groups = df.groupby('Model')[metric].apply(list).values
        f, p = stats.f_oneway(*groups)
        anova_results.append({'Metric': metric, 'F-value': round(f, 3), 
                              #'p-value': round(p, 4),
                              'p-value': p #if p>1e-4 else '$<10^{-4}$',
                              })

    # Convert to DataFrame and pivot to get metrics as columns
    anova_df = pd.DataFrame(anova_results).set_index('Metric').T

    # Reformat p-values to scientific (exponential) notation
    anova_df.loc['p-value'] = anova_df.loc['p-value'].apply(lambda x: f"{x:.3e}")
    anova_df.loc['F-value'] = anova_df.loc['F-value'].apply(lambda x: f"{x:.3f}")

    # Save ANOVA summary table to LaTeX format
    anova_latex_path = "./anova_summary_table.tex"
    
    # Format the DataFrame as LaTeX with caption and label
    latex_anova = anova_df.to_latex(
        caption="ANOVA F and p-values for each performance metric across models.",
        label="tab:anova_metrics",
        escape=False,
        index=True,
        column_format="l" + "c" * len(anova_df.columns)
    )
    
    # Save to .tex file
    with open(anova_latex_path, "w") as f:
        f.write(latex_anova)
        
#%%
save_fig, FOLDER_FIG= True  , './img'
aux=[]
for (f,d,o,), df in C.groupby(['Phase', 'Dataset', 'Output',]):
    if f=='TEST':
        print(f,d,o,)
        df['Model']=df['Estimator']
        aux=df[['Model']+metrics]
        run_anova_and_tukey(aux, metrics)
        formatted_summary = format_df_table(aux, 'Model', metrics)
        print(formatted_summary)
        plot_model_metrics(aux, metrics, save_fig=save_fig, output_dir=FOLDER_FIG)
        df_ranked = compute_performance_index(aux, metrics, save_fig=save_fig, output_dir=FOLDER_FIG)
        #print(df_ranked)
        
#%%
aux=[]
for (f,d,e,o,), df in C.groupby(['Phase', 'Dataset', 'Estimator','Output',]):
    #print(d,f,e,o,len(df))
    dic={}
    dic['Dataset']=d
    dic['Phase']=f
    dic['Output']=o
    dic['Estimator']=e
    for f in metrics:
        dic[f]= fstat(df[f])
    
    aux.append(dic)
    
tbl = pd.DataFrame(aux)
tbl = tbl[tbl['Phase']=='TEST']


pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.options.display.width=140
df_table=[]
for (f,d,o), df in tbl.groupby(['Phase', 'Dataset','Output']):
#for (d,f), df in tbl.groupby(['Dataset','Phase', ]):
    for m in metrics:
        x, s = [], []
        for v in df[m].values:
            x_,s_ = v.split(' ')
            x_    = float(x_)
            x.append(x_)
            s.append(s_)
        
        x_idx     = np.argmax(x) if m in metrics_max else np.argmin(x)
        x         =[fmt(i) for i in x]
        x[x_idx]  = '{ \\bf '+x[x_idx]+'}'
        
        df[m]     = [ i+' '+j for (i,j) in zip(x,s)]
        
        
    fn = basename+'_comparison_datasets'+'_table_'+d.lower()+'_'+f.lower()+'.tex'
    fn = re.sub('\^','', re.sub('\$','',fn))
    fn = re.sub('\(','', re.sub('\)','',fn))
    fn = re.sub(' ','_', re.sub('\/','',fn))
    
    print('\n'+'='*80+'\n'+str(d)+' '+str(f)+'\n'+'='*80)
    print(fn)
    df['Modeling Phase']=df['Phase']
    df.drop(['Phase',], axis=1)
    #df1=df[['Modeling Phase', 'Dataset', 'Estimator', 'R', 'VAF', 'RMSE (MJ/m$^2$)', 'MAE (MJ/m$^2$)', 'NSE']]
    df1=df[['Modeling Phase', 'Dataset', 'Output', 'Estimator', ]+metrics]
    #df.drop(['Output', 'Dataset', 'Phase'], axis=1, inplace=True)
    print(df1)
    df1.to_latex(buf=fn, index=False, escape=False, label=fn, caption=cpt, column_format='r'*df1.shape[1])
    df_table.append(df1)

df_table=pd.concat(df_table)

fn = basename+'_comparison_datasets'+'_table'+'.tex'
fn = re.sub('-','_', re.sub('\/','',fn)).lower()
df_table.drop(labels=['Modeling Phase'], axis=1, inplace=True)
df_table.to_latex(buf=fn, index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1])
#print(df_table)

os.system('cp '+fn+'.tex'+' ./latex/tables/')

aux = df_table.to_latex( index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1])
tex_dic['comp_table'].append(aux)

#sys.exit()
#%%    
# radarchart
C1 = C[C['Phase']=='TEST']
for (f,d,o,), df in C1.groupby(['Phase', 'Dataset', 'Output',]):
    #if f!='TEST':
        #print(df[metrics].columns)
        print(f,d,o)
        df_estimator=df.groupby(['Estimator'])[metrics].agg(np.mean)
        df_estimator.index=df_estimator.index.values

        categories=df_estimator.columns
        N = len(categories)
        
        for i in df_estimator.columns: 
            if i in metrics_max:
                df_estimator[i]=df_estimator[i]/df_estimator[i].max()*100
            else:
                df_estimator[i]=df_estimator[i].min()/df_estimator[i]*100


        angles = [n / float(N) * 2 * math.pi for n in range(N)]
        angles += angles[:1]

    
        # initialise the spider plot
        pl.figure(figsize=(5,5), )#dpi=72)
        ax = pl.subplot(111, polar=True)
        
        # if you want the first axis to be on top:
        ax.set_theta_offset(math.pi / 2)
        ax.set_theta_direction(-1)
        
        # Draw one axe per variable + add labels labels yet
        pl.xticks(angles[:-1], categories, color='k')
    
        # Draw ylabels
        ax.set_rlabel_position(0)
        pl.ylim(0,108)
        ax.tick_params(axis='y', colors='grey',  grid_linestyle='--', size=7)
        ax.tick_params(axis='x', colors='grey',  grid_linestyle='--', size=7)
        
        for i in range(len(df_estimator)):
            values=df_estimator.iloc[i].values.flatten().tolist()
            values += values[:1]
            ax.plot(angles, values, linewidth=2, linestyle='solid', marker='o', label=df_estimator.index[i])
            ax.fill(angles, values,alpha=0.02)# 'w', alpha=0)

        # Add legend
        #pl.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
        pl.title(f, y=1.1,)
        #pl.legend(loc=0, bbox_to_anchor=(1.12, 0.7), title=r"\textbf{"+d+"}", fancybox=True)
        pl.legend(loc=0, bbox_to_anchor=(1.12, 1.0), title=r""+d+' - '+o+"", fancybox=True)

        fn = basename+'radarchart_'+str(f)+'_'+str(d)+'_'+str(o)+'.png'
        fn = re.sub('\^','', re.sub('\$','',fn))
        fn = re.sub('\(','', re.sub('\)','',fn))
        fn = re.sub(' ','_', re.sub('\/','',fn))
        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        pl.savefig(fn,  bbox_inches='tight', dpi=300)

        pl.show()
        tex_dic['radar_fig'].append(fn)

#sys.exit()
#%%    

# for(d,df) in C1.groupby('Dataset'):
#     # https://github.com/pog87/PtitPrince/blob/master/RainCloud_Plot.ipynb
#     n_estimators = df['Estimator'].unique().shape[0]
#     ds=df['Output'].unique(); ds.sort()
#     hs=df['Estimator'].unique(); hs.sort(); #hs=np.concatenate([hs[hs!=ref_estimator],hs[hs==ref_estimator]])
#     #sns.set(font_scale=2.5)
#     for kind in ['bar',]:#'box', 'violin']:
#         for m in metrics:
#             kwargs={'edgecolor':"k", 'capsize':0.05, 'alpha':0.95, 'ci':'sd', 'errwidth':1.0, 'dodge':True, 'aspect':1, 'legend':None, } if kind=='bar' else {'notch':0, 'ci':'sd','aspect':1.0618,}
#     #        sns.catplot(x='Dataset', y='R$^2$', data=C, hue='Phase', kind='bar', col='Estimator')
#     #        g=sns.catplot(x='Dataset', y=m, col='Estimator', data=C, 
#     #                       kind=kind, sharey=False, hue='Phase', 
#     #                       **kwargs,);
#     #        g=sns.catplot(col='Dataset', y=m, hue='Estimator', data=C, 
#     #                       kind=kind, sharey=False, x='Phase', 
#     #                       **kwargs,);
#             if kind=='bar':
#                 g=sns.catplot(x='Output', y=m, hue='Estimator',  
#                               #data=df[df['Phase']!='TEST'], 
#                               data=df, col='Phase',
#                               order=ds, hue_order=hs, kind=kind, sharey=False,  
#                               #col_wrap=2, palette=palette_color_1,
#                               **kwargs,)            
#             elif kind=='box':
#                 g=sns.catplot(col='Output', y=m, hue='Estimator', x='Phase', 
#                               #order=ds, hue_order=hs,
#                             #data=df[df['Phase']!='TEST'],  legend=False,
#                             #data=df[df['Phase']!='TEST'], 
#                               data=df, legend=False,
#                               kind=kind, sharey=False, #col_wrap=2,                       
#                               **kwargs,)
#             elif kind=='violin':
#                 g=sns.catplot(x='Output', y=m, hue='Estimator', col='Phase', 
#                               #data=df[df['Phase']!='TEST'], 
#                               #order=ds, hue_order=hs,
#                               data=df, 
#                               scale="count", #inner="quartile", 
#                               count=0, legend=False,
#                               kind=kind, sharey=False,  #col_wrap=2,                       
#                               **kwargs,)
#             else:
#                 pass
            
#             #g.despine(left=True)
#             fmtx='%2.3f'
#             for ax in g.axes.ravel():
#                 ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=00,)# fontdict={'fontsize':17})
#                 if kind=='bar':
#                     ax.set_ylim([0, 1.15*ax.get_ylim()[1]])
#                     ax.set_xlabel(None); #ax.set_ylabel(m);
#                     _h=[]
#                     for p in ax.patches:
#                         _h.append(p.get_height())
                    
#                     _h=np.array(_h)
#                     _h=_h[~np.isnan(_h)]
#                     _h_max = np.max(_h)
#                     for p in ax.patches:
#                         _h= 0 if np.isnan(p.get_height()) else p.get_height()
#                         p.set_height(_h)                
#                         ax.text(
#                                 x=p.get_x() + p.get_width()/2., 
#                                 #y=1.04*p.get_height(), 
#                                 y=0.02*_h_max+p.get_height(), 
#                                 s=fmtx % p.get_height() if p.get_height()>0 else None, 
#                                 #fontsize=16, 
#                                 color='black', ha='center', 
#                                 va='bottom', rotation=90, weight='bold',
#                                 )
#                 pl.legend(bbox_to_anchor=(1.20, 0.5), loc=10, borderaxespad=0., ncol=1, fontsize=14, title=r"{"+d+' - '+o+"}", fancybox=True ) 
#                 #pl.legend(loc=0, ncol=n_estimators, borderaxespad=0.,)

#             fn = basename+'cmpmet_'+d+'_'+m.lower()+'_'+kind+'.png'
#             fn = re.sub('\^','', re.sub('\$','',fn))
#             fn = re.sub('\(','', re.sub('\)','',fn))
#             fn = re.sub(' ','_', re.sub('\/','',fn))
#             fn = re.sub('-','_', re.sub('\<','_',fn)).lower()
#             print(fn)
#             pl.savefig(fn,  bbox_inches='tight', dpi=300)
                    
#             pl.show()
#             tex_dic['comp_fig'].append(fn)

#sys.exit()
#%%
def replace_names(s):
    sv = [
            ('inverse_multiquadric', 'Inv. Multiquadric'),
            ('thin_plate_spline', 'T. Plate Spline'),
            ('inv_multiquadric', 'Inv. Multiquadric'),
            ('inverse_quadratic', 'Inv. Quadratic'),
            
            ('linear_cov','linear/cov'),
            ('gamma', '$\gamma$'), ('l2_penalty','$C_2$'),
            ('squared_epsilon_insensitive','$L_2$'),
            ('epsilon_insensitive','$L_1$'),
            ('epsilon','$\\varepsilon$'), ('C', '$C$'),
            ('l1_ratio','$L_1$ ratio'), ('alpha','$\\alpha$'),            
            ('thin_plate','T. Plate'),('cubic','Cubic'),
            ('inverse','Inverse'),('quintic','Quintic'),('linear','Linear'),
            ('penalty','$\gamma$'),('max_degree','$q$'),
            ('hidden_layer_sizes', 'HL'),
            ('learning_rate_init', 'LR'),
            ('rbf_width', '$\gamma$'), 
            ('activation_func', '$G$'),
            ('activation', '$\\varphi$'),
            ('n_hidden', 'HL'),
            ('sigmoid', 'Sigmoid'),
            ('multiquadric', 'Multiquadric'),
            ('hardlim', 'HardLim'),('softlim', 'SoftLim'),
            ('tanh', 'Hyp. Tangent'),
            ('gaussian', 'Gaussian'),
            ('identity', 'Identity'),
            ('swish', 'Swish'),
            ('relu', 'ReLU'),
            ('Kappa', '$\kappa$'),
            ('criterion','Criterion'),
            ('learning_rate','LR'),
            ('friedman_mse','MSE'),
            ('reg_lambda','$\lambda$'),
            ('max_depth','Max. Depth'),
            ('min_samples_leaf','Min. Samples Leaf'),
            ('min_samples_split','Min. Samples Split'),
            ('min_weight_fraction_leaf', 'Min. Weig. Fract. Leaf'),
            ('n_estimators', 'No Estimators'),
            ('presort', 'Presort'),
            ('subsample', 'Subsample'),
            ('n_neighbors','$K$'),
            ('positive','Positive Weights'),
            ('max_terms','Max. Terms'),
            ('max_iter','Max. Iter.'),
            ('min_child_weight','Min. Child Weight'),
            ('colsample_bytree','Col. Sample'),
            ('thin_plate', 'thin-plate'),            
            ('interaction_only','Interaction Only'), 
            ('k1','$k_0$'),
            ('sigma', '$\sigma$'), ('beta', '$\\beta$'),
            ('U/u*','$U/u^*$'), 
            ('B','$B$'),('H','$H$'),('U','$U$'),('u*','$u^*$'),
        ]  
    for s1,s2 in sv:
        r=s.replace(str(s1), s2)
        if(r!=s):
            #print r           
            return r
    return r    
        
#%%
#for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):
#    print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))

#%%

def rf_map(s):    
    x=['O']*4
    print(s)
    for i in list(s):
        if i=='linear':
            x[0]='1'
        if i=='linear_cov':
            x[1]='1'
        if i=='quadratic':
            x[2]='1'
        if i=='cubic':
            x[3]='1'
        
    if '1' not in ''.join(x):
        x[1]='1'
        #print(x)

    return ''.join([str(i) for i in x])

parameters=pd.DataFrame()
for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):
  #if e!= ref_estimator:  
    print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
    aux={}
    par = pd.DataFrame(list(df['Parameters']))
    #par.drop(['scaler'], axis=1, inplace=True)

    if e=='GMDH':
        cols={'ref_functions':'RF', 'admix_features':'MF', 
              'max_layer_count':'ml', 'l2':r"alpha"}
        #par.drop(['ref_functions','n_jobs'], axis=1, inplace=True)
        par.drop(['n_jobs'], axis=1, inplace=True)
        auxp=par['ref_functions'] 
        par['ref_functions'] = [rf_map(i) for i in par['ref_functions'] ]
        par.columns = [ cols[i] for i in par.columns]

        #_t=['activation',]
        #for t in _t:
        #    par[t] = [replace_names(i) for i in par[t].values]


        par_gmdh=par.copy()
        par_gmdh['ref-fun']=auxp
        par_gmdh[metrics]=df[metrics].values
        par_gmdh.to_excel('par_gmdh.xls')
        #par['RF'] = list(par['RF'][0])
        #_t=['RF',]
        #for t in _t:
        #    par[t] = [replace_names(i) for i in par[t].values]
        #print(par)
        #sys.exit()        
            
    if e=='RBFNN':
        #par['hidden_layer_sizes']=[len(j) for j in par['hidden_layer_sizes']]
        _t=['func',]
        for t in _t:
            par[t] = [replace_names(i) for i in par[t].values]
            
        print(par); print('\n\n\n\n\n')

    if e=='RBN':
        #par['hidden_layer_sizes']=[len(j) for j in par['hidden_layer_sizes']]
        _t=['kernel',]
        for t in _t:
            par[t] = [replace_names(i) for i in par[t].values]
            
        print(par); print('\n\n\n\n\n')
        #sys.exit()

    if e=='ANN':
        par['hidden_layer_sizes']=[len(j) for j in par['hidden_layer_sizes']]
        _t=['activation',]
        for t in _t:
            par[t] = [replace_names(i) for i in par[t].values]
    
    if e=='MLP':
        par['NN']=[j[0] for j in par['hidden_layer_sizes']]
        par['hidden_layer_sizes']=[len(j) for j in par['hidden_layer_sizes']]
        _t=['activation',]
        for t in _t:
            par[t] = [replace_names(i) for i in par[t].values]
        
        par_=par
    
    if  e=='ELM':
        par.drop(['regressor'], axis=1, inplace=True)
        _t=['activation_func',]
        for t in _t:
            par[t] = [replace_names(i) for i in par[t].values]

    if  (e=='SVR' or e=='SVR-L'):
        _t=[]#['loss',]            tex_dic['comp_fig'].append(fn)

        for t in _t:
            par[t] = [replace_names(i) for i in par[t].values]

    if  e=='XGB':
        #par.drop(['objective'], axis=1, inplace=True)
        print(par)

    if  e=='KRR':
        #par.drop(['objective'], axis=1, inplace=True)
        aux=pd.DataFrame([i for i in par['kernel_params']])
        par = pd.concat([par,aux], axis=1)
        par.drop('kernel_params',axis=1,inplace=True)
        print(par)
        #sys.exit()
        

    if  (e=='SVR' or e=='SVR-FS'):
        par['gamma'] = [0 if a=='scale' else a for a in par['gamma']]
        print(par)
        #sys.exit()

    if  (e=='SVM' or e=='SVM-FS' or e=='BRF-SVM'):
        par['gamma'] = [0 if a=='scale' else a for a in par['gamma']]
        print(par)
        #sys.exit()

    if  e=='GPR' or e=='GPR-FS':
        par['$\\nu$'] = [float(str(a).split('nu=')[1].split(')')[0]) for a in par['kernel']]
        par['$l$'] = [float(str(a).split('length_scale=')[1].split(', nu')[0]) for a in par['kernel']]
        par.drop(labels=['kernel'], axis=1, inplace=True)
        print(par)
        #sys.exit()

    par=par.melt()
    par['Estimator']=e
    par['Dataset']=d
    par['Phase']=p
    par['Output']=o
    par['variable'] = [replace_names(i) for i in par['variable'].values]

    parameters = pd.concat([parameters,par])# parameters.append(par, sort=True)
        
parameters['Parameter']=parameters['variable']
parameters=parameters[parameters['Parameter']!='regressor'] 


for (p,e,t,d), df in parameters.groupby(['Phase','Estimator', 'Parameter','Dataset']):
 if p=='TEST':
  #if e!= ref_estimator:
   #if '-FS' or 'BRF-' in e:
    print ('='*80+'\n'+t+' - '+e+' - '+str(d)+'\n'+'='*80+'\n')
    pl.figure()
    #--
    #df['Output']= df['Dataset']
    
    if df['value'].unique().shape[0]<=9:
        #df['value']=df['value'].astype(int,errors='ignore',)
        kwargs={"linewidth": 1, 'edgecolor':None,}
        #df['value'] = [str(i) for i in df['value']]
        g = sns.catplot(x='value', col='Output', kind='count', data=df, 
                                                col_wrap=4,
                        order=df['value'].value_counts().index,
                        aspect=0.618, 
                        #palette=palette_color, 
                        palette='Oranges_r',
                        **kwargs)
        fmtx='%3d'
        g.set_ylabels('Frequency')#(e+': Parameter '+t)            
        g.fig.tight_layout()
        #if t=='kernel' and e=='RBN':
        #            sys.exit()

        for ax in g.axes.ravel():
            ax.axes.set_xlabel(e+': Parameter '+t)
            ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90, fontsize=16,)                       
            ax.set_ylim([0, 1.05*ax.get_ylim()[1]])            
            ylabels = ['%3d'% x for x  in ax.get_yticks()]
            ax.set_yticklabels(ylabels,)# fontsize=16,)
            ax.set_xlabel(e+': '+t, )#fontsize=16,)
            ax.set_title('')
            #ax.set_xlabel('Day'); #ax.set_ylabel(m);

        for ax in g.axes.ravel():
            _h=[]
            for pat in ax.patches:
                _h.append(pat.get_height())
             
            _h=np.array(_h)
            _h=_h[~np.isnan(_h)]
            _h_max = np.max(_h)
            for pat in ax.patches:
                _h= 0 if np.isnan(pat.get_height()) else pat.get_height()
                pat.set_height(_h)
                ax.text(
                        x=pat.get_x() + pat.get_width()/2., 
                        #y=1.04*p.get_height(), 
                        y=0.05*_h_max+pat.get_height(), 
                        s=fmtx % pat.get_height(), 
                        #fontsize=16, 
                        color='black', ha='center', 
                        va='bottom', rotation=0, weight='bold',
                       )
        #pl.legend( loc=10, borderaxespad=0., fontsize=16, ) 
        #pl.show()
    else:
        df['value']=df['value'].astype(float,errors='ignore',)    
        kwargs={"linewidth": 1,  'aspect':0.38, 'notch':1}
        #g = sns.catplot(x='value', y='Output', kind='box', data=df,  orient='h', palette=palette_color, **kwargs, )
        #xmin, xmax = g.ax.get_xlim()
        #g.ax.set_xlim(left=0, right=xmax)
        g = sns.catplot(y='value', x='Output', kind='box', data=df, 
                        orient='v', 
                        #palette=palette_color, 
                        palette='Oranges_r',
                        **kwargs, )
        #g.ax.set_xlabel(d+' -- '+e+': Parameter '+t, fontsize=16,)
        g.ax.set_xlabel(e+': Parameter '+t, )#fontsize=16,)
        g.ax.set_ylabel(d, rotation=90)
        g.ax.set_ylabel(None)#fontsize=16,)
        g.ax.set_title('')
        g.fig.tight_layout()
        #g.fig.set_figheight(4.00)
        #pl.xticks(rotation=45)
        #g.ax.set_ylabel(e+': Parameter '+t)
        #-pl.figure()
        #-g=sns.distplot(df['value'], kde=False, bins=8, rug=True, norm_hist=False)
        #-g.set_xlabel(e+': Parameter '+t, )#fontsize=16,)
        #-g.set_ylabel(d, rotation=90)
        
#    min, xmax = g.ax.get_xlim()
#    g.ax.set_xlim(left=0, right=xmax)
#    g.fig.tight_layout()
#    g.fig.set_figheight(0.50)
#    pl.xticks(rotation=45)
    fn = basename+'cmppar_'+'__'+d+'__'+e+'__'+t+'_'+p+'.png'
    fn = re.sub('\^','', re.sub('\$','',fn))
    fn = re.sub('\(','', re.sub('\)','',fn))
    fn = re.sub(' ','_', re.sub('\/','',fn))
    fn = re.sub('\\\\','', re.sub('x.','x',fn))
    fn = re.sub('-','_', re.sub('\/','',fn)).lower()
    fn = fn.lower()
    #print(fn)
    pl.savefig(fn, #transparent=True, optimize=True,
               bbox_inches='tight', 
               dpi=300)
    pl.show()
    tex_dic['param_fig'].append(fn)

#sys.exit()    
#%%

# sensitivity analysis
# https://github.com/SALib/SALib/blob/master/examples/morris/morris.py

from sklearn.linear_model import ElasticNet, Ridge
from sklearn.svm import SVR, LinearSVR
from sklearn.gaussian_process import GaussianProcessRegressor
from xgboost import  XGBRegressor
from util.ELM import  ELMRegressor, ELMRegressor
#from util.MLP import MLPRegressor as MLPR
from util.RBFNN import RBFNNRegressor, RBFNN, RBFNet
from util.LSSVR import LSSVR
#from pyearth import Earth as MARS
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.kernel_ridge import KernelRidge

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.preprocessing import MaxAbsScaler
#from polylearn import PolynomialNetworkRegressor, FactorizationMachineRegressor


from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

#%%
from util.GMDH import GMDH
from read_data_pfoa import *
from xgboost import plot_importance

    
# for (e,d,o,p,), df in C.groupby(['Estimator','Dataset','Output','Phase',]):
#  FI=[]
#  if p!='TRAIN':
#   #if e=='XGB':
#   #if e!= ref_estimator:  
#    #if '-FS' or 'BRF-' in e:
#     print ('='*80+'\n'+p+' - '+d+' - '+e+' - '+str(o)+'\n'+'='*80+'\n')
#     #treatment, target =  d.split(' ')[1], o
#     #dataset=read_gajurel(target,treatment,dataset=d)
#     #dataset=read_ucs(d)
#     #k = df[v_ref].idxmin()
    
#     for j,k in enumerate(df.index):
#         print(j,k)
#         aux = df.loc[k] 
#         param = aux['Parameters'].copy()
    
#         dataset=read_nwanwe(dataset=aux['Dataset'].split('-')[-1], seed=aux['Seed'], plot=False)
        
#         feature_names    = dataset['feature_names'   ]
#         X_train          = dataset['X_train'         ]
#         X_test           = dataset['X_test'          ]
#         y_train          = dataset['y_train'         ]
#         y_test           = dataset['y_test'          ]
#         n_features       = dataset['n_features'      ]
        
#         feature_names=list(feature_names)
    
        
#         X_train_ = pd.DataFrame(data=X_train, columns=feature_names)
#         if len(X_test)<=1:
#             X_test_ = X_train_.copy()
#         else:
#             X_test_  = pd.DataFrame(data=X_test, columns=feature_names)
    
#         active_features = aux['Active Variables']
#         #active_features = [s.replace(' ','') for s in active_features.split(',')]
#         active_features = [s for s in active_features.split(', ')]
        
#         X_train_ = X_train_[active_features].values
#         X_test_  = X_test_[active_features].values   
#         n_features = X_train_.shape[1]

#         estimators={
#             'GMDH':GMDH(feature_names=feature_names),
#             'SVR':SVR(),
#             'KRR':KernelRidge(),
#             'ELM':ELMRegressor(random_state=aux['Seed']),
#             'EN':ElasticNet(),
#             'RBFNN':RBFNNRegressor(),
#             'RBN':RBFNet(),
#             'LSSVR':LSSVR(),
#             'XGB':XGBRegressor(),
#             'GPR':GaussianProcessRegressor(random_state=aux['Seed'], optimizer=None, normalize_y=True),
#             'MARS':MARS(),
#             'SVR-L':LinearSVR(),
#             'RF': RandomForestRegressor(random_state=aux['Seed'],),
#             'AB': AdaBoostRegressor(random_state=aux['Seed'],),
#             'ANN':MLPRegressor(random_state=aux['Seed'], warm_start=True, 
#                          early_stopping=True, validation_fraction=0.20,
#                          learning_rate='adaptive',  solver='adam',),
#             'MLP':MLPRegressor(random_state=aux['Seed'], warm_start=True, 
#                          early_stopping=True, validation_fraction=0.20,
#                          learning_rate='adaptive',  solver='adam',),
#             }
            
#         reg=estimators[e.replace('-FS','').replace('(M1)','')]
        
#         for pr in ['scaler', 'k1', 'l2_penalty']:        
#             if pr in param.keys():
#                 param.pop(pr) 
#         if e=='GMDH':
#             param['feature_names']=feature_names
            
#         # reg.set_params(**param) #if e!='SVR' else ''
#         # reg.fit(X_train_, y_train.reshape(-1,1))
#         # #reg.fit(X_train_, y_train.ravel())
#         # fi=reg.feature_importances_
#         # fi/=fi.max()
#         # fi=dict(zip(active_features, fi)); 
#         # FI.append(fi)
        
#         # plot_importance(reg).set_yticklabels(active_features)
#         # #pl.bar(active_features, reg.feature_importances_,)
#         # pl.show()

#   #FI_=pd.DataFrame(FI)
#   #sns.catplot(data=FI_, kind='bar', orient='h', order=list(FI_.mean(axis=0).sort_values(ascending=False).index))

#%%
v_ref = 'RMSE'
v_aux = 'R'
k = -1
unc_tab=[]
fi_tab=[]
for (e,d,o,p,), df in C.groupby(['Estimator','Dataset','Output','Phase',]):
 if p!='TRAIN':
  #if e!= ref_estimator:  
   #if '-FS' or 'BRF-' in e:
    #print ('='*80+'\n'+p+' - '+d+' - '+e+' - '+str(o)+'\n'+'='*80+'\n')
    #treatment, target =  d.split(' ')[1], o
    #dataset=read_gajurel(target,treatment,dataset=d)
    #dataset=read_ucs(d)
    
    for k1,k in enumerate(df.index):
     
        #k = df[v_ref].idxmin()
        
        aux = df.loc[k] 
        param = aux['Parameters'].copy()
    
    
        dataset=read_data_pfoa(target="Removal efficiency %",  test_size=0.3, dataset=aux['Dataset'].split('-')[-1], seed=aux['Seed'], type_dataset='expanded' )
        
        feature_names    = dataset['feature_names'   ]
        X_train          = dataset['X_train'         ]
        X_test           = dataset['X_test'          ]
        y_train          = dataset['y_train'         ]
        y_test           = dataset['y_test'          ]
        n_features       = dataset['n_features'      ]
        
        feature_names=list(feature_names)
    
        
        X_train_ = pd.DataFrame(data=X_train, columns=feature_names)
        if len(X_test)<=1:
            X_test_ = X_train_.copy()
        else:
            X_test_  = pd.DataFrame(data=X_test, columns=feature_names)
            
        if e=='ELM':
            _alpha = param['l2_penalty']
            param.pop('l2_penalty')
            regressor = None if _alpha<1e-4 else Ridge(alpha=_alpha,random_state=aux['Seed'])
            param['regressor']=regressor
        
        estimators={
            #'GMDH':GMDH(feature_names=feature_names),
            'SVR':SVR(),
            'SVM':SVR(),
            'KRR':KernelRidge(),
            'ELM':ELMRegressor(random_state=aux['Seed']),
            'EN':ElasticNet(),
            'RBFNN':RBFNNRegressor(),
            #'PNN':PolynomialNetworkRegressor(),
            'RBN':RBFNet(),
            'LSSVR':LSSVR(),
            'XGB':XGBRegressor(),
            'GPR':GaussianProcessRegressor(random_state=aux['Seed'], optimizer=None, normalize_y=True),
            #'MARS':MARS(),
            'SVR-L':LinearSVR(),
            'RF': RandomForestRegressor(random_state=aux['Seed'],),
            'AB': AdaBoostRegressor(random_state=aux['Seed'],),
            'ANN':MLPRegressor(random_state=aux['Seed'], warm_start=True, 
                         early_stopping=True, validation_fraction=0.20,
                         learning_rate='adaptive',  solver='adam',),
            'MLP':MLPRegressor(random_state=aux['Seed'], warm_start=True, 
                         early_stopping=True, validation_fraction=0.20,
                         learning_rate='adaptive',  solver='adam',),
            }
     
        active_features = aux['Active Variables']
        #active_features = [s.replace(' ','') for s in active_features.split(',')]
        active_features = [s for s in active_features.split(', ')]
        
        X_train_ = X_train_[active_features].values
        X_test_  = X_test_[active_features].values   
        n_features = X_train_.shape[1]
    
        #scaler=MaxAbsScaler()
        #scaler.fit(X_train_)    
        #X_train_ = scaler.transform(X_train_)
        #X_test_  = scaler.transform(X_test_)
        
        
        #reg = SVR() if 'SVR' in e else GaussianProcessRegressor(optimizer=None)
        reg=estimators[e.replace('-FS','').replace('BRF-','').replace('(M1)','')]
    
        for pr in ['scaler', 'k1', 'l2_penalty']:        
            if pr in param.keys():
                param.pop(pr) 
        if e=='GMDH':
            param['feature_names']=feature_names
            
        reg.set_params(**param) #if e!='SVR' else ''
        reg.fit(X_train_, y_train.reshape(-1,1))
        #reg.fit(X_train_, y_train.ravel())
        
        if e=='GMDH':
            aux_gmdh=aux
            model=reg.estimator
            from gmdhpy.plot_gmdh import PlotGMDH
            from gmdhpy.gmdh import MultilayerGMDH
            param['alpha']=param['l2']
            param.pop('l2')
            #param['normalize']=False
            model=MultilayerGMDH(**param)
            model.fit(X_train_, y_train.reshape(-1,1))
            best_gmdh_par=param
            print(best_gmdh_par)
            PlotGMDH(model, filename='best_gmdh_model', plot_model_name=True, view=False)
      
            expression=[]
            import sympy as sp
            sp.init_printing(forecolor='Yellow')
       
            print('\n'*10+'='*80+'\n GMDH Expression\n'+'='*80+'\n'*2)
            s=''
            sp.var(feature_names)
            for layer in model.layers:
                p=layer
                #print(p)
                print('-'*80,'\n')
                s+='# '+str(p.layer_index)+'\n'
                for neuron in layer: 
                    print(
                          neuron,"|",
                          #neuron.neuron_index, "|",
                          neuron.fw_size,"|",
                          neuron.ftype, "|",
                          neuron.u1_index, "|",
                          neuron.u2_index,"|",
                          )
                    inp=[None,None]
                    inp[0]=neuron.get_features_name(neuron.u1_index,)# feature_names, model.layers)
                    inp[1]=neuron.get_features_name(neuron.u2_index,)# feature_names, model.layers)
                    x=inp
                    #x=[None,None]
                    #x[0]=get_features_name(neuron,neuron.u1_index,)# feature_names, model.layers)
                    #x[1]=get_features_name(neuron,neuron.u2_index,)# feature_names, model.layers)
            
                    x=[i.split('=')[-1].split(',')[-1].replace(' ','') for i in inp]
                    print(x)
                    w=neuron.w
                    sp.var(['w'+str(i) for i in range(len(w))])
                    coeff=';'.join(['w'+str(i)+'='+str(w[i]) for i in range(len(w))])
                    coeff_dict={'w'+str(i):w[i] for i in range(len(w))}
                    print(w)
                    expr=neuron.get_short_name()
                    print(expr)
                    prev='prev_layer_model_'+str(neuron.model_index)
                    print('-'*4,end='\n')
                    
                    sp.var('u1,u2')
                    
                    ftype=neuron.__str__().split(' - ')[1]
                    s+='u1='+str(x[0])+';'+'u2='+str(x[1])+';\n'
                    prev=neuron.transfer(u1,u2,w)
                    #prev=neuron.transfer(sp.var(x[0]),sp.var(x[1]),w)
                    s+='prev_layer_model_'+str(neuron.model_index)+'='+str(prev)+'\n'
                   
                   
            s+='\noutput = prev_layer_model_0;\n'
            s+='#display(output); \n'
            print(s)
    
            with open("output.py", "w") as text_file:
                text_file.write(s)
              
            sp.var(feature_names)
            exec(open("output.py").read())
    
            y_pred=model.predict(X_test)
            y_true=y_test.T
            for i in range(len(X_test)):
                d=dict(zip(feature_names,X_test[i]))
                print(y_true[i],y_pred[i], output.subs(d))
            
            sys.exit()
                
        if uncertainty_calculation:
            n_outcomes=100_000
            data=np.random.uniform( low=X_test_.min(axis=0), high=X_test_.max(axis=0), size=(n_outcomes, X_test_.shape[1]) )
            #data=np.random.normal( loc=X_test_.mean(axis=0), scale=X_test_.std(axis=0), size=(n_outcomes, X_test_.shape[1]) )
            predict = reg.predict(data)
            median = np.median(predict)
            mad=np.abs(predict - median).mean()
            uncertainty = 100*mad/median
            print(k1,e,d, median, mad, n_features, uncertainty/n_features, uncertainty)
            dc={'Model':e, 'Case':d, 'No. features':n_features, 'Median':median, 
                'MAD':mad, 'Uncertainty':uncertainty, v_ref:aux[v_ref],'k':k1}
            unc_tab.append(dc)
        
            
            from sklearn.inspection import permutation_importance
            r = permutation_importance(reg, X_test_, y_test.ravel(),
                                    n_repeats=300,
                                    scoring='r2',
                                    random_state=0)
            fi=dict(zip(feature_names, r['importances_mean']))
            fi_tab.append(fi)
            print(k1,fi)
            fi['Model']=e
            fi['Case']=d
            
        # for i in r.importances_mean.argsort()[::-1]:
        #       if r.importances_mean[i] - 2 * r.importances_std[i] > 0:
        #           print(f"{feature_names[i]:<8}"
        #                 f"{r.importances_mean[i]:.3f}"
        #                 f" +/- {r.importances_std[i]:.3f}")        
        
        # importance = r.importances_mean
        # # summarize feature importance
        # for i,v in enumerate(importance):
        #  #print('Feature: %0d, Score: %.5f' % (i,v))
        #  print(f"{feature_names[i]:<8}" f"{r.importances_mean[i]:.3f}" f" +/- {r.importances_std[i]:.3f}") 
         
        # sys.exit()
        # import lime
        # from lime import lime_tabular
        # explainer = lime_tabular.LimeTabularExplainer(
        #     training_data=np.array(X_train),
        #     feature_names=feature_names,
        #     mode='regression'
        # )
        
        # exp = explainer.explain_instance(
        #     data_row=X_test[10], 
        #     predict_fn=reg.predict,
        # )
        
        # exp.show_in_notebook(show_table=True)
        
        #Feature importance (SHAP) 
        # import shap
        # ex = shap.KernelExplainer(reg.predict, X_train)
        # shap.initjs()
        # XX=X_train
        # shap_values = ex.shap_values(XX)
        # pl.figure(figsize=(4,4))
        # shap.summary_plot(shap_values, XX,plot_type="bar",plot_size=(3.5,3.5), show=False) 
        # pl.title(e)
        # pl.tick_params(axis='both',labelsize=14)
        # pl.xlabel('Feature Importance', fontsize=14)
        
        # fn='fi_'+e+'_'+d+'_'+o+'.png'
        # fn = re.sub('\^','', re.sub('\$','',fn))
        # fn = re.sub('\(','', re.sub('\)','',fn))
        # fn = re.sub(' ','_', re.sub('\/','',fn))
        # fn = re.sub('\\\\','', re.sub('x.','x',fn))
        # fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        # fn = fn.lower()
        # print(fn)
        # pl.savefig(fn, transparent=True, optimize=True,
        #            bbox_inches='tight', 
        #            dpi=300)
        # pl.show()
        
#%%
fn='uncertainty_table_mc'+'.tex'
fc='uncertainty_table_mc'+'.csv'
if uncertainty_calculation:
    fi_tab = pd.DataFrame(fi_tab)
    
    aux=fi_tab.drop(['Case'],axis=1).melt(id_vars=['Model'])
    
    sns.catplot( y='variable', x='value', kind='bar', hue='Model', data=aux)
    
    #fn='fi_table_mc'+'.tex'
    #fi_tab.to_latex(buf=fn, index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1], float_format="%.1f")
    #print(unc_tab)
    unc_tab = pd.DataFrame(unc_tab)
    unc_tab.to_csv(fc, index=False, sep=',', float_format='%.3f', encoding='utf-8')
    
#%%

if os.path.isfile(fc):
    unc_tab_ = pd.read_csv(fc)
    unc_tab_.dropna(inplace=True)
    for m in models_to_remove:
        unc_tab_ = unc_tab_[unc_tab_['Model'] != m]    
        
    unc_tab = unc_tab_ 
    print("File read successfully")
else:
    print(f"File not found: {fc}")
    pass
    
    
unc_tab.to_latex(buf=fn, index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1], float_format="%.1f")

unc_tab_mean=[]
unc_tab_mean_=[]
for (m,c),u1 in unc_tab.groupby(['Model','Case']):
    print(m,c)
    v=u1.groupby(['Model','Case']).agg('mean')
    w=u1.groupby(['Model','Case']).agg(fstat)
    unc_tab_mean.append({'Model':m, 'Case':c, 
                         'No. features':w['No. features'][0], 
                         'Median':w['Median'][0], 
                         'MAD':w['MAD'][0], 
                         'Uncertainty':w['Uncertainty'][0], 
                         v_ref:w[v_ref][0], 
                         })
    unc_tab_mean_.append({'Model':m, #'Case':c, 
                         'No. features':v['No. features'][0], 
                         'Median':v['Median'][0], 
                         'MAD':v['MAD'][0], 
                         'Uncertainty':v['Uncertainty'][0], 
                         v_ref:v[v_ref][0], 
                         })
unc_tab_mean_  = pd.DataFrame(unc_tab_mean_)
unc_tab_mean   = pd.DataFrame(unc_tab_mean)

#aux=unc_tab.to_latex(index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1], float_format="%.1f")
aux=unc_tab_mean.to_latex(index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1], float_format="%.1f")
tex_dic['unc_table'].append(aux)



# unc_tab=unc_tab[unc_tab['Case']!='Case 1']
unc_tab.index=[i for i in range(unc_tab.shape[0])]
unc_tab.sort_values('Case', inplace=True)

#unc_tab['case']=['FS' if 'FS' in t else 'C'+s.split(' ')[1] for s,t in zip(unc_tab['Case'],unc_tab['Model'])]
# #unc_tab['case']=['FS' if 'FS' in t else s for s,t in zip(unc_tab['Case'],unc_tab['Model'])]

pl.figure(figsize=(8,8))
p1=sns.relplot(x='Uncertainty', y=v_ref, hue='Model', size='No. features', 
                style='Model',
                col='Case',
                sizes=(10, 300),size_norm=(1,len(unc_tab['No. features'].unique())),
                data=unc_tab_, alpha=0.9,
                #palette='Oranges_r',
                )
# for line in range(0,unc_tab.shape[0]):
#       p1.ax.text(x=unc_tab['Uncertainty'][line]+0, y=unc_tab[v_ref][line], 
#               s=fmt(unc_tab['MAD'][line]),
#               horizontalalignment='left', size='large', color='black', 
#               weight='semibold', rotation=0)
     
fn = basename+'comparison_uncertainty_rmse'+'.png'
fn = re.sub('\^','', re.sub('\$','',fn))
fn = re.sub('\(','', re.sub('\)','',fn))
fn = re.sub(' ','_', re.sub('\/','',fn))
fn = re.sub('\\\\','', re.sub('x.','x',fn))
fn = re.sub('-','_', re.sub('\/','',fn)).lower()
fn = fn.lower()
#print(fn)
pl.savefig(fn, #transparent=True, optimize=True,
            bbox_inches='tight', 
            dpi=300)     
pl.show()

tex_dic['unc_fig'].append(fn)

#%%

# =============================================================================
# FUNÇÃO BOS (Balanced Optimization Score)
# =============================================================================
def bos_score(row,  weights=w, v_ref=v_ref):
    """
    BOS = 1 - (w_f * norm_features² + w_r * norm_rmse + w_u * norm_unc)
    MAIOR BOS = MELHOR modelo
    """
    max_features = df['No. features'].max()
    max_rmse = df[v_ref].max()
    max_unc = df['Uncertainty'].max()
    
    # Normalização [0,1]
    norm_features = (row['No. features'] / max_features) ** 2  # Penalização quadrática
    norm_rmse = row[v_ref] / max_rmse
    norm_uncertainty = row['Uncertainty'] / max_unc
    
    # Score balanceado (inverter para maior=melhor)
    cost = (weights[0] * norm_features + 
            weights[1] * norm_rmse + 
            weights[2] * norm_uncertainty)
    
    return 1 - cost  # Inverter: maior BOS = melhor



# =============================================================================
# VISUALIZAÇÃO: BARRAS HORIZONTAIS ORDENADAS
# =============================================================================

def plot_bos_ranking(df, weights=w,  v_ref=v_ref,figsize=(14, 9), save_path='bos_ranking'):
    """
    Plota ranking BOS com barras horizontais ordenadas
    
    Parameters:
    -----------
    df : pd.DataFrame - DataFrame com colunas ['Model', 'No_features', 'RMSE', 'Uncertainty']
    weights : list - [w_features, w_rmse, w_uncertainty] (default: [1/3,1/3,1/3])
    figsize : tuple - Tamanho da figura
    save_path : str - Prefixo para salvar arquivos
    
    Returns:
    --------
    fig : matplotlib.figure - Figura criada
    """
    # Calcular BOS com pesos fornecidos
    def bos_score(row, w=weights):
        max_f = df['No_features'].max()
        max_r = df[v_ref].max() 
        max_u = df['Uncertainty'].max()
        norm_f = (row['No_features'] / max_f) ** 2
        norm_r = row[v_ref] / max_r
        norm_u = row['Uncertainty'] / max_u
        return 1 - (w[0]*norm_f + w[1]*norm_r + w[2]*norm_u)
    
    df_plot = df.copy()
    df_plot['BOS'] = df_plot.apply(bos_score, axis=1)
    df_sorted = df_plot.sort_values('BOS', ascending=False).reset_index(drop=True)
    
    # Figura
    fig, ax = plt.subplots(figsize=figsize)
    
    # Cores gradiente (azul=melhor, amarelo=pior)
    colors = plt.cm.viridis(np.linspace(0, 1, len(df_sorted)))
    
    # Barras horizontais
    bars = ax.barh(range(len(df_sorted)), df_sorted['BOS'], 
                   color=colors, alpha=0.9, edgecolor='navy', 
                   linewidth=1.5, height=0.7)
    
    # Eixos e título dinâmico com pesos
    ax.set_yticks(range(len(df_sorted)))
    ax.set_yticklabels(df_sorted['Model'], fontweight='bold', fontsize=12)
    ax.set_xlabel('BOS Score (MAIOR = MELHOR)', fontsize=14, fontweight='bold', color='darkblue')
    ax.set_title(f'🏆 BOS Ranking\n'
                f'(w_f={weights[0]:.2f}×F² + w_r={weights[1]:.2f}×RMSE + w_u={weights[2]:.2f}×Uncertainty)', 
                fontsize=15, fontweight='bold', pad=25, color='darkgreen')
    
    # Grid
    ax.grid(axis='x', alpha=0.3, linestyle=':', color='gray')
    ax.set_xlim(0, 1.05)
    
    # Anotações nas barras
    for i, (bar, bos, rmse, model) in enumerate(zip(
        bars, df_sorted['BOS'], df_sorted['RMSE'], df_sorted['Model'])):
        
        # Texto BOS + RMSE
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                f'BOS={bos:.3f}\nRMSE={rmse:.1f}', 
                va='center', ha='left', fontweight='bold', fontsize=11, color='navy')
    
    # Highlight VENCEDOR
    vencedor_bar = bars[0]
    vencedor_bar.set_edgecolor('gold')
    vencedor_bar.set_linewidth(5)
    ax.text(0.98, 0.5, f'🏆 {df_sorted.iloc[0]["Model"]}', 
            transform=ax.transAxes, fontsize=16, fontweight='bold', 
            color='gold', ha='right', va='center',
            bbox=dict(boxstyle='round,pad=0.8', facecolor='darkorange', alpha=0.9))
    
    # Linha referência BOS=0.5
    ax.axvline(0.5, color='gray', linestyle='--', alpha=0.5, linewidth=2)
    
    plt.tight_layout()
    
    # Salvar automaticamente
    #plt.savefig(f'{save_path}.tiff', format='tiff', dpi=600, bbox_inches='tight')
    plt.savefig(f'{save_path}.png', dpi=300, bbox_inches='tight')
    
    return fig, df_sorted



print("\n🔬 SENSITIVITY ANALYSIS (different weights):")
weight_scenarios = [
    ('Balanced', [1/3, 1/3, 1/3]),
    (f'{v_ref} Priority', [0.2, 0.5, 0.3]),
    ('Stability', [0.2, 0.3, 0.5]),
    ('Parsimonious', [0.5, 0.3, 0.2])
]

df=unc_tab_mean_
df=df.round(3)

sensitivity = []
aux = df[['Model', 'No. features', 'Uncertainty', 'RMSE']]
for name, ww in weight_scenarios:
    df_temp = df.copy()
    df_temp['BOS'] = df_temp.apply(lambda row: bos_score(row, ww), axis=1)
    aux[name] = df_temp['BOS']
    top_model = df_temp.loc[df_temp['BOS'].idxmax(), 'Model']
    sensitivity.append({'Scenario': name, 'Top Model': top_model, 
                       'Winning BOS': df_temp['BOS'].max()})
    
sens_df = pd.DataFrame(sensitivity)
print(sens_df.to_markdown(index=False))

fn='features_auxiliary_results.tex'
aux.to_latex(fn, index=False,  escape=False, caption='Model Scores Across Weight Scenarios', label='tab:aux_scores')
tn=aux.to_latex(index=False,  escape=False, caption='Model Scores Across Weight Scenarios', label='tab:aux_scores')

tex_dic['faux_table'].append(tn)

fn='features_sensitivity_analysis.tex'
sens_df.to_latex(fn, index=False, caption='Sensitivity Analysis Results', label='tab:sensitivity')
tn=sens_df.to_latex(index=False, caption='Sensitivity Analysis Results', label='tab:sensitivity')
tex_dic['fsen_table'].append(tn)

    

#%%

def get_pareto_front(df, x_col, y_col):
    """Returns only points where lower is better for both X and Y."""
    # Sort primarily by X (Uncertainty) then Y (Metric)
    df_sorted = df.sort_values([x_col, y_col])
    pareto_points = []
    current_min_y = float('inf')
    
    for _, row in df_sorted.iterrows():
        # Only keep point if it improves upon the lowest Y seen so far
        if row[y_col] < current_min_y:
            pareto_points.append(row)
            current_min_y = row[y_col]
            
    return pd.DataFrame(pareto_points)

# 1. Filter the entire dataframe to ONLY include Pareto points per Case
# This removes all 'dominated' models from the visualization
pareto_only_df = unc_tab_.groupby('Case', group_keys=False).apply(
    lambda x: get_pareto_front(x, 'Uncertainty', v_ref)
)


# 2. Create the scatter plot for the Pareto points
# Note: height/aspect controls the size for relplot
p1 = sns.relplot(
    data=pareto_only_df, 
    x='Uncertainty', 
    y=v_ref, 
    hue='Model', 
    size='No. features', 
    style='Model',
    col='Case',
    kind='scatter',
    height=6, 
    aspect=1.1,
    sizes=(90, 500),
    alpha=0.9,
    edgecolor='black', # Adds definition to the Pareto points
    linewidth=1
)

# 3. Overlay the dashed Pareto line for each facet
for case_val, ax in p1.axes_dict.items():
    subset = pareto_only_df[pareto_only_df['Case'] == case_val]
    
    # We use ax.plot to connect the dots. 
    # Use ax.step(where='post') if you prefer a 'staircase' look.
    ax.plot(
        subset['Uncertainty'], 
        subset[v_ref], 
        color='gray', 
        linestyle='--', 
        linewidth=1.5, 
        alpha=0.6,
        zorder=0  # Put the line behind the markers
    )
    
    # Optional: Add a light grid for readability
    ax.grid(True, linestyle=':', alpha=0.5)

# 4. Final Formatting and Saving
p1.set_axis_labels("Uncertainty", f"{v_ref}")
p1.tight_layout()

# Save the figure
p1.savefig("comparison_uncertainty_rmse_pareto.png", dpi=300, bbox_inches='tight')


fn = basename+'comparison_uncertainty_rmse_pareto'+'.png'
fn = re.sub('\^','', re.sub('\$','',fn))
fn = re.sub('\(','', re.sub('\)','',fn))
fn = re.sub(' ','_', re.sub('\/','',fn))
fn = re.sub('\\\\','', re.sub('x.','x',fn))
fn = re.sub('-','_', re.sub('\/','',fn)).lower()
fn = fn.lower()
#print(fn)
p1.savefig(fn, #transparent=True, optimize=True,
            bbox_inches='tight', 
            dpi=300)     
pl.show()

tex_dic['unc_fig'].append(fn)

#sys.exit()    
#%%
v_ref = 'RMSE'
v_aux = 'R'
k = -1
err_tab=[]
for (e,d,o,p,), df in C.groupby(['Estimator','Dataset','Output','Phase',]):
  if p!='TRAIN':
  #if e!= ref_estimator:  
    #if '-FS' or 'BRF-' in e:
    #print ('='*80+'\n'+p+' - '+d+' - '+e+' - '+str(o)+'\n'+'='*80+'\n')
    
    k = df[v_ref].idxmin()
    aux = df.loc[k] 

    dataset=read_data_pfoa(target="Removal efficiency %",  test_size=0.3, dataset=aux['Dataset'].split('-')[-1], seed=aux['Seed'], plot=False)
    
    feature_names    = dataset['feature_names'   ]
    X_train          = dataset['X_train'         ]
    X_test           = dataset['X_test'          ]
    y_train          = dataset['y_train'         ]
    y_test           = dataset['y_test'          ]
    n_features       = dataset['n_features'      ]
    
    feature_names=list(feature_names)

    
    #ix=aux['y_pred']>0; unc_p,unc_t = aux['y_pred'][ix], aux['y_true'][ix]
    #unc_e = (np.log10(unc_p) - np.log10(unc_t))
    ix=aux['y_pred']>-1e12; unc_p,unc_t = aux['y_pred'][ix], aux['y_true'][ix]
    unc_e = ((unc_p) - (unc_t))
    unc_m=unc_e.mean()
    unc_s = np.sqrt(sum((unc_e - unc_m)**2)/(len(unc_e)-1))
    #pei95=fmt(10**(-unc_m-1.96*unc_s))+' to '+fmt(10**(-unc_m+1.96*unc_s))
    pei95=fmt((-unc_m-1.96*unc_s))+' to '+fmt((-unc_m+1.96*unc_s))
    
    #print(p+' - '+d+' - '+e+' - '+str(o), fmt(unc_m), fmt(unc_s), pei95 )
    sig = '+' if unc_m > 0 else ''
    dc={'Model':e, 'Case':d, 'MPE':sig+fmt(unc_m), 'WUB':'$\pm$'+fmt(unc_s), 'PEI95':pei95}
    err_tab.append(dc)


err_tab = pd.DataFrame(err_tab)
err_tab.sort_values('Case', inplace=True)

fn='uncertainty_table__models'+'.tex'
cpt='Caption to be inserted.'
err_tab.to_latex(buf=fn, index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1])
print(err_tab)

aux=err_tab.to_latex(index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1])
tex_dic['err_table'].append(aux)   
    
#sys.exit()
#%%
stations = C['Dataset'].unique()
stations.sort()
colors={}
kolors=['r', 'darkgreen', 'b', 'm',  'darkorange','c','y', 'olive',  'brown', 'darkslategray', ]
for i, j in zip(stations,kolors): 
    colors[i]=j


for type_plot in ['taylor', ]:
    for (d,o,p,), df in C.groupby(['Dataset','Output','Phase',]):
      if p!='TRAIN':
      #if e!= ref_estimator:  
        #if '-FS' or 'BRF-' in e:
        print ('='*80+'\n'+p+' - '+d+' - '+str(o)+'\n'+'='*80+'\n')
        ref=df.iloc[0]['y_true']    
        est=df['Estimator'].unique(); label=dict(zip(est,kolors[:len(est)]))
        n_estimators = len(df['Estimator'].unique())
        
        k=0
        pl.figure(figsize=[7.5,7.5])
        for e, df1 in df.groupby('Estimator'):    
            overlay='on' if k>0 else 'off'
            taylor_stats=[{'sdev':np.std(ref), 'crmsd':0, 'ccoef':1,  
                            'label':'Observation', 'bias':1, 'rmsd':0}]
            
            for i in range(len(df1)):
                pred=df1.iloc[i]['y_pred']
                ts=sm.taylor_statistics(pred,ref,'data')
                taylor_stats.append({'sdev':ts['sdev'][1], 'crmsd':ts['crmsd'][1], 
                                      'ccoef':ts['ccoef'][1],  'label':e, 
                                      'bias':sm.bias(pred, ref),
                                      'rmsd':sm.rmsd(pred, ref),                                 
                                      })
    
            taylor_stats = pd.DataFrame(taylor_stats)
            if type_plot=='taylor':
                sm.taylor_diagram(taylor_stats['sdev'].values, 
                              taylor_stats['crmsd'].values, 
                              taylor_stats['ccoef'].values,
                              markercolor =kolors[k], alpha = 0.00,
                              markerSize = 20, rmsLabelFormat='0:.2f',
                              colSTD='k', colRMS='k', colCOR='k',
                              overlay = overlay, 
                              markerLabel = label)
            elif type_plot=='target':
                sm.target_diagram(taylor_stats['bias'].values, 
                              taylor_stats['crmsd'].values, 
                              taylor_stats['rmsd'].values,
                              markercolor =kolors[k], alpha = 0.0,
                              markerSize = 4, circleLineSpec = 'k--',
                              #circles = [1000, 2000, 3000],
                              overlay = overlay, markerLabel = label)
            else:
                sys.exit('Plot type '+type_plot+' uNdefined')
                
            k+=1

        pl.title(d)             
        fn = basename+''+type_plot+'_diagram'+'__'+d+'__'+p+'__'+o+'.png'
        fn = re.sub('\^','', re.sub('\$','',fn))
        fn = re.sub('\(','', re.sub('\)','',fn))
        fn = re.sub(' ','_', re.sub('\/','',fn))
        fn = re.sub('\\\\','', re.sub('x.','x',fn))
        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        fn = fn.lower()
        print(fn)
        pl.savefig(fn, #transparent=True, optimize=True,
                   bbox_inches='tight', dpi=300)        
        pl.show()
    
# #sys.exit()
#%%
stations = C['Estimator'].unique()
stations.sort()
colors={}
for i, j in zip(stations,['r', 'darkgreen', 'b', 'm', 'c','y', 'olive',  'darkorange', 'brown', 'darkslategray', ]): 
    colors[i]=j
    
v_ref = 'RMSE'
v_aux = 'MAE'
k = -1



for (e,d,o,p,), df in C.groupby(['Estimator','Dataset','Output','Phase',]):
  if p!='TRAIN':
  #if e!= ref_estimator:  
    #if '-FS' or 'BRF-' in e:
    print ('='*80+'\n'+p+' - '+d+' - '+e+' - '+str(o)+'\n'+'='*80+'\n')
    
    k = df[v_ref].idxmin()
    aux = df.loc[k] 
    pl.figure(figsize=(4,4))
    ax = sns.regplot(x="y_true", y="y_pred", data=aux, ci=0.95, 
                      line_kws={'color':'black'}, 
                      scatter_kws={'alpha':0.85, 'color':colors[e], 's':100},
                      #label='WI'+' = '+fmt(aux['WI']),
                      label='R'+' = '+fmt(aux['R']),
                      #label='R$^2$'+' = '+fmt(aux['R$^2$']),
                      )
    #ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(left    = aux['y_true'].min(), right    = 1.1*aux['y_true'].max() )
    ax.set_ylim(bottom  = aux['y_true'].min(), top      = 1.1*aux['y_true'].max() )
    ax.set_title(d+' -- '+e+' ({\\bf '+p+'}) '+'\n'+v_ref+' = '+fmt(df[v_ref][k]))
    ax.set_title(d+' -- '+e+' ('+p+') '+'\n'+v_ref+' = '+fmt(df[v_ref][k])+', '+v_aux+' = '+fmt(df[v_aux][k]))
    ax.set_xlabel('Measured   '+aux['Output'])
    ax.set_ylabel('Predicted  '+aux['Output'])
    ax.set_yticklabels(labels=ax.get_yticks(), rotation=0)
    ax.set_xticklabels(labels=ax.get_xticks(), rotation=0)
    ax.set_aspect(1)
    ax.legend(frameon=False, markerscale=0, loc=0)
    fn = basename+'scatter'+'_bstmdl_'+'__'+e+'__'+d+'__'+p+'.png'
    fn = re.sub('\^','', re.sub('\$','',fn))
    fn = re.sub('\(','', re.sub('\)','',fn)) 
    fn = re.sub(' ','_', re.sub('\/','',fn))
    fn = re.sub('\\\\','', re.sub('x.','x',fn))
    fn = re.sub('-','_', re.sub('\/','',fn)).lower()
    fn = fn.lower()
    #print(fn)
    pl.savefig(fn, #transparent=True, optimize=True,
               bbox_inches='tight', dpi=300)
    
    tex_dic['bstmdlsct_fig'].append(fn)   

    pl.show()
#%%
# # variaton plots, hydrograms
# # https://seaborn.pydata.org/generated/seaborn.lineplot.html
# stations = C['Dataset'].unique()
# stations.sort()
# colors={}
# for i, j in zip(stations,['r', 'darkgreen', 'b', 'm', 'c','y', 'olive',  'darkorange', 'brown', 'darkslategray', ]): 
#     colors[i]=j
    
# v_ref = 'RMSE'
# v_aux = 'R'
# k = -1



# for (d,o,p,), df1 in C.groupby(['Dataset','Output','Phase',]):
#   if p!='TRAIN':
#   #if e!= ref_estimator:  
#     #if '-FS' or 'BRF-' in e:
#     print ('='*80+'\n'+p+' - '+d+' - '+' - '+str(o)+'\n'+'='*80+'\n')
    
#     tab_best_models=pd.DataFrame()
#     for e, df in df1.groupby('Estimator'):
#         k = df[v_ref].idxmin()
#         aux = df.loc[k] 
#         xrange=pd.date_range(start="2001-01-01", periods=len(aux['y_true']), freq="m", normalize=True)
#         xrange=range(len(aux['y_true']))
#         aux['Month']    = xrange
#         aux['Observed'] = aux['y_true']
#         aux['Predicted']= aux['y_pred']
#         print(e)
#         #tab_best_models['Case']=d
#         #tab_best_models['Month']=aux['Month']
#         tab_best_models['Observed']=aux['y_true']
#         tab_best_models[e]=aux['y_pred']
#         tab_best_models.index=aux['Month']
        
#         fn='table_best_models_'+'__'+d+'__'+p+'.csv'; fn=re.sub(' ','_',fn).lower()
#         tab_best_models.to_csv(path_or_buf=fn, sep=';', index=False)
#         tab_best_models.to_excel(fn.replace('.csv', '.xlsx'), sheet_name='Station 2 best results', index=False)
        
#         aux3=pd.DataFrame(np.c_[aux['y_true'],aux['y_pred'],], columns=['Observed', e], 
#                       index=xrange)   

#         #aux3['GEP2']=gep2
        
#         pl.figure()#figsize=(12,4))
#         id_var='Sample'
#         aux3[id_var]=aux3.index
#         target= o#'$Q_t$'

    
    
#         aux4=aux3.melt(id_vars=id_var)
#         aux4['Estimator']=aux4['variable']
#         aux4[target]=aux4['value']
#         ax=sns.lineplot(x=id_var, y=target, hue='Estimator',style='Estimator', data=aux4, markers=True, dashes=False, lw=2)
#         ax.legend(frameon=True, markerscale=0, loc=2, bbox_to_anchor=(1.01, 1.0))
#         ax.set_title(d+':'+e)
#         ax.set_title(d+' -- '+e+' ('+p+') '+' -- '+v_ref+' = '+fmt(df[v_ref][k])+', '+v_aux+' = '+fmt(df[v_aux][k]))
#         ax.grid()

#         fn = basename+'variation_'+'_bstmdl_'+e+'__'+d+'__'+p+'.png'
#         fn = re.sub('\^','', re.sub('\$','',fn))
#         fn = re.sub('\(','', re.sub('\)','',fn)) 
#         fn = re.sub(' ','_', re.sub('\/','',fn))
#         fn = re.sub('\\\\','', re.sub('x.','x',fn))
#         fn = re.sub('-','_', re.sub('\/','',fn)).lower()
#         fn = fn.lower()
#         #print(fn)
#         pl.savefig(fn, #transparent=False, optimize=True, 
#                    bbox_inches='tight', dpi=300)
            
#         tex_dic['bstmdlvar_fig'].append(fn)   

#         pl.show()  
#%%
# for (d,o,p,), df1 in C.groupby(['Dataset','Output','Phase',]):
#  if p!='TRAIN':
#   #if e!= ref_estimator:  
#    #if '-FS' or 'BRF-' in e:
#     print ('='*80+'\n'+p+' - '+d+' - '+' - '+str(o)+'\n'+'='*80+'\n')
    
#     for e, df in df1.groupby('Estimator'):
#         tab_model=pd.DataFrame()
#         for k in range(len(df)):
#             aux = df.iloc[k]
#             xrange=pd.date_range(start="2001-01-01", periods=len(aux['y_true']), freq="m", normalize=True)
#             aux['Month']    = xrange
#             aux['Observed'] = aux['y_true']
#             aux['Predicted']= aux['y_pred']
#             #tab_best_models['Case']=d
#             #tab_best_models['Month']=aux['Month']
#             tab_model['Observed']=aux['y_true']
#             tab_model['Run '+str(k)]=aux['y_pred']
#             tab_model.index=aux['Month']
            
#         fn='table_model_'+'__'+d+'__'+e+'.csv'; fn=re.sub(' ','_',fn).lower()
#         #tab_model.to_csv(path_or_buf=fn, sep=';', index=False)
#         tab_model.to_excel(fn.replace('.csv', '.xlsx'), sheet_name='Station 2 best results', index=False)
        
# #%% 
#     pl.figure(figsize=(12,4))
#     id_var='Year'

#     tab_best_models[id_var]=tab_best_models.index
#     target='$Q_t$'
    
#     aux2=tab_best_models.melt(id_vars=id_var)
#     aux2['Estimator']=aux2['variable']
#     aux2[target]=aux2['value']
#     ax=sns.lineplot(x=id_var, y=target, hue='Estimator', data=aux2,)
#     #ax.set_xlim(bottom  = aux2[id_var].min(), top      = 1.0*aux2[id_var].max() )
#     #ax.set_ylim(bottom  = aux2[target].min(), top      = 1.0*aux2[target].max() )
#     ax.legend(frameon=True, markerscale=0, loc=2, bbox_to_anchor=(1.01, 1.0))
#     ax.set_title(d)
#     ax.grid()

#     fn = basename+'variation_comparison_'+'_best_model_'+'__'+d+'__'+p+'.png'
#     fn = re.sub('\^','', re.sub('\$','',fn))
#     fn = re.sub('\(','', re.sub('\)','',fn)) 
#     fn = re.sub(' ','_', re.sub('\/','',fn))
#     fn = re.sub('\\\\','', re.sub('x.','x',fn))
#     fn = re.sub('-','_', re.sub('\/','',fn)).lower()
#     fn = fn.lower()
#     #print(fn)
#     pl.savefig(fn, transparent=False, optimize=True, bbox_inches='tight', dpi=300)
    
#     pl.show()
# #%%
# #for (p,e,d,o), df in C.groupby(['Phase','Estimator','Dataset','Output']):
# # if p!='TRAIN':
# #  if e!= ref_estimator:  
# #    print ('='*80+'\n'+d+' - '+e+' - '+str(o)+'\n'+'='*80+'\n')
# #    aux={}
# #    par = pd.DataFrame(list(df['Parameters']))
# #    if e=='ANN':
# #        par['Layer Sizes']=[len(j) for j in par['hidden_layer_sizes']]
# #        #g=sns.catplot(hue='activation', x='Layer Sizes', data=par, kind='count', aspect=0.618)
# #        g=sns.catplot(x='activation', hue='Layer Sizes', data=par, kind='count', aspect=0.618)
# #        for p in g.ax.patches:
# #                g.ax.annotate('{:.0f}'.format(p.get_height()),
# #                            (p.get_x()*1.0, p.get_height()+.1), fontsize=12)
# #        
# #    par.columns = [replace_names(i) for i in par.columns]
# #    if e!= 'ANN':
# #     for t in par: 
# #        print(d,e,o,t,type(par[t]), par[t].dtype)       
# #        if par[t].dtype=='float64' or par[t].dtype=='int64':
# #            #pl.figure(figsize=(1,4))
# #            g = sns.catplot(x=t, data=par, kind='box', orient='h', notch=0, )#palette='Oranges_r', )# width=0.1)
# #            xmin, xmax = g.ax.get_xlim()
# #            g.ax.set_xlim(left=0, right=xmax)
# #            g.ax.set_xlabel(d+' -- '+e+': Parameter '+t)
# #            g.fig.tight_layout()
# #            g.fig.set_figheight(0.50)
# #            pl.xticks(rotation=45)
# #            #g.ax.set_title(d+' - '+e)
# #            #xlabels = ['{:,.2g}'.format(x) for x in g.ax.get_xticks()/1000]
# #            #g.set_xticklabels(xlabels)
# #            pl.show()
# #        if par[t].dtype=='int64':
# #            par[t] = [ str(i) if type(i)==list or type(i)==tuple or i==None else i for i in par[t] ]
# #            #par[t] = [replace_names(j) for j in par[t]]
# #            g = sns.catplot(x=t, data=par, kind='count', palette=palette_color, aspect=0.618)
# #            ymin, ymax = g.ax.get_ylim()
# #            g.ax.set_ylim(bottom=0, top=ymax*1.1)
# #            pl.ylabel(u'Frequency')
# #            #if t=='n_hidden' or 'activation_func':    
# #            pl.xticks(rotation=90)               
# #            for p in g.ax.patches:
# #                g.ax.annotate('{:.0f}'.format(p.get_height()),
# #                            (p.get_x()*1.0, p.get_height()+.1), fontsize=16)
# #                
# #            pl.show()
# #            
# ##        elif type(par[t].values[0])==str: 
# ##            par[t] = [ str(i) if type(i)==list or type(i)==tuple or i==None else i for i in par[t] ]
# ##            par[t] = [replace_names(j) for j in par[t]]
# ##            g = sns.catplot(x=t, data=par, kind='count', palette=palette_color, aspect=0.618)
# ##            ymin, ymax = g.ax.get_ylim()
# ##            g.ax.set_ylim(bottom=0, top=ymax*1.1)
# ##            pl.ylabel(u'Frequency')
# ##            #if t=='n_hidden' or 'activation_func':    
# ##            pl.xticks(rotation=90)               
# ##            for p in g.ax.patches:
# ##                g.ax.annotate('{:.0f}'.format(p.get_height()),
# ##                            (p.get_x()*1.0, p.get_height()+.1), fontsize=12)
# #        else:
# #            pass
# #
# #        #pl.xlabel('')
# #        #pl.title(e+''+': '+replace_names(t), fontsize=16)
# #       # pl.show()
            
# #%%
# #for (e,o), df in C.groupby(['Estimator','Output']):
# #  if e!=ref_estimator:  
# #    print ('='*80+'\n'+e+' - '+o+'\n'+'='*80+'\n')
# #    aux={}
# #    par = pd.DataFrame(list(df['Parameters']))
# #    par=par.melt()
# #    par['variable'] = [replace_names(i) for i in par['variable'].values]
# #    #print(par)     
# #    for p1, df5 in par.groupby('variable'):
# #        if type(df5['value'].values[0])!=str and type(df5['value'].values[0])!=bool:
# #            kwargs={'capsize':0.05, 'ci':'sd', 'errwidth':1, 'dodge':True, 'aspect':2.5}
# #            fig=sns.catplot(x='variable', y='value', data=df5, kind='bar', **kwargs)
# #            fmt='%1.0f' if type(df5['value'].values[0])==int else '%2.3f'
# #            #fmt='%1.0f' if p1=='HL' else fmt
# #            for ax in fig.axes.ravel():
# #                for p in ax.patches:
# #                    ax.set_ylabel(p1); ax.set_xlabel('Day')
# #                    ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90)
# #                    ax.text(
# #                                p.get_x() + p.get_width()/3., 
# #                                1.001*p.get_height(), 
# #                                fmt % p.get_height(), 
# #                                fontsize=12, color='black', ha='center', 
# #                                va='bottom', rotation=90, #weight='bold',
# #                            )
# #        else:
# #            kwargs={'dodge':True, 'aspect':0.618}
# ##            fig=sns.catplot(data=df5,x='value', kind='count', **kwargs)   
# ##            for ax in fig.axes.ravel():
# ##                #ax.set_ylim([0, 1.06*ax.get_ylim()[1]])
# ##                #t=str(ax.get_title()); ax.set_ylabel(t)
# ##                #ax.set_title('')
# ##                s1,s2= ax.get_title().split('|')
# ##                ax.set_title(s2); ax.set_ylabel(s1) ; ax.set_xlabel('') 
# ##                for p in ax.patches:
# ##                    p.set_height( 0 if np.isnan(p.get_height()) else p.get_height() )
# ##                    ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90)
# ##                    ax.text(
# ##                                p.get_x() + p.get_width()/2., 
# ##                                1.001*p.get_height(), 
# ##                                '%1.0f' % p.get_height(), 
# ##                                fontsize=16, color='black', ha='center', 
# ##                                va='bottom', rotation=0, #weight='bold',
# ##                            )
# #
# #
# ##        pl.xlabel('Day'); pl.ylabel(p1) 
# ##        pl.title(s)
# #        
# ##        fn = basename+'_parameter_'+str(p1)+'_estimator_'+reg.lower()+'_'+'_distribution'+'.png'
# ##        #fig = ax.get_figure()
# ##        pl.savefig(re.sub('\\\\','',re.sub('\^','', re.sub('\$','',fn) ) ),  bbox_inches='tight', dpi=300)
# ##
# ##        pl.show()
# #    
# #%%
# n=[]
# for a in C['Active Variables']:
#     b=a.replace(' ','').split(',')
#     b=[replace_names(i) for i in b]
#     n.append(', '.join(b))

# C['Active Variables']=n    
# #%%    
# #from itertools import combinations
# #kind='count'
# #for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):  
# #  if p!= 'TRAIN':  
# #    if e!= ref_estimator:
# #      if '-FS' or 'BRF-' in e:         
# #        print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
# #        print('Number of sets: ','for ', e, ' = ', df['Active Variables'].unique().shape)
# #        kwargs={'edgecolor':"k", 'alpha':0.95, 'dodge':True, 'aspect':1.618, 'legend':None, } if kind=='count' else None
# #        n=[]
# #        for a in df['Active Variables']:
# #            for i in a.replace(' ','').split(','):
# #                #v=i.replace(' ','')
# #                #n.append(replace_names(v))
# #                n.append(i)
# #        
# #        n=[]
# #        for a in df['Active Variables']:
# #            b=a.replace(' ','').split(',')
# #            #b=[replace_names(i) for i in b]
# #            for k in range(len(b)):
# #                for i in combinations(b,k+1):
# #                    n.append({'set':', '.join(i), 'order':k+1, 'count':1})
# #
# #        P=pd.DataFrame(data=n)
# #        Q=P.groupby(['set']).agg(np.sum)
# #        Q.sort_values(by='count', axis=0, ascending=False, inplace=True)
# #
# #        for order, dfo in P.groupby(['order']):
# #            g=sns.catplot(x='set', data=dfo, kind='count',
# #                          order = dfo['set'].value_counts().index,
# #                          aspect=3,
# #                          #**kwargs,
# #                          )
# #            g.ax.set_xticklabels(labels=g.ax.get_xticklabels(),rotation=90)
# #            g.ax.set_title(e+': Order = '+str(order))
# #            pl.show()
                    
#%%
kind='count'
for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):
  if p== 'TRAIN':
    #if e!= ref_estimator:
      if '-FS' or 'BRF-' in e:
        print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
        kwargs={'edgecolor':"k", 'alpha':0.95, 'dodge':True, 'aspect':1.618, 'legend':None, } if kind=='count' else None
        n=[]
        for a in df['Act. Var.']:
            for i in a.replace(' ','').split(','):
                #v=i.replace(' ','')
                #n.append(replace_names(v))
                n.append(i)

        #n = [replace_names(i) for i in n]
        P=pd.DataFrame(data=n, columns=['Variable'])
        P['count']=1
        g=sns.catplot(x='Variable', data=P, kind='count',
                      order = P['Variable'].value_counts().index,
                      #palette='Oranges_r',
                      **kwargs, 
                      )
        #g.set_xticklabels(labels=g.ax.get_xticklabels(), rotation=90)
        g.ax.legend(title=e)#labels=[e])
        fmtx='%d'
        for ax in g.axes.ravel():
            ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90)
            ax.set_ylabel('Count')
            ax.set_xlabel('Feature')
            if kind=='count':
                #ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
                #ax.set_xlabel('Day'); #ax.set_ylabel(m);
                _h=[patch.get_height() for patch in ax.patches]

                _h=np.array(_h)
                _h=_h[~np.isnan(_h)]
                _h_max = np.max(_h)
                for patch in ax.patches:
                    _h= 0 if np.isnan(patch.get_height()) else patch.get_height()
                    patch.set_height(_h)
                    ax.text(
                            x=patch.get_x() + patch.get_width()/2.,
                            #y=1.04*patch.get_height(),
                            y=0.02*_h_max+patch.get_height(),
                            s=fmtx % patch.get_height() if patch.get_height()>0 else None,
                            #fontsize=16,
                            color='black', ha='center',
                            va='bottom', rotation=90, weight='bold',
                            )

        fn = basename+'active_features_distribution_'+e+'__'+kind+'.png'
        fn = re.sub('\^','', re.sub('\$','',fn))
        fn = re.sub('\(','', re.sub('\)','',fn))
        fn = re.sub(' ','_', re.sub('\/','',fn))
        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        #print(fn)
        pl.savefig(fn,  bbox_inches='tight', dpi=300)

        pl.show()
        tex_dic['actvar_fig'].append(fn)   

        #--
#%%
kind='count'
for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):
  if p!= 'TRAIN':
    #if e!= ref_estimator:
      if '-FS' or 'BRF-' in e:
        print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
        kwargs={'edgecolor':"k", 'alpha':0.95, 'dodge':True, 'aspect':1.618, 'legend':None, } if kind=='count' else None
        n=[]
        #for a in df['Active Features']:
        var_set='Act. Var.'
        #var_set='Active Features'
        for a in df[var_set]:            
            for i in a.replace(' ','').split(','):
                #v=i.replace(' ','')
                #n.append(replace_names(v))
                n.append(i)

        #n = [replace_names(i) for i in n]
        P=pd.DataFrame(data=n, columns=['Variable'])
        P['count']=1
        g=sns.catplot(x='Variable', data=P, kind='count',
                      order = P['Variable'].value_counts().index,
                      color='orange', 
                      #palette='Oranges_r',
                      **kwargs, 
                      )
        #g.set_xticklabels(labels=g.ax.get_xticklabels(), rotation=90)
        g.ax.legend(title=e, fontsize='x-large', frameon=True)#labels=[e])
        fmtx='%d'
        for ax in g.axes.ravel():
            ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90)
            ax.set_ylabel('Count')
            ax.set_xlabel('Input variable')
            if kind=='count':
                #ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
                #ax.set_xlabel('Day'); #ax.set_ylabel(m);
                _h=[patch.get_height() for patch in ax.patches]

                _h=np.array(_h)
                _h=_h[~np.isnan(_h)]
                _h_max = np.max(_h)
                for patch in ax.patches:
                    _h= 0 if np.isnan(patch.get_height()) else patch.get_height()
                    patch.set_height(_h)
                    ax.text(
                            x=patch.get_x() + patch.get_width()/2.,
                            #y=1.04*patch.get_height(),
                            y=0.02*_h_max+patch.get_height(),
                            s=fmtx % patch.get_height() if patch.get_height()>0 else None,
                            #fontsize=16,
                            color='black', ha='center',
                            va='bottom', rotation=90, weight='bold',
                            )

        fn = basename+'actvar_dist_'+e+'_'+kind+'.png'
        fn = re.sub('\^','', re.sub('\$','',fn))
        fn = re.sub('\(','', re.sub('\)','',fn))
        fn = re.sub(' ','_', re.sub('\/','',fn))
        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        #print(fn)
        pl.savefig(fn,  bbox_inches='tight', dpi=300)        
        pl.show()
        tex_dic['actvar_fig'].append(fn)   

        #--
#%%
kind='box'
vs_tab=[]
for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):  
  if p!= 'TRAIN':  
    #if e!= ref_estimator:
      if ('-FS' or 'BRF-') in e:
        print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
        df['Active Features'] = ["$"+i.replace('$','')+"$" for i in df['Active Features']]
        
        for vs, df1 in df.groupby('Active Features'):
        #for vs, df1 in df.groupby('Active Features'):            
            l={'Estimator':e, 'No. Var.':df1['No. Var.'].unique()[0], 'Var. Set':vs, 
               #'Phase':p, 'Dataset':d, 'Output':o,
               'Ocurrences':len(df1),
               }
            for m in metrics:
                l[m]=fstat(df1[m])
            vs_tab.append(l)
            
        kind='count'
        kwargs={'edgecolor':"k", 'alpha':0.95, 'dodge':True, 'aspect':1.2, 'legend':None, } if kind=='count' else None
        #- g=sns.catplot(x='Act. Var.', col='Estimator', hue='Phase', data=df, 
        #-                         #order=ds, hue_order=hs, 
        #-                         kind=kind, sharey=False, 
        #-                         order = df['Act. Var.'].value_counts().index,
        #-                         #col_wrap=2, palette=palette_color_1,
        #-                         **kwargs,
        #-                         )                    
        g=sns.catplot(y='Act. Var.', col='Estimator', hue='Phase', data=df, 
                                #order=ds, hue_order=hs, 
                                kind=kind, sharey=False, 
                                order = df['Act. Var.'].value_counts().index,
                                #col_wrap=2, palette=palette_color_1,
                                palette='Oranges_r',
                                **kwargs,
                                )                    
        # #g.despine(left=True)
        # #g.ax.legend(title=e)#labels=[e])
        # fmtx='%d''-FS' or 'BRF-' i
        # for ax in g.axes.ravel():
        #     ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90)
        #     #-ax.set_xlabel('Active Features')
        #     #-ax.set_ylabel('Count')
        #     if kind=='count':
        #         #ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
        #         #ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
        #         #ax.set_xlabel('Day'); #ax.set_ylabel(m);
        #         _h=[]
        #         for patch in ax.patches:
        #             _h.append(patch.get_height())
                 
        #         _h=np.array(_h)
        #         _h=_h[~np.isnan(_h)]
        #         _h_max = np.max(_h)
        #         for patch in ax.patches:
        #             _h= 0 if np.isnan(patch.get_height()) else patch.get_height()
        #             patch.set_height(_h)                
        #             ax.text('-FS' or 'BRF-' i
        #                     y=patch.get_width(), 
        #                     x=_h,
                            
        #                     #-x=patch.get_x() + patch.get_width()/2., 
        #                     #-#y=1.04*patch.get_height(), 
        #                     #-y=0.02*_h_max+patch.get_height(), 
        #                     s=fmtx % patch.get_height() if patch.get_height()>0 else None, 
        #                     #fontsize=16, 
        #                     color='black', ha='center', 
        #                     va='bottom', rotation=90, weight='bold',
        #                     )
            #pl.legend(bbox_to_anchor=(-0.00, 1.2), loc=10, borderaxespad=0., ncol=n_estimators, fontsize=16, ) 
            #pl.legend(bbox_to_anchor=(0.80, 0.8), loc=10, ncol=n_estimators, borderaxespad=0.,)
            
        fn = basename+'300dpi_active_features_sets'+'_'+e+'__'+kind+'.png'
        fn = re.sub('\^','', re.sub('\$','',fn))
        fn = re.sub('\(','', re.sub('\)','',fn))
        fn = re.sub(' ','_', re.sub('\/','',fn))
        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        #print(fn)
        pl.savefig(fn,  bbox_inches='tight', dpi=300)
        tex_dic['actvar_fig'].append(fn)   

        pl.show()

if len(vs_tab)>0:
    vs_tab = pd.DataFrame(vs_tab)
    vs_tab = vs_tab.sort_values(by=['Estimator', 'No. Var.', 'R'], axis=0, ascending=True)


#%%


# #kind='count'
# #for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):  
# #  if p!= 'TRAIN':  
# #    if e!= ref_estimator:
# #      if '-FS' or 'BRF-' in e:
# #        print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
# #        kwargs={'edgecolor':"k", 'alpha':0.95, 'dodge':True, 'aspect':1.618, 'legend':None, } if kind=='count' else None
# #        n=[]
# #        for a in df['Active Variables']:
# #            for i in a.replace(' ','').split(','):
# #                #v=i.replace(' ','')
# #                #n.append(replace_names(v))
# #                n.append(i)
# #                
# #        #n = [replace_names(i) for i in n]
# #        P=pd.DataFrame(data=n, columns=['Variable'])
# #        P['count']=1
# #        g=sns.catplot(y='Variable', data=P, kind='count',
# #                      order = P['Variable'].value_counts().index,
# #                      **kwargs,
# #                      )
# #        #g.set_xticklabels(labels=g.ax.get_xticklabels(), rotation=90)
# #        g.ax.legend(title=e)#labels=[e])
# #        fmtx='%d'
# #        for ax in g.axes.ravel():
# #            #ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90)
# #            ax.set_xlabel('Count')
# #            ax.set_ylabel('Feature')
# #            if kind=='count':
# #                #ax.set_xlim([0, 1.21*ax.get_xlim()[1]])
# #                #ax.set_xlabel('Day'); #ax.set_ylabel(m);
# #                _h=[patch.get_width() for patch in ax.patches]
# #                 
# #                _h=np.array(_h)
# #                _h=_h[~np.isnan(_h)]
# #                _h_max = np.max(_h)
# #                for patch in ax.patches:
# #                    __h= 0 if np.isnan(patch.get_width()) else patch.get_width()
# #                    patch.set_width(__h)                
# #                    ax.text(
# #                            y=patch.get_y() + 0.7*patch.get_height(), 
# #                            #y=1.04*patch.get_height(), 
# #                            x=_h_max*0.02+patch.get_width(), 
# #                            s=fmtx % patch.get_width() if patch.get_width()>0 else None, 
# #                            #fontsize=16, 
# #                            color='black', ha='left', 
# #                            va='bottom', rotation=0, weight='bold',
# #                            )
# #            
# #        fn = basename+'active_features_distribution_'+e+'__'+kind+'_h.png'
# #        fn = re.sub('\^','', re.sub('\$','',fn))
# #        fn = re.sub('\(','', re.sub('\)','',fn))
# #        fn = re.sub(' ','_', re.sub('\/','',fn))
# #        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
# #        #print(fn)
# #        pl.savefig(fn,  bbox_inches='tight', dpi=300)
# #                
# #        pl.show()
#         #--            
#%%
kind='box'
for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):  
  if p== 'TRAIN':  
    #if e!= ref_estimator:
      if ('-FS' or 'BRF-') in e:
        print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
        kind='count'
        kwargs={'edgecolor':"k", 'alpha':0.95, 'dodge':True, 'aspect':1.2, 'legend':None, } if kind=='count' else None
        g=sns.catplot(x='Active Variables', col='Estimator', hue='Phase', data=df, 
                                #order=ds, hue_order=hs, 
                                kind=kind, sharey=False, 
                                order = df['Active Variables'].value_counts().index,
                                #col_wrap=2, palette=palette_color_1,
                                palette='Oranges_r',
                                **kwargs,
                                )                    
        #g.despine(left=True)
        #g.ax.legend(title=e)#labels=[e])
        fmtx='%d'
        for ax in g.axes.ravel():
            ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90)
            ax.set_xlabel('Active Features')
            ax.set_ylabel('Count')
            if kind=='count':
                #ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
                #ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
                #ax.set_xlabel('Day'); #ax.set_ylabel(m);
                _h=[]
                for patch in ax.patches:
                    _h.append(patch.get_height())
                 
                _h=np.array(_h)
                _h=_h[~np.isnan(_h)]
                _h_max = np.max(_h)
                for patch in ax.patches:
                    _h= 0 if np.isnan(patch.get_height()) else patch.get_height()
                    patch.set_height(_h)                
                    ax.text(
                            x=patch.get_x() + patch.get_width()/2., 
                            #y=1.04*patch.get_height(), 
                            y=0.02*_h_max+patch.get_height(), 
                            s=fmtx % patch.get_height() if patch.get_height()>0 else None, 
                            #fontsize=16, 
                            color='black', ha='center', 
                            va='bottom', rotation=90, weight='bold',
                            )
            #pl.legend(bbox_to_anchor=(-0.00, 1.2), loc=10, borderaxespad=0., ncol=n_estimators, fontsize=16, ) 
            #pl.legend(bbox_to_anchor=(0.80, 0.8), loc=10, ncol=n_estimators, borderaxespad=0.,)
            
        fn = basename+'active_features_sets'+'_'+e+'__'+kind+'.png'
        fn = re.sub('\^','', re.sub('\$','',fn))
        fn = re.sub('\(','', re.sub('\)','',fn))
        fn = re.sub(' ','_', re.sub('\/','',fn))
        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        #print(fn)
        pl.savefig(fn,  bbox_inches='tight', dpi=300)
                
        pl.show()

#%%
# kind='box'
# for (p,d,o), df in C.groupby(['Phase','Dataset','Output']):
#   #df = df[df['Estimator']!=ref_estimator]  
#   if p!= 'TRAIN':
#       if len(df)>0:
#         print (p+'\t'+d+'\t\t'+'\t'+str(len(df)))
#         kind='count'
#         kwargs={'edgecolor':"k", 'alpha':0.95, 'dodge':True, 'aspect':1.2, 'legend':None, } if kind=='count' else None
#         g=sns.catplot(x='Active Variables', col='Estimator', hue='Phase', data=df, 
#                                 #order=ds, hue_order=hs, 
#                                 kind=kind, sharey=False, 
#                                 order = df['Active Variables'].value_counts().index,
#                                 #col_wrap=2, palette=palette_color_1,
#                                 **kwargs,
#                                 )                    
#         #g.despine(left=True)
#         #g.ax.legend(title=e)#labels=[e])
#         fmtx='%d'        
#         for ax in g.axes.ravel():
#             xticklabels=[]
#             for xticklabel, patch in zip(ax.get_xticklabels(),ax.patches):
#                 print(patch.get_height(), xticklabel)
#                 if patch.get_height()>0:
#                     xticklabels.append(xticklabel)
            
#             ax.set_xticklabels(labels=xticklabels,rotation=90)
#             ax.set_xlabel('Active Features')
#             ax.set_ylabel('Count')
#             if kind=='count':
#                 #ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
#                 #ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
#                 #ax.set_xlabel('Day'); #ax.set_ylabel(m);
#                 _h=[]
#                 for patch in ax.patches:
#                     _h.append(patch.get_height())
                 
#                 _h=np.array(_h)
#                 _h=_h[~np.isnan(_h)]
#                 _h_max = np.max(_h)
#                 for patch in ax.patches:
#                     _h= 0 if np.isnan(patch.get_height()) else patch.get_height()
#                     patch.set_height(_h)                
#                     ax.text(
#                             x=patch.get_x() + patch.get_width()/2., 
#                             #y=1.04*patch.get_height(), 
#                             y=0.02*_h_max+patch.get_height(), 
#                             s=fmtx % patch.get_height() if patch.get_height()>0 else None, 
#                             #fontsize=16, 
#                             color='black', ha='center', 
#                             va='bottom', rotation=90, weight='bold',
#                             )
#             #pl.legend(bbox_to_anchor=(-0.00, 1.2), loc=10, borderaxespad=0., ncol=n_estimators, fontsize=16, ) 
#             #pl.legend(bbox_to_anchor=(0.80, 0.8), loc=10, ncol=n_estimators, borderaxespad=0.,)
#             #pl.legend()
            
#         fn = basename+'active_features_sets'+'_'+e+'__'+kind+'.png'
#         fn = re.sub('\^','', re.sub('\$','',fn))
#         fn = re.sub('\(','', re.sub('\)','',fn))
#         fn = re.sub(' ','_', re.sub('\/','',fn))
#         fn = re.sub('-','_', re.sub('\/','',fn)).lower()
#         #print(fn)
#         pl.savefig(fn,  bbox_inches='tight', dpi=300)
                
#         pl.show()

#%%
# collect average number of variables
num_var_dataset=[]
for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):
  if p== 'TRAIN':  
  #if e!= ref_estimator:
      if ('-FS' or 'BRF-') in e:
         for k in range(len(df)):
             aux=df.iloc[k]
             n_var=len(aux['Active Variables'].replace(' ','').split(','))
             dic={#'Phase':p, 
                  'Estimator':e, 
                  'Dataset':d,
                  'Total No. Variables':n_var,
                  }
             num_var_dataset.append(dic)

if len(num_var_dataset)>0:
    num_var_dataset=pd.DataFrame(num_var_dataset)#.drop_duplicates()
    #num_var_dataset=dict(num_var_dataset.values)
    
    num_var_dataset[['Total No. Variables']].value_counts().plot(kind='bar')

#%%
# var_table=[]
# for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):
#   if p== 'TRAIN':  
#   #if e!= ref_estimator:
#       if ('-FS' or 'BRF-') in e:
#         #print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
        
#         for k in range(len(df)):
#             aux=df.iloc[k]
#             n_var=len(aux['Active Variables'].replace(' ','').split(','))
#             dic={'Phase':p, 'Dataset':d, 'Estimator':e, 'No. Selected Variables':n_var,
#                  'Total no. Variables':num_var_dataset[d], }
#             var_table.append(dic)


# var_table=pd.DataFrame(var_table)
      
# sel_var_table_std=var_table.groupby(['Phase','Estimator','Dataset',]).agg(np.std)
# sel_var_table_mean=var_table.groupby(['Phase','Estimator','Dataset',]).agg(np.mean)
# sel_var_table_mean['Std. no. Selected Variables']=sel_var_table_std['No. Selected Variables'].values
# print(sel_var_table_mean)

# fn='sel_var_table_mean.tex'
# cpt='Average number os selected features'
# sel_var_table_mean.to_latex(buf=fn, index=True, escape=False, label=fn, caption=cpt,)

#%%
for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):
  if p!= 'TRAIN':  
  #if e!= ref_estimator:
      if ('-FS' or 'BRF-') in e:
        print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
        #aux={}
        #epar = pd.DataFrame(list(df['Parameters']))
        for kind in ['bar',]:
            for m in metrics:
                kwargs={'edgecolor':"k", 'capsize':0.05, 'alpha':0.95, 'ci':'sd', 'errwidth':1, 'dodge':True, 'aspect':3.0618, 'legend':None, } if kind=='bar' else {'notch':0, 'ci':'sd','aspect':1.0618,}
        #        sns.catplot(x='Dataset', y='R$^2$', data=C, hue='Phase', kind='bar', col='Estimator')
        #        g=sns.catplot(x='Dataset', y=m, col='Estimator', data=C, 
        #                       kind=kind, sharey=False, hue='Phase', 
        #                       **kwargs,);
        #        g=sns.catplot(col='Dataset', y=m, hue='Estimator', data=C, 
        #                       kind=kind, sharey=False, x='Phase', 
        #                       **kwargs,);
                if kind=='bar':
                    g=sns.catplot(x='Active Variables', y=m, hue='Estimator', row='Phase', data=df, 
                                #order=ds, hue_order=hs, 
                                kind=kind, sharey=False,  
                                #col_wrap=2, palette=palette_color_1,
                                palette='Oranges_r',
                                **kwargs,)                    
                else:
                    pass
                
                #g.despine(left=True)
                fmtx='%2.3f'
                for ax in g.axes.ravel():
                    ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90)
                    if kind=='bar':
                        ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
                        #ax.set_xlabel('Day'); #ax.set_ylabel(m);
                        _h=[]
                        for p in ax.patches:
                            _h.append(p.get_height())
                         
                        _h=np.array(_h)
                        _h=_h[~np.isnan(_h)]
                        _h_max = np.max(_h)
                        for p in ax.patches:
                            _h= 0 if np.isnan(p.get_height()) else p.get_height()
                            p.set_height(_h)                
                            ax.text(
                                    x=p.get_x() + p.get_width()/4., 
                                    #y=1.04*p.get_height(), 
                                    y=0.02*_h_max+p.get_height(), 
                                    s=fmtx % p.get_height() if p.get_height()>0 else None, 
                                    #fontsize=16, 
                                    color='black', ha='center', 
                                    va='bottom', rotation=90, weight='bold',
                                    )
                    #pl.legend(bbox_to_anchor=(-0.00, 1.2), loc=10, borderaxespad=0., ncol=n_estimators, fontsize=16, ) 
                    pl.legend(bbox_to_anchor=(0.80, 1.0), loc=10, ncol=n_estimators, borderaxespad=0.,)
                    
                fn = basename+'active_features'+'_metric_'+m.lower()+'_'+kind+'.png'
                fn = re.sub('\^','', re.sub('\$','',fn))
                fn = re.sub('\(','', re.sub('\)','',fn))
                fn = re.sub(' ','_', re.sub('\/','',fn))
                fn = re.sub('-','_', re.sub('\/','',fn)).lower()
                #print(fn)
                pl.savefig(fn,  bbox_inches='tight', dpi=300)
                        
                pl.show()

#%%
# to = './'
# fr = '"/home/goliatt/Dropbox/Apps/Overleaf/[ICCSA 2021] Machine Learning Approaches for Estimating Total Organic Carbon/img/"'

# fg=[
#     'zhao_heatmap_correlation.png',
#     'eml__radarchart_train_yudongnan_toc.png',
#     'eml___comparison_datasets_table_yudongnan_train.tex',
#     'eml__comparison_uncertainty_rmse.png',
#     'eml__taylor_diagram__yudongnan__train__toc.png',
#     ]
# f1=glob.glob('eml__comparison_datasets_parameters___*')
# f2=[]
# for i in range(len(f1)):
#     x=f1[i]
#     if 'scaler' not in x:
#         f2.append(x)
        
# fg+= f2

# for f in fg:
#     cmd='cp -v '+f+' '+fr
#     os.system(cmd)
    
#%%    

# remove duplicates fom dic
for k in tex_dic.keys():
    x = tex_dic[k]
    v=list(dict.fromkeys(x))
    tex_dic[k]=v

basetex=tex_dic['dir'][0]; 
os.system('mkdir  -p '+basetex)    

baseimg='img/'
os.system('mkdir  -p '+basetex+baseimg)    

tex =""
tex+='''
\\documentclass[a4paper,10pt]{article}
\\usepackage[utf8]{inputenc}
\\usepackage{booktabs}
\\usepackage{graphicx}
\\usepackage{tabularx}
\\usepackage{algorithm2e}
\\usepackage{amsmath,mathptmx,amssymb}
\\usepackage{bm}
\\usepackage{algorithm2e}
\\usepackage[sort,comma]{natbib}
\\usepackage[bookmarksnumbered=true]{hyperref} 
\\hypersetup{
    colorlinks = true,
    linkcolor = blue,
    anchorcolor = blue,
    citecolor = blue,
    filecolor = blue,
    urlcolor = blue
    }
    
%opening
\\title{}
\\author{}
\\date{}

\\begin{document}

\\maketitle

\\begin{abstract}

\\end{abstract}


%----------------------------------------------------------------
\\section{Introduction}
%----------------------------------------------------------------

\\subsection{Research background}
\\subsection{Literature review}
\\subsection{Research motivation}
\\subsection{Research objectives}

 
%----------------------------------------------------------------
\\section{Modeling approach}
%----------------------------------------------------------------


%----------------------------------------------------------------
\\section{Results and discussion}
%----------------------------------------------------------------

'''


for k in tex_dic.keys():
    print(k)
    x = tex_dic[k]
            
    if 'table' in k:
        if len(x)>0:                        
            u ='\n\n'
            for f in x:
                u+=f
                
            tex+=u

    if 'fig' in k:
        if len(x)>0:
                        
            u ='\n\n'
            u +='\\begin{figure}[!htb] \\centering'+'\n'
            for f in x:
                u+='\\includegraphics[width=0.4\\linewidth]{./img/'+f+'}'+'\n'
                os.system('cp  '+f+' '+basetex+baseimg)
    
            u+='\\caption{\\label{fig:'+f.replace('.png','')+'}'+' To be inserted.}'+'\n'
            u+='\\end{figure}'+'\n'*1                        
            tex+=u
            
    
tex+='''

%----------------------------------------------------------------
\\section{Conclusion}
%----------------------------------------------------------------


%----------------------------------------------------------------
\\bibliographystyle{apalike}
\\bibliography{references}
%----------------------------------------------------------------


\\end{document}
'''

tex=tex.replace('toprule','hline').replace('bottomrule','hline').replace('midrule','hline')

with open(basetex+"main.tex", "w") as text_file:
    text_file.write(tex)
    
#%%    
os.system('mkdir -p img; mv *.png img')
os.system(f'cp -rf img {basetex}')

#%%