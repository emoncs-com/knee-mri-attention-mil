import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Rectangle
OUT='figures/'
C=['#257de0','#f47230','#00b894','#f2a600','#8e44ad']; TXT='#222222'; GRID='#e6e6e6'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#999999','axes.labelcolor':TXT,'xtick.color':TXT,'ytick.color':TXT,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'savefig.bbox':'tight'})
def grid(ax): ax.yaxis.grid(True,color=GRID,lw=0.6); ax.set_axisbelow(True)
def bars(ax,groups,series,vals,ylim,fmt='{:.3f}',w=0.18,errs=None,fs=6.5):
    x=np.arange(len(groups)); n=len(series)
    for i,s in enumerate(series):
        xs=x+(i-(n-1)/2)*(w+0.02); v=np.array(vals[i],float); kw={}
        if errs is not None: kw=dict(yerr=errs[i],capsize=2,error_kw=dict(lw=0.8,ecolor='#555555'))
        ax.bar(xs,v,w,color=C[i],label=s,edgecolor='white',linewidth=1,**kw)
        if errs is None:
            for xx,vv in zip(xs,v): ax.text(xx,vv+0.01*(ylim[1]-ylim[0]),fmt.format(vv),ha='center',va='bottom',fontsize=fs,rotation=90 if n>3 else 0,color=TXT)
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylim(*ylim); grid(ax)
# ---------- black-and-white method diagrams ----------
def bwfig(w,h,xl,yl):
    fig,ax=plt.subplots(figsize=(w,h)); ax.axis('off'); ax.set_xlim(0,xl); ax.set_ylim(0,yl); return fig,ax
def box(ax,x,y,w,h,t,lw=0.9,fs=7,dash=False):
    ax.add_patch(Rectangle((x,y),w,h,fc='white',ec='black',lw=lw,ls='--' if dash else '-')); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color='black')
def arr(ax,x1,y1,x2,y2): ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='-|>',color='black',lw=0.8))
# workflow
fig,ax=bwfig(7.2,4.2,100,58)
box(ax,0,44,22,10,'Data\nMRNet (1,130 + 120)\nfastMRI+ (721 vol.)\nKneeMRI (736 vol.)')
box(ax,26,44,20,10,'Audit and fixed\nsplits (notebook 01)\nno leakage')
box(ax,50,44,22,10,'Preprocessing\nclip 99.5%, min-max,\n224×224, ImageNet\nnormalisation')
box(ax,76,44,24,10,'Feature cache\n(frozen ResNet-18,\nDINOv2-S)')
arr(ax,22,49,26,49); arr(ax,46,49,50,49); arr(ax,72,49,76,49)
box(ax,0,24,30,12,'Exam-level models\nE1–E3 frozen features\nE10–E11 end-to-end\nE14 meniscus round',lw=1.3)
box(ax,35,24,30,12,'Localization and XAI\nE4 attention ranking\nE4b–E4e Grad-CAM family\nE5 faithfulness, E13 box head',lw=1.3)
box(ax,70,24,30,12,'Label efficiency and transfer\nE6 guidance, E7 triage\nE8 external, E12 transfer\nE9 efficiency',lw=1.3)
for x in (15,50,85): arr(ax,61,44,x,36)
box(ax,0,4,100,12,'Evaluation: AUC with bootstrap CI, DeLong + Holm, Youden operating points (validation fold),\nhit@k, slice AUC, slices-to-first-lesion, pointing game, deletion/insertion AUC.\nFinal notebook rebuilds every table and figure from saved outputs.')
for x in (15,50,85): arr(ax,x,24,x,16)
fig.savefig(OUT+'fig_workflow_bw.png'); plt.close()
# preprocessing pipeline
fig,ax=bwfig(7.2,2.2,100,26)
steps=['Raw volume\nS × H × W\n(256² or\n320²)','Clip at\n99.5th\npercentile','Min–max\nscale to\n[0, 1]','Bilinear\nresize to\n224 × 224','3 channels,\nImageNet\nmean/std','Augment:\none random\ntransform\nper volume','≤ 32 slices\n(train), all\n(test),\nflip TTA']
w=12.6
for i,s in enumerate(steps):
    x=i*(w+1.97); box(ax,x,7,w,14,s,fs=6.2,dash=(i==5))
    if i: arr(ax,x-1.97,14,x,14)
ax.text(50,1.5,'Dashed box: training only. The same steps are used for MRNet, fastMRI+ and KneeMRI.',ha='center',fontsize=6.5)
fig.savefig(OUT+'fig_preprocess_bw.png'); plt.close()
# splits
fig,ax=bwfig(7.2,3.6,100,50)
ax.text(0,47,'(a) MRNet: 1,130 training exams, 5 stratified folds per seed (seeds 0, 1, 2)',fontsize=7.5,va='top')
for k in range(5): box(ax,k*13,32,12,8,'fold %d\n%s'%(k,'validation' if k==0 else 'train'),lw=1.4 if k==0 else 0.8,fs=6.5)
box(ax,70,32,28,8,'Official valid set (120)\n= our TEST set, never tuned',lw=1.4,fs=6.5)
ax.text(0,25,'(b) fastMRI+: 721 volumes / 458 patients, 5 patient-grouped folds (rotation k = 0..4)',fontsize=7.5,va='top')
lab=['test (k)','early\nstop (k+1)','train','train','train']
for k in range(5): box(ax,k*13,8,12,9,'fold %s\n%s'%(['k','k+1','k+2','k+3','k+4'][k],lab[k].replace(' (k+1)','').replace(' (k)','')),lw=1.4 if k<2 else 0.8,fs=6.2)
ax.text(70,13,'No patient in two folds.\nSlice labels only from training\nfolds (guidance budget).\nOut-of-fold predictions pooled.',fontsize=6.5,va='center')
fig.savefig(OUT+'fig_splits_bw.png'); plt.close()
# guidance diagram
fig,ax=bwfig(7.2,2.6,100,32)
box(ax,0,18,18,10,'Exam with slice\nlabels g_k,s\n(budget 5–100%)')
box(ax,24,18,20,10,'Smoothed target\nq = (1−ε) g/|g| + ε/S')
box(ax,0,2,18,10,'Slice features\nh_1 … h_S')
box(ax,24,2,20,10,'Task-wise attention\na_k,s (softmax)')
box(ax,52,10,20,10,'KL(q ‖ a)\n× λ',lw=1.3)
box(ax,80,10,20,10,'Total loss\nBCE + λ·KL',lw=1.3)
arr(ax,18,23,24,23); arr(ax,18,7,24,7); arr(ax,44,23,52,16); arr(ax,44,7,52,14); arr(ax,72,15,80,15)
ax.text(90,4,'exam labels → BCE',ha='center',fontsize=6.5)
fig.savefig(OUT+'fig_guidance_bw.png'); plt.close()
# slice metric illustration
fig,ax=bwfig(7.2,1.9,100,22)
att=[.02,.03,.05,.04,.08,.20,.12,.06,.15,.05,.04,.03,.02]; les=[0,0,0,0,0,0,1,1,0,0,0,0,0]
order=np.argsort(-np.array(att)); rank={s:r+1 for r,s in enumerate(order)}
for s,(a,l) in enumerate(zip(att,les)):
    x=s*7.5; ax.add_patch(Rectangle((x,8),6.5,a*45,fc='black' if l else 'white',ec='black',lw=0.8)); ax.text(x+3.25,5,str(rank[s]),ha='center',fontsize=6.5)
ax.text(0,1,'Bars: attention per slice (black = radiologist lesion slice); numbers: rank. Here hit@1 = 0, hit@3 = 1, slices to first lesion = 3.',fontsize=6.5)
fig.savefig(OUT+'fig_slicemetric_bw.png'); plt.close()
# ---------- result charts (color, as other result figures) ----------
# E1-E3
fig,ax=plt.subplots(figsize=(6.4,2.8))
names=['Mean\n(B1)','Max\n(B2)','BiGRU\n(B3)','Transf.\n(B4)','Attn\n(B5)','Gated\nshared (B6)','Gated task-\nwise (P)','DINOv2-S\n(A1)']
vals=[.871,.882,.871,.874,.869,.872,.872,.870]
b=ax.bar(range(8),vals,0.6,color=[C[0]]*7+[C[1]],edgecolor='white')
for i,v in enumerate(vals): ax.text(i,v+0.002,f'{v:.3f}',ha='center',fontsize=6.5)
ax.set_xticks(range(8)); ax.set_xticklabels(names,fontsize=6.5); ax.set_ylim(.85,.89); ax.set_ylabel('Mean test AUC (MRNet)'); grid(ax)
fig.savefig(OUT+'fig_e1_frozen.png'); plt.close()
# planes
fig,ax=plt.subplots(figsize=(4.2,2.4))
v=[.836,.837,.865,.872]; ax.bar(range(4),v,0.55,color=[C[0],C[0],C[0],C[2]],edgecolor='white')
for i,x in enumerate(v): ax.text(i,x+0.002,f'{x:.3f}',ha='center',fontsize=7)
ax.set_xticks(range(4)); ax.set_xticklabels(['Axial','Coronal','Sagittal','All three\n(P)']); ax.set_ylim(.8,.89); ax.set_ylabel('Mean test AUC'); grid(ax)
fig.savefig(OUT+'fig_e2_planes.png'); plt.close()
# backbone effect
fig,ax=plt.subplots(figsize=(6.0,2.8))
bars(ax,['Abnormal','ACL','Meniscus'],['P ResNet-18','P ConvNeXt-T','B6 ResNet-18','B6 ConvNeXt-T'],[[.925,.960,.812],[.928,.966,.827],[.935,.950,.825],[.945,.968,.850]],(0.78,1.0))
ax.set_ylabel('Test AUC (3-seed TTA ensemble)'); ax.legend(frameon=False,fontsize=7,ncol=4,loc='upper center',bbox_to_anchor=(0.5,1.15))
fig.savefig(OUT+'fig_backbone.png'); plt.close()
# per-model AUC with CI (from Kaggle main_results)
import csv
R=list(csv.DictReader(open('/tmp/exp/main_results.csv')))
models=['B2 ResNet-18','B1 ResNet-18','P ResNet-18','B6 ResNet-18','P ConvNeXt-T','P R18+ConvNeXt','B6 R18+ConvNeXt','B6 ConvNeXt-T']
fig,axs=plt.subplots(1,3,figsize=(7.2,2.9),sharey=True)
for t,(task,ax) in enumerate(zip(['abnormal','acl','meniscus'],axs)):
    for i,m in enumerate(models):
        r=[x for x in R if x['model']==m and x['task']==task][0]; a,lo,hi=float(r['AUC']),float(r['lo']),float(r['hi'])
        ax.errorbar(a,i,xerr=[[a-lo],[hi-a]],fmt='o',ms=3.5,color=C[1] if m=='P R18+ConvNeXt' else C[0],capsize=2,lw=0.9)
    ax.set_title(['Abnormal','ACL','Meniscus'][t],fontsize=8.5); ax.set_xlim(.7,1.0); ax.xaxis.grid(True,color=GRID,lw=.6); ax.set_axisbelow(True); ax.set_xlabel('AUC (95% CI)',fontsize=7.5)
axs[0].set_yticks(range(len(models))); axs[0].set_yticklabels(models,fontsize=7)
fig.tight_layout(); fig.savefig(OUT+'fig_auc_ci.png'); plt.close()
# E14
fig,ax=plt.subplots(figsize=(6.2,2.6))
mods=['P R18+ConvNeXt\n(old final)','P ConvNeXt-256','P meniscus\nensemble','All-model\nensemble','B6 ConvNeXt-T','B6 ConvNeXt-256']
v=[.826,.843,.842,.845,.850,.858]; lo=[.747,np.nan,.769,.771,.778,.790]; hi=[.895,np.nan,.908,.912,.913,.922]
x=np.arange(6); ax.bar(x,v,0.55,color=[C[0],C[1],C[1],C[1],C[0],C[1]],edgecolor='white')
for i in range(6):
    if not np.isnan(lo[i]): ax.errorbar(i,v[i],yerr=[[v[i]-lo[i]],[hi[i]-v[i]]],color='#555555',capsize=2,lw=0.8)
    ax.text(i+0.3,v[i]+0.003,f'{v[i]:.3f}',fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels(mods,fontsize=6.5); ax.set_ylim(.72,.94); ax.set_ylabel('Meniscus test AUC'); grid(ax)
fig.savefig(OUT+'fig_e14.png'); plt.close()
# E4 slice AUC all tasks
fig,ax=plt.subplots(figsize=(6.2,2.8))
bars(ax,['Abnormal','ACL','Meniscus'],['P task-wise','B6 shared','Center-out prior','Random'],[[.624,.816,.613],[.742,.775,.810],[.781,.826,.787],[.507,.503,.489]],(0.4,0.9))
ax.set_ylabel('Slice AUC (fastMRI+)'); ax.legend(frameon=False,fontsize=7,ncol=4,loc='upper center',bbox_to_anchor=(0.5,1.15))
fig.savefig(OUT+'fig_e4_sliceauc.png'); plt.close()
# E8 external
fig,ax=plt.subplots(figsize=(5.6,2.6))
lab=['fastMRI+\nabnormal','fastMRI+\nACL','fastMRI+\nmeniscus','KneeMRI\nACL any','KneeMRI ACL\nrupture']
v=[.710,.581,.643,.660,.666]; lo=[.664,.503,.603,.615,.578]; hi=[.750,.650,.680,.700,.740]
ax.bar(range(5),v,0.55,color=C[0],edgecolor='white'); ax.errorbar(range(5),v,yerr=[np.array(v)-lo,np.array(hi)-v],fmt='none',ecolor='#555555',capsize=2,lw=.8)
for i,x in enumerate(v): ax.text(i+0.29,x+0.005,f'{x:.3f}',fontsize=6.5)
ax.axhline(.5,color='black',lw=.7,ls='--'); ax.set_xticks(range(5)); ax.set_xticklabels(lab,fontsize=6.8); ax.set_ylim(.4,.8); ax.set_ylabel('Zero-shot AUC (95% CI)'); grid(ax)
fig.savefig(OUT+'fig_e8_external.png'); plt.close()
# E12
fig,ax=plt.subplots(figsize=(5.6,2.8))
bud=[10,25,100]; mr=[.585,.565,.645]
ax.plot(bud,mr,'o-',color=C[0],label='MRNet init (mean AUC)'); ax.plot([25,100],[.517,.617],'s--',color=C[1],label='ImageNet init')
ax.axhline(.559,color='#555555',lw=.8,ls=':'); ax.text(11,.561,'zero-shot .559',fontsize=6.5); ax.axhline(.556,color='#999999',lw=.8,ls='-.'); ax.text(11,.548,'AdaBN .556',fontsize=6.5)
ax.set_xscale('log'); ax.set_xticks(bud); ax.set_xticklabels(['10%','25%','100%']); ax.set_xlabel('Share of fastMRI+ training patients with exam labels'); ax.set_ylabel('Out-of-fold mean AUC'); ax.set_ylim(.5,.67); grid(ax); ax.legend(frameon=False,fontsize=7)
fig.savefig(OUT+'fig_e12_transfer.png'); plt.close()
# E7 triage per method meniscus + E5 table-like already; E9
print('ok')
