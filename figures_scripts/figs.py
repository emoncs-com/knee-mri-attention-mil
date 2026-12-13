import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyBboxPatch
OUT='figures/'
C=['#257de0','#f47230','#00b894','#f2a600']; TXT='#222222'; GRID='#e6e6e6'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#999999','axes.labelcolor':TXT,'xtick.color':TXT,'ytick.color':TXT,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'savefig.bbox':'tight'})
def grid(ax): ax.yaxis.grid(True,color=GRID,lw=0.6); ax.set_axisbelow(True)
def bars(ax,groups,series,vals,errs=None,fmt='{:.2f}',ylim=None,w=0.2):
    x=np.arange(len(groups)); n=len(series)
    for i,s in enumerate(series):
        xs=x+(i-(n-1)/2)*(w+0.02)
        v=np.array(vals[i],float)
        kw={}
        if errs is not None and errs[i] is not None:
            e=np.array(errs[i],float); kw=dict(yerr=e,capsize=2,error_kw=dict(lw=0.8,ecolor='#555555'))
        ax.bar(xs,v,w,color=C[i],label=s,edgecolor='white',linewidth=1,**kw)
        for xx,vv in zip(xs,v):
            ax.text(xx,(ylim[0] if ylim else 0)+0.004*(ylim[1]-ylim[0] if ylim else 1)+ (vv-(ylim[0] if ylim else 0))+0.01*((ylim[1]-ylim[0]) if ylim else 1),fmt.format(vv),ha='center',va='bottom',fontsize=6.5,color=TXT,rotation=90 if n>3 else 0)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    if ylim: ax.set_ylim(*ylim)
    grid(ax)

# 1 main AUC
fig,ax=plt.subplots(figsize=(6.4,3.0))
groups=['Abnormal','ACL','Meniscus','Mean']
series=['P (ResNet-18)','B6 (ResNet-18)','P (R18+ConvNeXt, final)','B6 (ConvNeXt-T)']
vals=[[.925,.960,.812,.899],[.935,.950,.825,.903],[.930,.966,.826,.907],[.945,.968,.850,.921]]
bars(ax,groups,series,vals,ylim=(0.75,1.0),fmt='{:.3f}')
ax.set_ylabel('Test AUC (MRNet, n=120)'); ax.legend(frameon=False,fontsize=7,ncol=2,loc='upper center',bbox_to_anchor=(0.5,1.22))
fig.savefig(OUT+'fig_main_auc.png'); plt.close()

# 2 unguided localization hit@1
fig,ax=plt.subplots(figsize=(5.2,2.8))
bars(ax,['Meniscus','ACL'],['P task-wise attention','B6 shared attention','Center-out prior','Random order'],[[.241,.639],[.576,.421],[.375,.426],[.188,.246]],ylim=(0,1),w=0.18)
ax.set_ylabel('Slice hit@1 (fastMRI+ boxes)'); ax.legend(frameon=False,fontsize=7,ncol=2,loc='upper center',bbox_to_anchor=(0.5,1.25))
fig.savefig(OUT+'fig_localisation_unguided.png'); plt.close()

# 3 guidance curve
b=[0,5,10,25,100]; men=[.241,.713,.731,.754,.793]; acl=[.639,.869,.913,.929,.902]
fig,ax=plt.subplots(figsize=(5.2,2.9))
xp=np.arange(len(b))
ax.plot(xp,men,'-o',color=C[0],lw=2,ms=6,mec='white',mew=1.5,label='Meniscus')
ax.plot(xp,acl,'-s',color=C[1],lw=2,ms=6,mec='white',mew=1.5,label='ACL')
for xx,y in zip(xp,men): ax.annotate(f'{y:.2f}',(xx,y),textcoords='offset points',xytext=(14 if xx==0 else 0,-4 if xx==0 else -13),ha='center',fontsize=7,color=TXT)
for xx,y in zip(xp,acl): ax.annotate(f'{y:.2f}',(xx,y),textcoords='offset points',xytext=(0,7),ha='center',fontsize=7,color=TXT)
ax.axhline(.188,ls=':',color='#888888',lw=1); ax.text(4.25,.205,'random\n(meniscus)',fontsize=6.5,va='bottom',color='#555555')
ax.axhline(.375,ls='--',color='#888888',lw=1); ax.text(4.25,.39,'center prior\n(meniscus)',fontsize=6.5,va='bottom',color='#555555')
ax.set_xticks(xp); ax.set_xticklabels([f'{v}%' for v in b]); ax.set_xlabel('Exams with radiologist slice labels used for guidance'); ax.set_ylabel('Slice hit@1'); ax.set_ylim(0,1.05); grid(ax)
ax.legend(frameon=False,fontsize=7.5,loc='lower center',ncol=2,bbox_to_anchor=(0.55,0.0)); ax.set_xlim(-0.3,5.0)
fig.savefig(OUT+'fig_guidance.png'); plt.close()

# 4 triage
fig,ax=plt.subplots(figsize=(5.2,2.8))
bars(ax,['Meniscus','ACL'],['Guided attention (25%)','Unguided attention','Center-out','Random'],[[89.6,100],[41.2,85.2],[49.1,60.7],[50.9,57.4]],fmt='{:.0f}%',ylim=(0,110),w=0.18)
ax.set_ylabel('Lesions found within 3 slices (%)'); ax.legend(frameon=False,fontsize=7,ncol=2,loc='upper center',bbox_to_anchor=(0.5,1.25))
fig.savefig(OUT+'fig_triage.png'); plt.close()

# 5 faithfulness
fig,axs=plt.subplots(1,2,figsize=(6.4,2.6))
meth=['Grad×feature','Attention','Grad-CAM','Radiologist','Center','Random']
dele=[.384,.428,.405,.464,.534,.571]; ins=[.680,.626,.659,.616,.479,.565]
for ax,v,t in [(axs[0],dele,'Deletion AUC (lower = better)'),(axs[1],ins,'Insertion AUC (higher = better)')]:
    y=np.arange(len(meth))[::-1]
    ax.barh(y,v,0.6,color=[C[0] if m=='Attention' else '#9aa4b1' for m in meth],edgecolor='white')
    for yy,vv in zip(y,v): ax.text(vv+0.01,yy,f'{vv:.3f}',va='center',fontsize=7,color=TXT)
    ax.set_yticks(y); ax.set_yticklabels(meth); ax.set_xlim(0,0.8); ax.set_title(t,fontsize=8.5,color=TXT); ax.xaxis.grid(True,color=GRID,lw=.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(OUT+'fig_faithfulness.png'); plt.close()

# 6 label distribution
fig,ax=plt.subplots(figsize=(5.2,2.6))
bars(ax,['Abnormal','ACL tear','Meniscal tear'],['MRNet train (n=1130)','MRNet test (n=120)'],[[80.8,18.4,35.1],[79.2,45.0,43.3]],fmt='{:.1f}%',ylim=(0,100),w=0.3)
ax.set_ylabel('Positive exams (%)'); ax.legend(frameon=False,fontsize=7.5)
fig.savefig(OUT+'fig_label_distribution.png'); plt.close()

# 7 architecture
fig,ax=plt.subplots(figsize=(7.2,3.2)); ax.axis('off'); ax.set_xlim(0,100); ax.set_ylim(0,44)
def box(x,y,w,h,t,fc='#eef4fc',ec='#257de0'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.4,rounding_size=1.2',fc=fc,ec=ec,lw=1.1)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=7,color=TXT)
def arr(x1,y1,x2,y2): ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='-|>',color='#555555',lw=0.9))
planes=['Sagittal','Coronal','Axial']
for i,p in enumerate(planes):
    y=33-i*13
    box(1,y,11,7,f'{p}\nS slices')
    box(16,y,15,7,'Shared CNN\n(ResNet-18 /\nConvNeXt-T)')
    box(35,y,13,7,'Slice features\nh_1..h_S')
    box(52,y,17,7,'Task-wise gated\nattention a_k,s\n(k = abn, ACL, men)',fc='#fff1e8',ec='#f47230')
    arr(12.6,y+3.5,15.4,y+3.5); arr(31.6,y+3.5,34.4,y+3.5); arr(48.6,y+3.5,51.4,y+3.5); arr(69.6,y+3.5,72.4,20)
box(73,15,13,10,'Concat\n3 planes\nper task + MLP')
box(89.5,15,10,10,'3 sigmoids\nP(abn)\nP(ACL)\nP(men)',fc='#e6f8f3',ec='#00b894')
arr(86.6,20,89,20)
ax.text(60.5,1.5,'Attention weights a_k,s rank slices per task → slice localization & triage;\noptional guidance loss aligns a_k,s with radiologist slice labels (fastMRI+)',ha='center',fontsize=6.8,color='#444444')
fig.savefig(OUT+'fig_architecture.png'); plt.close()
print('ok')
