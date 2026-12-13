import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999999','savefig.dpi':300,'savefig.bbox':'tight'})
C=['#257de0','#f47230','#00b894','#f2a600']
fig,axs=plt.subplots(1,2,figsize=(7.4,3.0),sharey=False)
data={'ACL':(['Grad-CAM L4\n(7×7)','Grad-CAM++\nL4','LayerCAM\nL2 (28×28)','Fused\nLayerCAM'],[.247,.610,.668,.786],.032,.931),
      'Meniscus':(['Grad-CAM L4\n(7×7)','Fused\nLayerCAM','LayerCAM\nL3 (14×14)','HiResCAM\nL3 (14×14)'],[.033,.071,.104,.106],.030,.028)}
for ax,(k,(lab,v,ch,ce)) in zip(axs,data.items()):
    x=np.arange(len(v)); ax.bar(x,v,0.6,color=[ '#9aa4b1']+[C[0]]*(len(v)-1),edgecolor='white')
    for xx,vv in zip(x,v): ax.text(xx,vv+(0.015 if k=='ACL' else 0.003),f'{vv:.2f}',ha='center',fontsize=7.5)
    ax.axhline(ch,ls=':',c='#555555',lw=1); ax.text(len(v)-0.5,ch+(0.015 if k=='ACL' else -0.012),'chance',fontsize=7,ha='right',color='#555555')
    ax.axhline(ce,ls='--',c=C[1],lw=1); ax.text(-0.4 if k=='ACL' else 0.6,ce+(0.015 if k=='ACL' else 0.004),'center-of-image prior' if k=='ACL' else 'center prior (≈ chance)',fontsize=7,color=C[1])
    ax.set_xticks(x); ax.set_xticklabels(lab,fontsize=7.5); ax.set_title(f'{k} (fine-tuned ResNet-18)',fontsize=9); ax.set_ylim(0,1.02 if k=='ACL' else 0.16); ax.yaxis.grid(True,color='#e6e6e6',lw=.6); ax.set_axisbelow(True)
axs[0].set_ylabel('CAM peak within 15 px of box'); axs[1].set_ylabel('(note: different scale)',fontsize=7)
fig.tight_layout(); fig.savefig('figures/fig_cam_improvement.png')
