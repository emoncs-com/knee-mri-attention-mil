import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'savefig.bbox':'tight'})
meth=['Chance','Center prior','Best CAM','Box head\n25% boxes','Box head\n100% boxes']
men=[.030,.028,.106,.726,.833]; acl=[.032,.931,.786,.982,1.0]
col=['#d9d9d9','#bdbdbd','#969696','#525252','#252525']
fig,ax=plt.subplots(1,2,figsize=(7.2,2.8),sharey=True)
for a,v,t in [(ax[0],men,'Meniscal tear'),(ax[1],acl,'ACL tear')]:
    b=a.bar(range(5),v,0.7,color=col,edgecolor='black',linewidth=0.6)
    for i,x in enumerate(v): a.text(i,x+0.02,f'{x:.2f}',ha='center',fontsize=7.5)
    a.set_xticks(range(5)); a.set_xticklabels(meth,fontsize=7); a.set_title(t,fontsize=9); a.set_ylim(0,1.12); a.yaxis.grid(True,color='#e6e6e6',lw=.6); a.set_axisbelow(True)
ax[0].set_ylabel('Peak within 15 px of radiologist box')
fig.tight_layout(); fig.savefig('figures/fig_box_localiser.png'); print('ok')
