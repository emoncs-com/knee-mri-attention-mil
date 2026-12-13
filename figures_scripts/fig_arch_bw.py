# Black-and-white, simple methodology figure (user request 11 Dec)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
OUT='figures/'
plt.rcParams.update({'font.family':'DejaVu Sans','savefig.dpi':300,'savefig.bbox':'tight'})
fig,ax=plt.subplots(figsize=(7.2,3.2)); ax.axis('off'); ax.set_xlim(0,104); ax.set_ylim(0,44)
def box(x,y,w,h,t,lw=0.9):
    ax.add_patch(Rectangle((x,y),w,h,fc='white',ec='black',lw=lw)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=7,color='black')
def arr(x1,y1,x2,y2): ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='-|>',color='black',lw=0.8))
for i,p in enumerate(['Sagittal','Coronal','Axial']):
    y=33-i*13
    box(0,y,11,8,f'{p}\nS slices'); box(14,y,15,8,'Shared CNN\n(ResNet-18 /\nConvNeXt-T)'); box(32,y,14,8,'Slice features\nh_1..h_S')
    box(49,y,21,8,'Task-wise gated\nattention a_k,s\n(k = abn, ACL, men)',lw=1.4)
    arr(11,y+4,14,y+4); arr(29,y+4,32,y+4); arr(46,y+4,49,y+4); arr(70,y+4,74,20)
box(74,14,16,12,'Concat 3 planes\nper task\n+ MLP'); box(93,14,11,12,'3 sigmoids\nP(abn)\nP(ACL)\nP(men)'); arr(90,20,93,20)
ax.text(52,1.5,'Attention weights a_k,s rank slices per task (slice localization and triage);\noptional guidance loss aligns a_k,s with radiologist slice labels (fastMRI+)',ha='center',fontsize=6.8,color='black')
fig.savefig(OUT+'fig_architecture.png'); plt.close(); print('ok')
