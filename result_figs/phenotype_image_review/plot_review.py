"""Portable paired image evidence pages; reads only frozen files in this directory."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from PIL import Image

BASE = Path(__file__).resolve().parent
font_manager.fontManager.addfont(str(BASE/'fonts/DroidSansFallbackFull.ttf'))
plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'font.size':9,
                     'axes.unicode_minus':False,'pdf.fonttype':42,'savefig.facecolor':'white'})


def ct_panel(ax, data, k, overlay):
    if f'ct_{k}' not in data:
        ax.axis('off')
        return
    spacing = data[f'pixel_spacing_{k}']
    ax.imshow(data[f'ct_{k}'],cmap='gray',vmin=-150,vmax=250,origin='lower',
              aspect=spacing[1]/spacing[0],interpolation='nearest')
    if overlay and data[f'mask_{k}'].any():
        ax.contour(data[f'mask_{k}'],levels=[.5],colors=['red'],linewidths=.8)
    axis,index = data[f'axis_index_{k}']
    direction = ['左P→右A；下I→上S','左L→右R；下I→上S','左L→右R；下P→上A'][axis]
    ax.set_title(f'{["矢状位","冠状位","轴位"][axis]} 索引{index}\n{direction}')
    ax.axis('off')


def wsi_panel(ax, patient, field, fov):
    ax.imshow(Image.open(BASE/f'inputs/{patient}/field_{field}_{fov}um.png'))
    length = 200 if fov == 1024 else 50
    pixels = length/fov*512
    ax.plot([20,20+pixels],[485,485],color='black',lw=3)
    ax.text(20,471,f'{length}微米',fontsize=8,color='black',bbox={'facecolor':'white','alpha':.75,'pad':1,'edgecolor':'none'})
    ax.set_title(f'区域{field}：视野{fov}微米')
    ax.axis('off')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contacts-only',action='store_true')
    parser.add_argument('--cases-only',action='store_true')
    parser.add_argument('--pdf-volumes',action='store_true',help='Export PDFs in bounded volumes; keep existing PNGs.')
    parser.add_argument('--limit',type=int,help='Technical smoke test only; use a separate copied directory.')
    args=parser.parse_args()
    audit = pd.read_csv(BASE/'technical_audit_79.csv')
    if args.limit is not None: audit=audit.head(args.limit)
    fields = pd.read_csv(BASE/'wsi_fields.csv')
    (BASE/'case_pages').mkdir(exist_ok=True)
    (BASE/'contact_sheets').mkdir(exist_ok=True)
    if args.pdf_volumes: (BASE/'pdf_volumes').mkdir(exist_ok=True)
    with ExitStack() as stack:
        pdf=None
        if not args.contacts_only and not args.pdf_volumes:
            pdf=stack.enter_context(PdfPages(BASE/'paired_image_evidence_79.pdf'))
        for i,row in enumerate([] if args.contacts_only else audit.itertuples()):
            if args.pdf_volumes and i%20==0:
                pdf=stack.enter_context(PdfPages(BASE/f'pdf_volumes/paired_image_evidence_79_part{i//20+1:02d}.pdf'))
            data = np.load(BASE/f'inputs/{row.patient_id}/ct_views.npz')
            fig,axs=plt.subplots(5,3,figsize=(12,18),layout='constrained')
            for k in range(3):
                ct_panel(axs[0,k],data,k,False)
                ct_panel(axs[1,k],data,k,True)
                ct_panel(axs[2,k],data,k+3,True)
            if 'ct_3' not in data:
                axs[2,0].imshow(Image.open(BASE/f'inputs/{row.patient_id}/wsi_thumbnail.jpg'))
                selected = fields[(fields.patient_id==row.patient_id)&(fields.fov_um==256)]
                im = Image.open(BASE/f'inputs/{row.patient_id}/wsi_thumbnail.jpg')
                for f in selected.itertuples():
                    x,y=f.center_x/row.wsi_width*im.width,f.center_y/row.wsi_height*im.height
                    axs[2,0].plot(x,y,'o',mfc='none',mec='blue',ms=8)
                    axs[2,0].text(x,y,str(f.field),color='blue')
                axs[2,0].set_title('原始WSI缩略图与三个选区中心')
                axs[2,0].axis('off')
            for k in range(3):
                wsi_panel(axs[3,k],row.patient_id,k+1,1024)
                wsi_panel(axs[4,k],row.patient_id,k+1,256)
            fig.suptitle(f'{row.patient_id} | 亚型{row.subtype[-1]} | 图像证据核查，未完成医学判读\n'
                         f'自动ROI：{row.volume_ml:.2f}mL，{row.components_26}个连通域；{row.technical_review_flags}\n'
                         f'上两排同一CT无标记/红色自动mask；第三排额外连通域或WSI；下两排同源多尺度视野',fontsize=12)
            pdf.savefig(fig,dpi=120)
            if not args.pdf_volumes: fig.savefig(BASE/f'case_pages/{row.patient_id}.png',dpi=120)
            plt.close(fig); data.close()
    # Contact sheets provide a compact technical visual check, not whole-volume reading.
    if args.cases_only: return
    with ExitStack() as stack:
        pdf=None if args.pdf_volumes else stack.enter_context(PdfPages(BASE/'contact_sheets_79.pdf'))
        for page,start in enumerate(range(0,len(audit),4),1):
            if args.pdf_volumes and (page-1)%10==0:
                pdf=stack.enter_context(PdfPages(BASE/f'pdf_volumes/contact_sheets_79_part{(page-1)//10+1:02d}.pdf'))
            rows = audit.iloc[start:start+4]
            fig,axs=plt.subplots(4,6,figsize=(24,16),layout='constrained')
            for r,row in enumerate(rows.itertuples()):
                data=np.load(BASE/f'inputs/{row.patient_id}/ct_views.npz')
                ct_panel(axs[r,0],data,0,True);ct_panel(axs[r,1],data,1,True)
                axs[r,2].imshow(Image.open(BASE/f'inputs/{row.patient_id}/wsi_thumbnail.jpg'))
                axs[r,2].axis('off');axs[r,2].set_title(f'{row.patient_id} 亚型{row.subtype[-1]}\n原始WSI缩略图')
                for k in range(3): wsi_panel(axs[r,k+3],row.patient_id,k+1,256)
                data.close()
            for ax in axs[len(rows):].flat: ax.axis('off')
            fig.suptitle(f'第{page}页：图像技术核查；红线仅为自动ROI，非医生确认肿瘤',fontsize=15)
            pdf.savefig(fig,dpi=120)
            if not args.pdf_volumes: fig.savefig(BASE/f'contact_sheets/page_{page:02d}.png',dpi=120)
            plt.close(fig)


if __name__ == '__main__':
    main()
