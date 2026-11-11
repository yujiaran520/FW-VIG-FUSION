"""Cached CJK glyph tiles: no whole-frame Pillow conversions for every label."""
from functools import lru_cache
from pathlib import Path
import numpy as np


@lru_cache(maxsize=12)
def font(size):
    from PIL import ImageFont
    for p in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
              '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'):
        if Path(p).is_file():return ImageFont.truetype(p,size)
    raise RuntimeError('中文界面需要本机已有的Noto CJK或Droid Sans字体')


@lru_cache(maxsize=256)
def tile(text,size):
    from PIL import Image,ImageDraw
    f=font(size);box=f.getbbox(text)
    if box is None:return np.zeros((1,1),np.uint8)
    image=Image.new('L',(max(1,box[2]-box[0]+2),max(1,box[3]-box[1]+2)),0)
    ImageDraw.Draw(image).text((1-box[0],1-box[1]),text,font=f,fill=255)
    return np.asarray(image)


def draw(canvas,text,point,color=(225,225,225),scale=.6):
    mask=tile(str(text),max(12,round(32*scale)))
    x,y=map(int,point);y-=mask.shape[0] # Match the original baseline-style interface.
    x0,y0=max(0,x),max(0,y);x1,y1=min(canvas.shape[1],x+mask.shape[1]),min(canvas.shape[0],y+mask.shape[0])
    if x1<=x0 or y1<=y0:return
    alpha=mask[y0-y:y1-y,x0-x:x1-x,None].astype(np.float32)/255.
    region=canvas[y0:y1,x0:x1]
    region[:]=np.rint(region*(1-alpha)+np.asarray(color)*alpha).astype(np.uint8)
