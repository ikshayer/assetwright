"""Joins the finished stills into labelled pairs, and lines up every picture assetwright drew for the assets it had to redo."""
from pathlib import Path; from PIL import Image, ImageDraw, ImageFont
H=Path(__file__).parent; L=Path(__file__).resolve().parents[3]/'library'; O=H/'proofs'; F=lambda s: ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',s); INK,BG=(235,232,225),(24,24,26)
for c in ('wide','enemies'):
    a,b=[Image.open(H/f'final/{k}_{c}.png').convert('RGB').resize((1200,675),Image.LANCZOS) for k in ('code','with')]; s=Image.new('RGB',(1200,2*675+2*44),BG); d=ImageDraw.Draw(s)
    for i,(x,t) in enumerate(((a,'Without assetwright'),(b,'With assetwright'))): d.text((600,i*719+22),t,fill=INK,font=F(26),anchor='mm'); s.paste(x,(0,i*719+44))
    s.save(O/f'hall-{c}.jpg',quality=90)
A=L/'comparison-attempts'; R=[('mace',['cmp-mace-try1/image.png','cmp-mace-try2-picture.png',L/'cmp-mace/image.png']),('crypt rat',['cmp-crypt-rat-try1/image.png','cmp-crypt-rat-try2/image.png',L/'cmp-crypt-rat/image.png']),('urn',['cmp-urn-try1/image.png',L/'cmp-urn/image.png']),('handcart',['cmp-handcart-try1/image.png',L/'cmp-handcart/image.png']),('bone pile',['cmp-bone-pile-try1/image.png',L/'cmp-bone-pile/image.png'])]
w=300; s=Image.new('RGB',(150+3*w,44+len(R)*w),BG); d=ImageDraw.Draw(s); [d.text((150+i*w+w/2,22),t,fill=INK,font=F(20),anchor='mm') for i,t in enumerate(('first try','first redo','last redo'))]
for y,(n,p) in enumerate(R):
    d.text((75,44+y*w+w/2),n.replace(' ','\n'),fill=INK,font=F(20),anchor='mm')
    for i,q in enumerate(p): x=Image.open(A/q if isinstance(q,str) else q).convert('RGB'); x.thumbnail((w-6,w-6),Image.LANCZOS); s.paste(x,(150+i*w+(w-x.width)//2,44+y*w+(w-x.height)//2))
s.save(O/'attempts.jpg',quality=88)
s=Image.new('RGB',(3*380,560),BG); d=ImageDraw.Draw(s)
for i,(t,p) in enumerate((('Z-Image, third try',L/'cmp-mace/image.png'),('GPT-Image, first try',L/'extra-mace-gpt-image/image.png'),('Nano Banana, first try',L/'extra-mace-nano-banana/image.png'))): x=Image.open(p).convert('RGB'); x.thumbnail((370,510),Image.LANCZOS); d.text((i*380+190,22),t,fill=INK,font=F(20),anchor='mm'); s.paste(x,(i*380+(380-x.width)//2,44))
s.save(O/'other-picture-tools.jpg',quality=90)
