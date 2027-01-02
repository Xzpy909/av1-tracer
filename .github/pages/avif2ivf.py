# avif2ivf.py FILE...: writes the AV1 data of the main image of each AVIF file as FILE.ivf (one frame)
import struct,sys
def boxes(d,i,e):
    while i<e:
        n,k=struct.unpack('>I4s',d[i:i+8]); h=8
        if n==1: n=struct.unpack('>Q',d[i+8:i+16])[0]; h=16
        if n==0: n=e-i
        yield k,i+h,i+n; i+=n
for f in sys.argv[1:]:
    d=open(f,'rb').read(); primary=None; loc={}
    for k,a,b in boxes(d,0,len(d)):
        if k!=b'meta': continue
        for k,a,b in boxes(d,a+4,b):
            if k==b'pitm': primary=struct.unpack('>H',d[a+4:a+6])[0] if d[a]==0 else struct.unpack('>I',d[a+4:a+8])[0]
            if k==b'iloc':
                v=d[a]; s=d[a+4]; s2=d[a+5]; os_,ls,bs,ix=s>>4,s&15,s2>>4,s2&15; p=a+6
                n=struct.unpack('>H',d[p:p+2])[0] if v<2 else struct.unpack('>I',d[p:p+4])[0]; p+=2 if v<2 else 4
                for _ in range(n):
                    i=struct.unpack('>H',d[p:p+2])[0] if v<2 else struct.unpack('>I',d[p:p+4])[0]; p+=2 if v<2 else 4
                    if v>0: p+=2
                    p+=2; base=int.from_bytes(d[p:p+bs],'big'); p+=bs; c=struct.unpack('>H',d[p:p+2])[0]; p+=2; x=[]
                    for _ in range(c):
                        if v>0: p+=ix
                        o=int.from_bytes(d[p:p+os_],'big'); p+=os_; l=int.from_bytes(d[p:p+ls],'big'); p+=ls; x.append((base+o,l))
                    loc[i]=x
    data=b'\x12\x00'+b''.join(d[o:o+l] for o,l in loc[primary])
    w=h=16
    open(f[:-5]+'.ivf','wb').write(b'DKIF'+struct.pack('<HH4sHHIIII',0,32,b'AV01',w,h,30,1,1,0)+struct.pack('<IQ',len(data),0)+data)
