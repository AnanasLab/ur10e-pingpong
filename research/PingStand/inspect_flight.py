from review import *
d=Path("drop01")
t=[np.load(d/f'time{j}.npy') for j in range(3)]
b=[np.load(d/f'box{j}.npy')[:,0] for j in range(3)]
t0=t[0][0,0]
tt=[a[:,0]-t0 for a in t]
uv=[m[:,:2]+[x-.5,y-.5] for m,(x,y,s) in zip(b,windows)]
ok=[(m[:,4]>=.25)&((m[:,:2]-m[:,2:4]/2).min(1)>1.5)&((m[:,:2]+m[:,2:4]/2).max(1)<s-1.5) for m,(x,y,s) in zip(b,windows)]
if __name__=='__main__':
 for group in [(9.7,10.7),(22.1,23.37),(28.12,29.6),(41.8,43.4),(45.9,46.98)]:
    for i in np.flatnonzero((tt[1]>=group[0])&(tt[1]<group[1]))[::int(sys.argv[1])]:
        ids=[np.argmin(abs(v-tt[1][i])) for v in tt]
        a={j:uv[j][k] for j,k in enumerate(ids) if ok[j][k]}
        print('%6.3f'%tt[1][i],' '.join('%3d'%b[j][k,1] if j in a else '  .' for j,k in enumerate(ids)),end='  ')
        if 1 in a and 2 in a:
            p,r=solve({1:a[1],2:a[2]})
            print('side xyz',' '.join('%4d'%round(x*1000) for x in p),'gap %2.0f'%(r.sum()*1e3))
        else:print()
