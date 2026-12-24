from bench import *
def drop_test():
    select('high')
    with open('drop.csv','w') as f:
        writer=csv.writer(f);writer.writerow(['damping','initial_m','return_m','ratio_speed','max_penetration_mm','contact_ms'])
        for damping in (25,45):
            bounce=[]
            with Task(False,width=.0285,d=damping) as t:
                for h in np.linspace(.07,.10,13):
                    t.reset([0.,0.,h+.020])
                    heights=[];v=[];contact=[]
                    for j in range(240):
                        e=t.e;e.scene.truth=t.backend.advance(1,None)
                        b,vel=read(e,'ball')
                        heights.append(b[2]-P[2]-.020);v.append(vel[2])
                        if any({c['a'],c['b']}=={'ball','blade'} and c['normal_N']>0 for c in e.scene.truth['contacts']):contact.append(j)
                        if len(contact) and j>contact[-1]+10 and vel[2]<0:break
                    assert len(contact)>0
                    peak=max(heights[contact[0]:])
                    writer.writerow([damping,h,peak,np.sqrt(peak/h),-min(heights)*1000,len(contact)*2])
                    bounce.append(np.sqrt(peak/h))
            print(damping,np.percentile(bounce,[0,50,100]))
if __name__=='__main__':drop_test()
